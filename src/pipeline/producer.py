"""
Kafka Producer — Simulates a real-time transaction stream.
In production this would be your payment gateway publishing events.
"""

import json
import time
import random
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

from data.generate_data import generate_user_profiles, generate_transaction
from src.utils.config import settings
from src.utils.logger import logger


def create_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8"),
        acks="all",
        retries=3,
        compression_type="gzip",
    )


def stream_transactions(
    tps: int = 100,
    fraud_rate: float = 0.002,
    duration_seconds: int = 300,
):
    """
    Stream synthetic transactions to Kafka at `tps` transactions/second.
    Partition key = user_id ensures ordered processing per user.
    """
    try:
        producer = create_producer()
        logger.info(f"Kafka producer started | {tps} TPS | fraud_rate={fraud_rate*100:.1f}%")
    except NoBrokersAvailable:
        logger.error("Kafka not running. Start with: docker-compose up kafka -d")
        return

    profiles = generate_user_profiles(n_users=500)
    user_ids = list(profiles.keys())

    # FIX: Guard against empty profiles dict to avoid IndexError in random.choice
    if not user_ids:
        logger.error("No user profiles generated. Exiting producer.")
        return

    sent = 0
    start = time.time()
    interval = 1.0 / tps

    while time.time() - start < duration_seconds:
        loop_start = time.time()

        uid = random.choice(user_ids)
        is_fraud = random.random() < fraud_rate
        txn = generate_transaction(uid, profiles[uid], is_fraud=is_fraud)

        # FIX: Wrap send in try/except to handle per-message failures gracefully
        # without killing the entire stream
        try:
            producer.send(
                topic=settings.KAFKA_TRANSACTION_TOPIC,
                key=uid,
                value=txn,
            )
        except Exception as e:
            logger.error(f"Failed to send transaction {txn.get('transaction_id')}: {e}")
            continue

        sent += 1

        if sent % 1000 == 0:
            elapsed = time.time() - start
            logger.info(f"Sent {sent:,} transactions in {elapsed:.1f}s ({sent/elapsed:.0f} TPS)")

        sleep_time = interval - (time.time() - loop_start)
        if sleep_time > 0:
            time.sleep(sleep_time)

    producer.flush()
    logger.info(f"Producer done. Total sent: {sent:,}")


if __name__ == "__main__":
    stream_transactions(tps=50, duration_seconds=600)
