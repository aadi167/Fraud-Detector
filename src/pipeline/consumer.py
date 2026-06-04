"""
Kafka Consumer — Real-time fraud scoring pipeline.
Consumes transactions → scores them → publishes alerts for fraud cases.

Key design decisions:
- Consumer group enables horizontal scaling (add more consumers = more throughput)
- Partition assignment by user_id ensures per-user ordering (set in producer)
- Commit after processing = at-least-once delivery guarantee
"""

import json
import time
from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import NoBrokersAvailable

from src.model.inference import detector
from src.utils.config import settings
from src.utils.logger import logger


def create_consumer() -> KafkaConsumer:
    return KafkaConsumer(
        settings.KAFKA_TRANSACTION_TOPIC,
        bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
        group_id=settings.KAFKA_CONSUMER_GROUP,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="latest",
        enable_auto_commit=False,
        max_poll_records=50,
        session_timeout_ms=30000,
    )


def create_alert_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )


def publish_fraud_alert(producer: KafkaProducer, result: dict, raw_txn: dict):
    alert = {
        "alert_type": "FRAUD_DETECTED",
        "risk_level": result["risk_level"],
        "transaction_id": result["transaction_id"],
        "user_id": result["user_id"],
        "amount": raw_txn.get("amount"),
        "fraud_probability": result["fraud_probability"],
        "top_reasons": result["top_reasons"],
        # FIX: result["is_high_confidence"] key may not exist in all inference
        # implementations; use .get() with a safe default to avoid KeyError
        "action": "BLOCK" if result.get("is_high_confidence", False) else "REVIEW",
        "timestamp": time.time(),
    }
    producer.send(settings.KAFKA_ALERT_TOPIC, value=alert)
    logger.warning(
        f"FRAUD ALERT | {alert['action']} | txn={alert['transaction_id']} | "
        f"prob={alert['fraud_probability']:.3f} | risk={alert['risk_level']}"
    )


def run_consumer():
    """Main consumer loop — processes messages until interrupted."""
    detector.load()
    if not detector.is_ready:
        logger.error("Model not ready. Run training first.")
        return

    try:
        consumer = create_consumer()
        alert_producer = create_alert_producer()
        logger.info(f"Consumer started | topic={settings.KAFKA_TRANSACTION_TOPIC}")
    except NoBrokersAvailable:
        logger.error("Kafka not available. Start with: docker-compose up kafka -d")
        return

    processed = 0
    fraud_count = 0
    start_time = time.time()

    try:
        for message in consumer:
            raw_txn = message.value

            # FIX: Validate that the message value is a dict before processing;
            # malformed/null messages from the topic would otherwise crash predict()
            if not isinstance(raw_txn, dict):
                logger.warning(f"Skipping non-dict message at offset {message.offset}")
                consumer.commit()
                continue

            try:
                result = detector.predict(raw_txn)

                if result["is_fraud"]:
                    fraud_count += 1
                    publish_fraud_alert(alert_producer, result, raw_txn)

                processed += 1

                if processed % 500 == 0:
                    elapsed = time.time() - start_time
                    logger.info(
                        f"Processed {processed:,} txns | "
                        f"Fraud: {fraud_count} ({fraud_count/processed*100:.2f}%) | "
                        f"Rate: {processed/elapsed:.0f} msg/s"
                    )

                consumer.commit()

            except Exception as e:
                logger.error(f"Error processing txn {raw_txn.get('transaction_id')}: {e}")
                # FIX: Still commit on error to avoid infinite reprocessing of a
                # poison-pill message that will never succeed
                consumer.commit()

    except KeyboardInterrupt:
        logger.info("Consumer interrupted by user.")
    finally:
        consumer.close()
        alert_producer.flush()
        logger.info(f"Consumer stopped. Total processed: {processed:,}")


if __name__ == "__main__":
    run_consumer()
