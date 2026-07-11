#!/usr/bin/env python3
"""Robot-side entry point for the Waste Sorting System.

Runs on the MyCobot M5 controller: subscribes to MQTT commands from the
PC and controls the robot arm + suction pump accordingly.

Usage:
    python scripts/run_robot.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from waste_sorting.communication.mqtt_client import MQTTSubscriber  # noqa: E402
from waste_sorting.robot.mycobot_controller import MyCobotController  # noqa: E402
from waste_sorting.utils import load_config, setup_logging  # noqa: E402

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Waste Sorting System - Robot Side (MyCobot + Suction Pump)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config.get("pipeline", {}).get("log_level", "INFO"))

    # --- Set up MQTT subscriber ---
    mqtt_cfg = config.get("mqtt", {})
    subscriber = MQTTSubscriber(
        broker_host=mqtt_cfg.get("broker_host", "localhost"),
        broker_port=mqtt_cfg.get("broker_port", 1883),
        client_id=mqtt_cfg.get("robot_client_id", "waste_sorting_robot"),
        command_topic=mqtt_cfg.get("command_topic", "waste_sorting/commands"),
        status_topic=mqtt_cfg.get("status_topic", "waste_sorting/status"),
        qos=mqtt_cfg.get("qos", 1),
        keepalive=mqtt_cfg.get("keepalive", 60),
    )

    # --- Set up MyCobot controller ---
    robot_cfg = config.get("robot", {})
    controller = MyCobotController(
        serial_port=robot_cfg.get("serial_port"),
        baud_rate=robot_cfg.get("baud_rate", 115200),
        pump_pin=robot_cfg.get("pump_pin", 5),
        valve_pin=robot_cfg.get("valve_pin", 2),
        home_angles=robot_cfg.get("home_angles", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        safe_z=robot_cfg.get("safe_z", 200.0),
        move_mode=robot_cfg.get("move_mode", 1),
    )

    # Connect serial if configured
    serial_port = robot_cfg.get("serial_port")
    if serial_port:
        controller.connect_serial()
        controller.go_home()

    # Connect MQTT
    subscriber.connect()
    controller.connect_mqtt(subscriber)

    # Graceful shutdown
    running = True

    def signal_handler(sig: int, frame: object) -> None:
        nonlocal running
        logger.info("Shutdown signal received.")
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    logger.info("Robot controller running. Waiting for commands...")
    logger.info("Press Ctrl+C to stop.")

    try:
        while running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        logger.info("Shutting down robot controller...")
        controller.disconnect()
        subscriber.disconnect()
        logger.info("Done.")


if __name__ == "__main__":
    main()
