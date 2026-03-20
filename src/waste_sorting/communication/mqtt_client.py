"""MQTT client wrappers for PC (publisher) and Robot (subscriber) sides."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import paho.mqtt.client as mqtt

from waste_sorting.communication.protocol import (
    CommandMessage,
    StatusMessage,
    decode_message,
    encode_message,
)

logger = logging.getLogger(__name__)


class MQTTPublisher:
    """MQTT publisher for the PC side.

    Publishes grasp commands and subscribes to robot status.
    """

    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        client_id: str = "waste_sorting_pc",
        command_topic: str = "waste_sorting/commands",
        status_topic: str = "waste_sorting/status",
        qos: int = 1,
        keepalive: int = 60,
    ) -> None:
        self._broker_host = broker_host
        self._broker_port = broker_port
        self._command_topic = command_topic
        self._status_topic = status_topic
        self._qos = qos
        self._keepalive = keepalive

        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
        )
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._connected = False
        self._status_callback: Optional[Callable[[StatusMessage], None]] = None
        self._last_status: Optional[StatusMessage] = None
        self._status_event = threading.Event()

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: object,
        flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        properties: Optional[mqtt.Properties],
    ) -> None:
        if reason_code == 0:
            self._connected = True
            client.subscribe(self._status_topic, qos=self._qos)
            logger.info("PC MQTT connected, subscribed to %s", self._status_topic)
        else:
            logger.error("PC MQTT connect failed: %s", reason_code)

    def _on_message(
        self,
        client: mqtt.Client,
        userdata: object,
        msg: mqtt.MQTTMessage,
    ) -> None:
        try:
            status = decode_message(msg.payload, StatusMessage)
            assert isinstance(status, StatusMessage)
            self._last_status = status
            self._status_event.set()
            logger.debug("Received status: %s", status.status_type)
            if self._status_callback:
                self._status_callback(status)
        except Exception as e:
            logger.error("Failed to decode status message: %s", e)

    def connect(self) -> None:
        """Connect to the MQTT broker."""
        logger.info("Connecting to MQTT broker %s:%d", self._broker_host, self._broker_port)
        self._client.connect(self._broker_host, self._broker_port, self._keepalive)
        self._client.loop_start()

        # Wait for connection
        for _ in range(50):
            if self._connected:
                return
            time.sleep(0.1)
        logger.warning("MQTT connection timeout, proceeding anyway.")

    def publish_command(self, command: CommandMessage) -> None:
        """Publish a command to the robot.

        Args:
            command: CommandMessage to send.
        """
        payload = encode_message(command)
        self._client.publish(self._command_topic, payload, qos=self._qos)
        logger.debug("Published command: %s", command.command_type)

    def wait_for_status(
        self,
        timeout: float = 30.0,
    ) -> Optional[StatusMessage]:
        """Block until a status message is received or timeout.

        Args:
            timeout: Maximum wait time in seconds.

        Returns:
            The received StatusMessage, or None on timeout.
        """
        self._status_event.clear()
        if self._status_event.wait(timeout=timeout):
            return self._last_status
        logger.warning("Timed out waiting for robot status.")
        return None

    def set_status_callback(self, callback: Callable[[StatusMessage], None]) -> None:
        """Register a callback for incoming status messages."""
        self._status_callback = callback

    def disconnect(self) -> None:
        """Disconnect from the MQTT broker."""
        self._client.loop_stop()
        self._client.disconnect()
        self._connected = False
        logger.info("PC MQTT disconnected.")


class MQTTSubscriber:
    """MQTT subscriber for the Robot side.

    Subscribes to grasp commands and publishes status updates.
    """

    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        client_id: str = "waste_sorting_robot",
        command_topic: str = "waste_sorting/commands",
        status_topic: str = "waste_sorting/status",
        qos: int = 1,
        keepalive: int = 60,
    ) -> None:
        self._broker_host = broker_host
        self._broker_port = broker_port
        self._command_topic = command_topic
        self._status_topic = status_topic
        self._qos = qos
        self._keepalive = keepalive

        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
        )
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._connected = False
        self._command_callback: Optional[Callable[[CommandMessage], None]] = None

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: object,
        flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        properties: Optional[mqtt.Properties],
    ) -> None:
        if reason_code == 0:
            self._connected = True
            client.subscribe(self._command_topic, qos=self._qos)
            logger.info("Robot MQTT connected, subscribed to %s", self._command_topic)
        else:
            logger.error("Robot MQTT connect failed: %s", reason_code)

    def _on_message(
        self,
        client: mqtt.Client,
        userdata: object,
        msg: mqtt.MQTTMessage,
    ) -> None:
        try:
            command = decode_message(msg.payload, CommandMessage)
            assert isinstance(command, CommandMessage)
            logger.debug("Received command: %s", command.command_type)
            if self._command_callback:
                self._command_callback(command)
        except Exception as e:
            logger.error("Failed to decode command message: %s", e)

    def connect(self) -> None:
        """Connect to the MQTT broker."""
        logger.info("Connecting to MQTT broker %s:%d", self._broker_host, self._broker_port)
        self._client.connect(self._broker_host, self._broker_port, self._keepalive)
        self._client.loop_start()

        for _ in range(50):
            if self._connected:
                return
            time.sleep(0.1)
        logger.warning("MQTT connection timeout, proceeding anyway.")

    def publish_status(self, status: StatusMessage) -> None:
        """Publish a status update to the PC.

        Args:
            status: StatusMessage to send.
        """
        payload = encode_message(status)
        self._client.publish(self._status_topic, payload, qos=self._qos)
        logger.debug("Published status: %s", status.status_type)

    def set_command_callback(self, callback: Callable[[CommandMessage], None]) -> None:
        """Register a callback for incoming command messages."""
        self._command_callback = callback

    def disconnect(self) -> None:
        """Disconnect from the MQTT broker."""
        self._client.loop_stop()
        self._client.disconnect()
        self._connected = False
        logger.info("Robot MQTT disconnected.")
