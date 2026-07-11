"""MyCobot M5 robot arm controller with suction pump support."""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from waste_sorting.communication.mqtt_client import MQTTSubscriber
from waste_sorting.communication.protocol import (
    CommandMessage,
    CommandType,
    StatusMessage,
    StatusType,
)

logger = logging.getLogger(__name__)

try:
    from pymycobot.mycobot import MyCobot
except ImportError:
    MyCobot = None  # type: ignore[assignment,misc]
    logger.warning(
        "pymycobot not installed. MyCobotController will not work with hardware. "
        "Install with: pip install pymycobot"
    )


class MyCobotController:
    """Controls myCobot M5 robot arm with suction pump via MQTT commands.

    Can operate in two modes:
    1. Direct serial mode: Connect directly to the robot via serial port.
    2. MQTT mode: Receive commands from PC via MQTT broker.

    The suction pump is controlled via the robot's GPIO pins:
    - G5: Pump motor control
    - G2: Solenoid valve control
    """

    def __init__(
        self,
        serial_port: Optional[str] = None,
        baud_rate: int = 115200,
        pump_pin: int = 5,
        valve_pin: int = 2,
        home_angles: Optional[list[float]] = None,
        safe_z: float = 200.0,
        move_mode: int = 1,
    ) -> None:
        """Initialize the controller.

        Args:
            serial_port: Serial port for direct connection (e.g., "/dev/ttyUSB0").
                         Set to None for MQTT-only mode.
            baud_rate: Serial baud rate.
            pump_pin: GPIO pin for pump motor (G5 on M5).
            valve_pin: GPIO pin for solenoid valve (G2 on M5).
            home_angles: Joint angles for home position (6 values in degrees).
            safe_z: Safe Z height for transit movements (mm).
            move_mode: 0=angular, 1=linear interpolation.
        """
        self._serial_port = serial_port
        self._baud_rate = baud_rate
        self._pump_pin = pump_pin
        self._valve_pin = valve_pin
        self._home_angles = home_angles or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self._safe_z = safe_z
        self._move_mode = move_mode

        self._mc: Optional[MyCobot] = None  # type: ignore[assignment]
        self._mqtt: Optional[MQTTSubscriber] = None
        self._running = False

    def connect_serial(self) -> None:
        """Connect to the robot arm via serial port."""
        if MyCobot is None:
            raise RuntimeError("pymycobot is required. Install with: pip install pymycobot")
        if self._serial_port is None:
            raise ValueError("Serial port not configured.")

        logger.info("Connecting to MyCobot on %s at %d baud", self._serial_port, self._baud_rate)
        self._mc = MyCobot(self._serial_port, self._baud_rate)
        time.sleep(0.5)
        logger.info("MyCobot connected.")

    def connect_mqtt(self, subscriber: MQTTSubscriber) -> None:
        """Set up MQTT command handling.

        Args:
            subscriber: An MQTTSubscriber instance to receive commands from.
        """
        self._mqtt = subscriber
        self._mqtt.set_command_callback(self._handle_command)
        logger.info("MQTT command handler registered.")

    def _handle_command(self, command: CommandMessage) -> None:
        """Process an incoming MQTT command."""
        cmd_type = command.command_type

        try:
            if cmd_type == CommandType.HOME:
                self.go_home()
                self._send_status(StatusType.DONE, "Moved to home position")

            elif cmd_type == CommandType.GRASP and command.grasp is not None:
                grasp = command.grasp
                target = np.array([grasp.target_x, grasp.target_y, grasp.target_z])
                approach = np.array([grasp.approach_x, grasp.approach_y, grasp.approach_z])
                place = np.array([grasp.place_x, grasp.place_y, grasp.place_z])
                speed = grasp.speed

                success = self.execute_grasp(target, approach, place, speed)
                self._send_status(
                    StatusType.GRASP_COMPLETE if success else StatusType.ERROR,
                    f"Grasp object {grasp.object_id}: {'success' if success else 'failed'}",
                    object_id=grasp.object_id,
                    success=success,
                )

            elif cmd_type == CommandType.PUMP_ON:
                self.pump_on()
                self._send_status(StatusType.DONE, "Pump activated")

            elif cmd_type == CommandType.PUMP_OFF:
                self.pump_off()
                self._send_status(StatusType.DONE, "Pump deactivated")

            elif cmd_type == CommandType.STOP:
                self.stop()
                self._send_status(StatusType.DONE, "Robot stopped")

            elif cmd_type == CommandType.SEQUENCE_START:
                self._send_status(StatusType.BUSY, "Starting grasp sequence")

            elif cmd_type == CommandType.SEQUENCE_END:
                self.go_home()
                self._send_status(StatusType.SEQUENCE_COMPLETE, "Sequence complete")

            else:
                logger.warning("Unknown command type: %s", cmd_type)

        except Exception as e:
            logger.error("Error executing command %s: %s", cmd_type, e)
            self._send_status(StatusType.ERROR, str(e))

    def _send_status(
        self,
        status_type: StatusType,
        message: str,
        object_id: int = -1,
        success: bool = True,
    ) -> None:
        """Send a status message via MQTT."""
        if self._mqtt is None:
            return
        status = StatusMessage(
            status_type=status_type.value,
            message=message,
            object_id=object_id,
            success=success,
        )
        self._mqtt.publish_status(status)

    def go_home(self, speed: int = 50) -> None:
        """Move the robot to home position."""
        if self._mc is None:
            logger.warning("No serial connection; skipping go_home.")
            return
        logger.info("Moving to home position...")
        self._mc.send_angles(self._home_angles, speed)
        self._wait_motion_done()

    def pump_on(self) -> None:
        """Activate the suction pump."""
        if self._mc is None:
            logger.warning("No serial connection; skipping pump_on.")
            return
        logger.info("Suction pump ON")
        # Activate pump motor (LOW = ON)
        self._mc.set_basic_output(self._pump_pin, 0)
        # Close valve (LOW = closed)
        self._mc.set_basic_output(self._valve_pin, 0)
        time.sleep(0.3)

    def pump_off(self) -> None:
        """Deactivate the suction pump and release object."""
        if self._mc is None:
            logger.warning("No serial connection; skipping pump_off.")
            return
        logger.info("Suction pump OFF")
        # Stop pump motor (HIGH = OFF)
        self._mc.set_basic_output(self._pump_pin, 1)
        # Open valve to release (HIGH = open)
        self._mc.set_basic_output(self._valve_pin, 1)
        time.sleep(0.5)
        # Close valve again
        self._mc.set_basic_output(self._valve_pin, 0)

    def move_to_coords(
        self,
        coords: np.ndarray,
        speed: int = 60,
    ) -> None:
        """Move the robot end-effector to the specified coordinates.

        Args:
            coords: [x, y, z] position in robot frame (mm).
                    Orientation is kept level (rx=0, ry=0, rz=0 by default).
            speed: Movement speed (0-100).
        """
        if self._mc is None:
            logger.warning("No serial connection; skipping move_to_coords.")
            return
        # MyCobot send_coords expects [x, y, z, rx, ry, rz]
        coord_list = [float(coords[0]), float(coords[1]), float(coords[2]), 0.0, 0.0, 0.0]
        self._mc.send_coords(coord_list, speed, self._move_mode)
        self._wait_motion_done()

    def execute_grasp(
        self,
        target: np.ndarray,
        approach: np.ndarray,
        place: np.ndarray,
        speed: int = 60,
    ) -> bool:
        """Execute a full pick-and-place cycle.

        Sequence:
            1. Move to approach position (above target)
            2. Lower to grasp position
            3. Activate pump
            4. Lift to approach position
            5. Move to place position (trash bin)
            6. Deactivate pump
            7. Lift away from place position

        Args:
            target: [x, y, z] grasp position (mm).
            approach: [x, y, z] approach position above target (mm).
            place: [x, y, z] placement position (mm).
            speed: Movement speed.

        Returns:
            True if successful.
        """
        try:
            logger.info("Executing grasp at [%.1f, %.1f, %.1f]", *target)

            # 1. Move to approach position
            self.move_to_coords(approach, speed)
            time.sleep(0.3)

            # 2. Lower to grasp position
            self.move_to_coords(target, speed=max(speed // 2, 10))
            time.sleep(0.3)

            # 3. Activate pump
            self.pump_on()
            time.sleep(0.5)

            # 4. Lift to approach position
            self.move_to_coords(approach, speed)
            time.sleep(0.3)

            # 5. Move to above place position, then lower
            place_approach = place.copy()
            place_approach[2] += 50.0  # 50mm above trash bin
            self.move_to_coords(place_approach, speed)
            time.sleep(0.3)
            self.move_to_coords(place, speed=max(speed // 2, 10))
            time.sleep(0.3)

            # 6. Release object
            self.pump_off()
            time.sleep(0.5)

            # 7. Lift away
            self.move_to_coords(place_approach, speed)
            time.sleep(0.3)

            logger.info("Grasp cycle complete.")
            return True

        except Exception as e:
            logger.error("Grasp execution failed: %s", e)
            self.pump_off()
            return False

    def stop(self) -> None:
        """Emergency stop: deactivate pump and stop movement."""
        if self._mc is not None:
            self.pump_off()
            self._mc.stop()
            logger.info("Robot stopped.")

    def _wait_motion_done(self, timeout: float = 10.0) -> None:
        """Wait for the robot to finish its current motion."""
        if self._mc is None:
            return
        start = time.time()
        time.sleep(0.5)
        while time.time() - start < timeout:
            if self._mc.is_moving() == 0:
                return
            time.sleep(0.1)
        logger.warning("Motion timeout after %.1f seconds", timeout)

    def disconnect(self) -> None:
        """Release robot connection."""
        if self._mc is not None:
            self.pump_off()
            self.go_home()
            logger.info("MyCobot disconnected.")
