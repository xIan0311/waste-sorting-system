"""MQTT message protocol definitions for PC-Robot communication."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum


class CommandType(str, Enum):
    """Types of commands sent from PC to Robot."""

    GRASP = "grasp"
    MOVE = "move"
    HOME = "home"
    PUMP_ON = "pump_on"
    PUMP_OFF = "pump_off"
    STOP = "stop"
    SEQUENCE_START = "sequence_start"
    SEQUENCE_END = "sequence_end"


class StatusType(str, Enum):
    """Types of status messages sent from Robot to PC."""

    READY = "ready"
    BUSY = "busy"
    DONE = "done"
    ERROR = "error"
    GRASP_COMPLETE = "grasp_complete"
    SEQUENCE_COMPLETE = "sequence_complete"


@dataclass
class GraspCommand:
    """Command to grasp an object at a specific position."""

    object_id: int
    # Target position [x, y, z] in robot frame (mm)
    target_x: float
    target_y: float
    target_z: float
    # Approach position [x, y, z] above the target (mm)
    approach_x: float
    approach_y: float
    approach_z: float
    # Placement position (trash bin)
    place_x: float
    place_y: float
    place_z: float
    # Movement speed (0-100)
    speed: int = 60


@dataclass
class CommandMessage:
    """Message sent from PC to Robot via MQTT."""

    command_type: str
    timestamp: float = field(default_factory=time.time)
    sequence_id: int = 0
    total_in_sequence: int = 0
    grasp: GraspCommand | None = None


@dataclass
class StatusMessage:
    """Message sent from Robot to PC via MQTT."""

    status_type: str
    timestamp: float = field(default_factory=time.time)
    message: str = ""
    object_id: int = -1
    success: bool = True


def encode_message(msg: CommandMessage | StatusMessage) -> str:
    """Serialize a message to JSON string for MQTT transmission.

    Args:
        msg: A CommandMessage or StatusMessage dataclass.

    Returns:
        JSON string.
    """
    data = asdict(msg)
    return json.dumps(data, ensure_ascii=False)


def decode_message(payload: str | bytes, msg_class: type) -> CommandMessage | StatusMessage:
    """Deserialize a JSON payload into a message dataclass.

    Args:
        payload: JSON string or bytes from MQTT.
        msg_class: The dataclass type to deserialize into
                   (CommandMessage or StatusMessage).

    Returns:
        Deserialized message instance.
    """
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")

    data = json.loads(payload)

    if msg_class is CommandMessage:
        grasp_data = data.pop("grasp", None)
        grasp = GraspCommand(**grasp_data) if grasp_data else None
        return CommandMessage(**data, grasp=grasp)
    elif msg_class is StatusMessage:
        return StatusMessage(**data)
    else:
        raise ValueError(f"Unknown message class: {msg_class}")
