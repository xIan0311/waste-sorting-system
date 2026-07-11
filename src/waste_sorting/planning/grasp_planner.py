"""Grasp sequence planner: sorts objects by distance and generates waypoints."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GraspWaypoint:
    """A single waypoint in the grasp sequence."""

    object_id: int
    # Target position in robot base frame (mm)
    position: np.ndarray  # [x, y, z]
    # Approach position above the target (mm)
    approach_position: np.ndarray  # [x, y, z]
    # Distance to trash bin (mm)
    distance_to_bin: float = 0.0
    # Confidence score from segmentation
    confidence: float = 0.0


@dataclass
class GraspSequence:
    """An ordered sequence of grasp waypoints."""

    waypoints: list[GraspWaypoint] = field(default_factory=list)
    trash_bin_position: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def num_targets(self) -> int:
        return len(self.waypoints)


class GraspPlanner:
    """Plans the grasp sequence for detected waste objects.

    Sorts objects by their distance to the trash bin using a far-to-near
    strategy to minimize arm movement and avoid collisions.
    """

    def __init__(
        self,
        trash_bin_position: list[float] | np.ndarray,
        approach_height: float = 50.0,
        grasp_height_offset: float = 5.0,
        sort_order: str = "far_to_near",
    ) -> None:
        """Initialize the planner.

        Args:
            trash_bin_position: [x, y, z] of trash bin in robot frame (mm).
            approach_height: Height above object for approach (mm).
            grasp_height_offset: Height offset above object center for grasping (mm).
            sort_order: "far_to_near" or "near_to_far".
        """
        self._bin_pos = np.array(trash_bin_position, dtype=np.float64)
        self._approach_height = approach_height
        self._grasp_offset = grasp_height_offset
        self._sort_order = sort_order

    def plan(
        self,
        positions: list[np.ndarray],
        confidences: list[float] | None = None,
        object_ids: list[int] | None = None,
    ) -> GraspSequence:
        """Generate a sorted grasp sequence.

        Args:
            positions: List of [x, y, z] object positions in robot frame (mm).
            confidences: Optional confidence scores per object.
            object_ids: Optional object IDs.

        Returns:
            GraspSequence with waypoints sorted by distance.
        """
        n = len(positions)
        if confidences is None:
            confidences = [1.0] * n
        if object_ids is None:
            object_ids = list(range(n))

        waypoints: list[GraspWaypoint] = []

        for i in range(n):
            pos = np.array(positions[i], dtype=np.float64)

            # Compute Euclidean distance to trash bin (2D on table plane)
            dist = float(np.linalg.norm(pos[:2] - self._bin_pos[:2]))

            # Approach position: directly above the object
            approach_pos = pos.copy()
            approach_pos[2] += self._approach_height

            # Grasp position: slightly above object center
            grasp_pos = pos.copy()
            grasp_pos[2] += self._grasp_offset

            wp = GraspWaypoint(
                object_id=object_ids[i],
                position=grasp_pos,
                approach_position=approach_pos,
                distance_to_bin=dist,
                confidence=confidences[i],
            )
            waypoints.append(wp)

        # Sort by distance: far-to-near (descending) or near-to-far (ascending)
        reverse = self._sort_order == "far_to_near"
        waypoints.sort(key=lambda w: w.distance_to_bin, reverse=reverse)

        logger.info(
            "Planned %d grasps (%s), distances: %s",
            len(waypoints),
            self._sort_order,
            [f"{w.distance_to_bin:.1f}mm" for w in waypoints],
        )

        return GraspSequence(
            waypoints=waypoints,
            trash_bin_position=self._bin_pos.copy(),
        )
