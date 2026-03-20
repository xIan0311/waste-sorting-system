"""Coordinate transformation: pixel + depth -> 3D camera -> robot base frame."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from waste_sorting.vision.camera import CameraIntrinsics

logger = logging.getLogger(__name__)


class CoordinateTransformer:
    """Transforms 2D pixel coordinates + depth into robot base frame coordinates.

    Pipeline:
        1. Deproject pixel (u, v) + depth -> 3D point in camera frame
        2. Apply camera-to-robot homogeneous transform -> robot base frame
    """

    def __init__(
        self,
        intrinsics: Optional[CameraIntrinsics] = None,
        camera_to_robot: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize the transformer.

        Args:
            intrinsics: Camera intrinsic parameters.
            camera_to_robot: 4x4 homogeneous transformation matrix from
                             camera frame to robot base frame.
        """
        self._intrinsics = intrinsics
        if camera_to_robot is not None:
            self._T = np.array(camera_to_robot, dtype=np.float64).reshape(4, 4)
        else:
            self._T = np.eye(4, dtype=np.float64)

    @property
    def intrinsics(self) -> Optional[CameraIntrinsics]:
        return self._intrinsics

    @intrinsics.setter
    def intrinsics(self, value: CameraIntrinsics) -> None:
        self._intrinsics = value

    @property
    def camera_to_robot(self) -> np.ndarray:
        return self._T.copy()

    @camera_to_robot.setter
    def camera_to_robot(self, value: np.ndarray) -> None:
        self._T = np.array(value, dtype=np.float64).reshape(4, 4)

    def pixel_to_camera(
        self,
        pixel: tuple[int, int],
        depth: float,
    ) -> np.ndarray:
        """Convert pixel coordinate + depth to 3D point in camera frame.

        Args:
            pixel: (u, v) pixel coordinate.
            depth: Depth in meters.

        Returns:
            3D point [x, y, z] in camera frame (meters).
        """
        if self._intrinsics is None:
            raise RuntimeError("Camera intrinsics not set.")
        return self._intrinsics.deproject_pixel_to_point(pixel, depth)

    def camera_to_robot_frame(self, point_camera: np.ndarray) -> np.ndarray:
        """Transform a 3D point from camera frame to robot base frame.

        Args:
            point_camera: [x, y, z] in camera frame (meters).

        Returns:
            [x, y, z] in robot base frame (millimeters for MyCobot).
        """
        # Convert to homogeneous coordinates
        p_homo = np.array([*point_camera, 1.0], dtype=np.float64)
        p_robot_homo = self._T @ p_homo
        # Return xyz, convert from meters to millimeters
        return p_robot_homo[:3] * 1000.0

    def pixel_to_robot(
        self,
        pixel: tuple[int, int],
        depth: float,
    ) -> np.ndarray:
        """Convert pixel + depth directly to robot base frame coordinates.

        Args:
            pixel: (u, v) pixel coordinate.
            depth: Depth in meters.

        Returns:
            [x, y, z] in robot base frame (millimeters).
        """
        point_cam = self.pixel_to_camera(pixel, depth)
        return self.camera_to_robot_frame(point_cam)

    def get_depth_at_mask(
        self,
        depth_map: np.ndarray,
        mask: np.ndarray,
        method: str = "median",
    ) -> float:
        """Get the representative depth value for a masked region.

        Args:
            depth_map: (H, W) float32 depth in meters.
            mask: (H, W) bool mask.
            method: Aggregation method - "median", "mean", or "min".

        Returns:
            Depth value in meters. Returns 0.0 if no valid depth pixels.
        """
        masked_depth = depth_map[mask]
        # Filter out zero / invalid depth values
        valid = masked_depth[masked_depth > 0.01]

        if len(valid) == 0:
            logger.warning("No valid depth pixels in mask region.")
            return 0.0

        if method == "median":
            return float(np.median(valid))
        elif method == "mean":
            return float(np.mean(valid))
        elif method == "min":
            return float(np.min(valid))
        else:
            raise ValueError(f"Unknown depth aggregation method: {method}")

    def batch_pixel_to_robot(
        self,
        pixels: list[tuple[int, int]],
        depths: list[float],
    ) -> list[np.ndarray]:
        """Convert multiple pixel+depth pairs to robot coordinates.

        Args:
            pixels: List of (u, v) pixel coordinates.
            depths: List of depth values in meters.

        Returns:
            List of [x, y, z] arrays in robot base frame (mm).
        """
        return [
            self.pixel_to_robot(pixel, depth)
            for pixel, depth in zip(pixels, depths)
        ]
