"""Intel RealSense camera interface for RGB-D frame acquisition."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None  # type: ignore[assignment]
    logger.warning(
        "pyrealsense2 not installed. RealSenseCamera will not work with hardware. "
        "Install with: pip install pyrealsense2"
    )


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters for 3D deprojection."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def deproject_pixel_to_point(self, pixel: tuple[int, int], depth: float) -> np.ndarray:
        """Convert a 2D pixel coordinate + depth to a 3D point in camera frame.

        Args:
            pixel: (u, v) pixel coordinate.
            depth: Depth value in meters.

        Returns:
            3D point as [x, y, z] numpy array in meters.
        """
        u, v = pixel
        x = (u - self.cx) * depth / self.fx
        y = (v - self.cy) * depth / self.fy
        z = depth
        return np.array([x, y, z], dtype=np.float64)


@dataclass
class RGBDFrame:
    """A pair of aligned RGB and depth frames."""

    color: np.ndarray  # (H, W, 3) uint8 BGR
    depth: np.ndarray  # (H, W) float32 in meters
    intrinsics: CameraIntrinsics
    timestamp: float = 0.0


class RealSenseCamera:
    """Manages Intel RealSense pipeline for streaming RGB-D frames.

    Supports both live hardware streaming and .bag file playback.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        bag_file: Optional[str] = None,
    ) -> None:
        if rs is None:
            raise RuntimeError(
                "pyrealsense2 is required for RealSenseCamera. "
                "Install with: pip install pyrealsense2"
            )

        self._width = width
        self._height = height
        self._fps = fps
        self._bag_file = bag_file

        self._pipeline: Optional[rs.pipeline] = None
        self._align: Optional[rs.align] = None
        self._profile: Optional[rs.pipeline_profile] = None
        self._intrinsics: Optional[CameraIntrinsics] = None

    def start(self) -> None:
        """Start the RealSense pipeline."""
        self._pipeline = rs.pipeline()
        config = rs.config()

        if self._bag_file:
            logger.info("Opening bag file: %s", self._bag_file)
            config.enable_device_from_file(self._bag_file, repeat_playback=True)
        else:
            config.enable_stream(
                rs.stream.color, self._width, self._height, rs.format.bgr8, self._fps
            )
            config.enable_stream(
                rs.stream.depth, self._width, self._height, rs.format.z16, self._fps
            )

        self._profile = self._pipeline.start(config)

        # Align depth to color frame
        self._align = rs.align(rs.stream.color)

        # Extract intrinsics from the color stream
        color_stream = self._profile.get_stream(rs.stream.color)
        color_intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        self._intrinsics = CameraIntrinsics(
            width=color_intrinsics.width,
            height=color_intrinsics.height,
            fx=color_intrinsics.fx,
            fy=color_intrinsics.fy,
            cx=color_intrinsics.ppx,
            cy=color_intrinsics.ppy,
        )
        logger.info(
            "RealSense started: %dx%d, fx=%.1f, fy=%.1f",
            self._intrinsics.width,
            self._intrinsics.height,
            self._intrinsics.fx,
            self._intrinsics.fy,
        )

    def read_frame(self) -> Optional[RGBDFrame]:
        """Read the next aligned RGB-D frame.

        Returns:
            RGBDFrame or None if no frame is available.
        """
        if self._pipeline is None or self._align is None or self._intrinsics is None:
            raise RuntimeError("Camera not started. Call start() first.")

        frames = self._pipeline.wait_for_frames(timeout_ms=5000)
        aligned = self._align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()

        if not color_frame or not depth_frame:
            return None

        color_image = np.asanyarray(color_frame.get_data())

        # Convert depth from uint16 (millimeters) to float32 (meters)
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_scale = self._profile.get_device().first_depth_sensor().get_depth_scale()
        depth_meters = depth_raw.astype(np.float32) * depth_scale

        return RGBDFrame(
            color=color_image,
            depth=depth_meters,
            intrinsics=self._intrinsics,
            timestamp=frames.get_timestamp(),
        )

    @property
    def intrinsics(self) -> Optional[CameraIntrinsics]:
        """Return camera intrinsics (available after start)."""
        return self._intrinsics

    def stop(self) -> None:
        """Stop the RealSense pipeline."""
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
            logger.info("RealSense stopped.")

    def __enter__(self) -> "RealSenseCamera":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
