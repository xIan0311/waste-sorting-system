"""Monocular depth estimation using Depth Anything V2."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class DepthEstimator:
    """Monocular depth estimation using Depth Anything V2 via Hugging Face Transformers.

    This produces relative depth maps from a single RGB image. For metric depth,
    the RealSense native depth stream should be preferred. This module is useful
    for filling holes in the RealSense depth or providing depth when only an RGB
    camera is available.
    """

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small",
        device: str = "cuda",
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._pipe: Optional[object] = None

    def load_model(self) -> None:
        """Load the Depth Anything V2 model."""
        from transformers import pipeline

        logger.info("Loading Depth Anything V2: %s", self._model_id)
        device_id = 0 if self._device == "cuda" and torch.cuda.is_available() else -1
        self._pipe = pipeline(
            "depth-estimation",
            model=self._model_id,
            device=device_id,
        )
        logger.info("Depth Anything V2 loaded on %s", self._device)

    def estimate(self, image: np.ndarray) -> np.ndarray:
        """Estimate relative depth from an RGB/BGR image.

        Args:
            image: (H, W, 3) uint8 image in BGR format.

        Returns:
            (H, W) float32 normalized depth map (0.0 = near, 1.0 = far).
        """
        if self._pipe is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert BGR to RGB and then to PIL
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        result = self._pipe(pil_image)
        depth_pil = result["depth"]
        depth_np = np.array(depth_pil, dtype=np.float32)

        # Normalize to [0, 1]
        d_min, d_max = depth_np.min(), depth_np.max()
        if d_max - d_min > 1e-6:
            depth_np = (depth_np - d_min) / (d_max - d_min)
        else:
            depth_np = np.zeros_like(depth_np)

        # Resize to match original image size if different
        h, w = image.shape[:2]
        if depth_np.shape[0] != h or depth_np.shape[1] != w:
            depth_np = cv2.resize(depth_np, (w, h), interpolation=cv2.INTER_LINEAR)

        return depth_np

    def fuse_with_realsense(
        self,
        mono_depth: np.ndarray,
        rs_depth: np.ndarray,
        hole_fill: bool = True,
    ) -> np.ndarray:
        """Fuse monocular relative depth with RealSense metric depth.

        Uses the RealSense depth as the primary source. Where the RealSense
        depth has holes (zero values), optionally fills them using the scaled
        monocular depth.

        Args:
            mono_depth: (H, W) float32 relative depth from Depth Anything [0,1].
            rs_depth: (H, W) float32 metric depth from RealSense in meters.
            hole_fill: Whether to fill holes in RealSense depth.

        Returns:
            (H, W) float32 fused metric depth in meters.
        """
        fused = rs_depth.copy()

        if not hole_fill:
            return fused

        # Find holes in RealSense depth
        holes = rs_depth < 1e-6
        valid = ~holes

        if not np.any(valid) or not np.any(holes):
            return fused

        # Scale monocular depth to match RealSense metric depth range
        # Using least-squares fit on valid pixels: rs_depth ≈ a * mono_depth + b
        mono_valid = mono_depth[valid].flatten()
        rs_valid = rs_depth[valid].flatten()

        if len(mono_valid) < 10:
            return fused

        # Solve for scale and offset
        a_mat = np.stack([mono_valid, np.ones_like(mono_valid)], axis=1)
        result = np.linalg.lstsq(a_mat, rs_valid, rcond=None)
        scale, offset = result[0]

        # Fill holes with scaled monocular depth
        filled_values = scale * mono_depth[holes] + offset
        filled_values = np.clip(filled_values, 0.01, 10.0)  # Clamp to reasonable range
        fused[holes] = filled_values

        logger.debug(
            "Filled %d depth holes (scale=%.3f, offset=%.3f)",
            np.sum(holes),
            scale,
            offset,
        )
        return fused
