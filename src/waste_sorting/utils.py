"""Shared utilities for the waste sorting system."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(level: str = "INFO") -> None:
    """Configure logging for the application.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR).
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


def draw_detections(
    image: np.ndarray,
    masks: list[np.ndarray],
    centroids: list[tuple[int, int]],
    labels: list[str],
    scores: list[float],
    alpha: float = 0.4,
) -> np.ndarray:
    """Draw segmentation masks and labels on an image.

    Args:
        image: (H, W, 3) BGR image.
        masks: List of (H, W) bool masks.
        centroids: List of (u, v) centroid positions.
        labels: List of text labels.
        scores: List of confidence scores.
        alpha: Mask overlay transparency.

    Returns:
        Annotated image copy.
    """
    vis = image.copy()

    # Generate distinct colors for each object
    colors = _generate_colors(len(masks))

    for mask, centroid, label, score, color in zip(masks, centroids, labels, scores, colors):
        # Overlay mask
        overlay = vis.copy()
        overlay[mask] = color
        vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)

        # Draw centroid
        cv2.circle(vis, centroid, 5, (0, 0, 255), -1)

        # Draw label
        text = f"{label} ({score:.2f})"
        cv2.putText(
            vis,
            text,
            (centroid[0] + 8, centroid[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return vis


def draw_grasp_sequence(
    image: np.ndarray,
    centroids: list[tuple[int, int]],
    order: list[int],
) -> np.ndarray:
    """Draw the grasp sequence order on an image with arrows.

    Args:
        image: (H, W, 3) BGR image.
        centroids: List of (u, v) centroids (indexed by object_id).
        order: Ordered list of object_ids for grasp sequence.

    Returns:
        Annotated image copy.
    """
    vis = image.copy()

    for seq_idx, obj_id in enumerate(order):
        if obj_id >= len(centroids):
            continue
        pt = centroids[obj_id]

        # Draw sequence number
        cv2.circle(vis, pt, 18, (0, 200, 0), -1)
        cv2.putText(
            vis,
            str(seq_idx + 1),
            (pt[0] - 6, pt[1] + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Draw arrow to next object in sequence
        if seq_idx < len(order) - 1:
            next_id = order[seq_idx + 1]
            if next_id < len(centroids):
                next_pt = centroids[next_id]
                cv2.arrowedLine(vis, pt, next_pt, (0, 255, 255), 2, tipLength=0.05)

    return vis


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """Convert a depth map to a colorized visualization.

    Args:
        depth: (H, W) float32 depth map.

    Returns:
        (H, W, 3) uint8 colorized depth image (BGR).
    """
    # Normalize to 0-255
    d_min, d_max = depth.min(), depth.max()
    if d_max - d_min > 1e-6:
        normalized = ((depth - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(depth, dtype=np.uint8)

    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    return colored


def _generate_colors(n: int) -> list[tuple[int, int, int]]:
    """Generate n visually distinct BGR colors."""
    colors = []
    for i in range(n):
        hue = int(180 * i / max(n, 1))
        hsv = np.uint8([[[hue, 200, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        colors.append(tuple(int(c) for c in bgr[0, 0]))
    return colors
