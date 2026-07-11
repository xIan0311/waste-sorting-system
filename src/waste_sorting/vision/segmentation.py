"""Zero-shot instance segmentation using SAM 2 (Segment Anything Model 2)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class DetectedObject:
    """A single detected object with its mask and metadata."""

    mask: np.ndarray  # (H, W) bool
    score: float  # Predicted IoU / confidence
    area: int  # Number of pixels in the mask
    centroid: tuple[int, int]  # (u, v) pixel coordinate of the mask centroid
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) bounding box
    label: str = "object"
    object_id: int = 0


@dataclass
class SegmentationResult:
    """Result of running segmentation on a single frame."""

    objects: list[DetectedObject] = field(default_factory=list)
    num_objects: int = 0


def _compute_centroid(mask: np.ndarray) -> tuple[int, int]:
    """Compute the centroid (u, v) of a binary mask."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0)
    return (int(np.mean(xs)), int(np.mean(ys)))


def _compute_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Compute the bounding box (x1, y1, x2, y2) of a binary mask."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys)))


class ZeroShotSegmentor:
    """Zero-shot object segmentation using SAM 2 automatic mask generation.

    Uses the Hugging Face Transformers pipeline for SAM 2 to automatically
    segment all objects in the scene without any class-specific training.
    """

    def __init__(
        self,
        model_id: str = "facebook/sam2-hiera-small",
        device: str = "cuda",
        points_per_side: int = 32,
        min_area_ratio: float = 0.001,
        max_area_ratio: float = 0.25,
        pred_iou_thresh: float = 0.86,
        stability_score_thresh: float = 0.92,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._points_per_side = points_per_side
        self._min_area_ratio = min_area_ratio
        self._max_area_ratio = max_area_ratio
        self._pred_iou_thresh = pred_iou_thresh
        self._stability_score_thresh = stability_score_thresh

        self._generator: Optional[object] = None

    def load_model(self) -> None:
        """Load the SAM 2 model and create the automatic mask generator."""
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2

        logger.info("Loading SAM 2 model: %s", self._model_id)

        # Map HuggingFace model IDs to checkpoint names
        model_cfg_map = {
            "facebook/sam2-hiera-tiny": ("sam2_hiera_t.yaml", "sam2_hiera_tiny.pt"),
            "facebook/sam2-hiera-small": ("sam2_hiera_s.yaml", "sam2_hiera_small.pt"),
            "facebook/sam2-hiera-base-plus": (
                "sam2_hiera_b+.yaml",
                "sam2_hiera_base_plus.pt",
            ),
            "facebook/sam2-hiera-large": ("sam2_hiera_l.yaml", "sam2_hiera_large.pt"),
        }

        if self._model_id in model_cfg_map:
            model_cfg, checkpoint = model_cfg_map[self._model_id]
            sam2_model = build_sam2(
                model_cfg,
                checkpoint,
                device=self._device,
            )
        else:
            # Fallback: try using transformers pipeline
            self._load_with_transformers()
            return

        self._generator = SAM2AutomaticMaskGenerator(
            model=sam2_model,
            points_per_side=self._points_per_side,
            pred_iou_thresh=self._pred_iou_thresh,
            stability_score_thresh=self._stability_score_thresh,
        )

        logger.info("SAM 2 model loaded successfully on %s", self._device)

    def _load_with_transformers(self) -> None:
        """Fallback: load SAM 2 using Hugging Face transformers."""
        from transformers import pipeline

        logger.info("Loading SAM 2 via transformers pipeline: %s", self._model_id)
        self._generator = pipeline(
            "mask-generation",
            model=self._model_id,
            device=0 if self._device == "cuda" and torch.cuda.is_available() else -1,
            points_per_batch=64,
        )
        logger.info("SAM 2 transformers pipeline loaded.")

    def segment(self, image: np.ndarray) -> SegmentationResult:
        """Run zero-shot segmentation on an RGB image.

        Args:
            image: (H, W, 3) uint8 image in BGR or RGB format.

        Returns:
            SegmentationResult with all detected objects.
        """
        if self._generator is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        import cv2
        from PIL import Image

        # Convert BGR to RGB if needed (SAM expects RGB)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        total_pixels = image.shape[0] * image.shape[1]

        # Run automatic mask generation
        if hasattr(self._generator, "generate"):
            # Using SAM2AutomaticMaskGenerator directly
            masks_data = self._generator.generate(rgb_image)
        else:
            # Using transformers pipeline
            pil_image = Image.fromarray(rgb_image)
            outputs = self._generator(pil_image, points_per_batch=64)
            masks_data = self._convert_pipeline_output(outputs)

        # Filter and convert masks to DetectedObject list
        objects: list[DetectedObject] = []
        for idx, mask_info in enumerate(masks_data):
            mask = mask_info["segmentation"].astype(bool)
            area = int(np.sum(mask))
            score = float(mask_info.get("predicted_iou", mask_info.get("score", 0.0)))

            # Filter by area ratio
            area_ratio = area / total_pixels
            if area_ratio < self._min_area_ratio or area_ratio > self._max_area_ratio:
                continue

            centroid = _compute_centroid(mask)
            bbox = _compute_bbox(mask)

            obj = DetectedObject(
                mask=mask,
                score=score,
                area=area,
                centroid=centroid,
                bbox=bbox,
                label="waste",
                object_id=idx,
            )
            objects.append(obj)

        # Sort by score descending
        objects.sort(key=lambda o: o.score, reverse=True)
        for i, obj in enumerate(objects):
            obj.object_id = i

        logger.info("Detected %d objects after filtering.", len(objects))
        return SegmentationResult(objects=objects, num_objects=len(objects))

    @staticmethod
    def _convert_pipeline_output(outputs: dict) -> list[dict]:
        """Convert transformers pipeline output to SAM2-style mask list."""
        masks_data = []
        masks = outputs.get("masks", [])
        scores = outputs.get("scores", [])
        for mask, score in zip(masks, scores):
            mask_np = np.array(mask)
            masks_data.append({
                "segmentation": mask_np,
                "score": float(score),
            })
        return masks_data
