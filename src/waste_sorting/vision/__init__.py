"""Vision modules: camera, segmentation, and depth estimation."""

from waste_sorting.vision.camera import RealSenseCamera
from waste_sorting.vision.depth import DepthEstimator
from waste_sorting.vision.segmentation import ZeroShotSegmentor

__all__ = ["RealSenseCamera", "ZeroShotSegmentor", "DepthEstimator"]
