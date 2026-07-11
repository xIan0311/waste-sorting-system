#!/usr/bin/env python3
"""PC-side entry point for the Waste Sorting System.

Runs the full vision pipeline: camera capture, SAM 2 segmentation,
Depth Anything V2 depth estimation, grasp planning, and MQTT command
publishing.

Usage:
    python scripts/run_pc.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from waste_sorting.pipeline import WasteSortingPipeline  # noqa: E402
from waste_sorting.utils import load_config, setup_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Waste Sorting System - PC Side (Vision + Planning)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config.get("pipeline", {}).get("log_level", "INFO"))

    pipeline = WasteSortingPipeline(config)
    try:
        pipeline.initialize()
        pipeline.run()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        pipeline.shutdown()


if __name__ == "__main__":
    main()
