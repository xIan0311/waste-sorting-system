"""Main orchestrator pipeline for the waste sorting system (PC side).

Coordinates: Camera -> Segmentation -> Depth -> Coordinate Transform ->
             Grasp Planning -> MQTT Command Publishing
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import cv2
import numpy as np

from waste_sorting.communication.mqtt_client import MQTTPublisher
from waste_sorting.communication.protocol import (
    CommandMessage,
    CommandType,
    GraspCommand,
)
from waste_sorting.planning.coordinate import CoordinateTransformer
from waste_sorting.planning.grasp_planner import GraspPlanner, GraspSequence
from waste_sorting.utils import (
    colorize_depth,
    draw_detections,
    draw_grasp_sequence,
    setup_logging,
)
from waste_sorting.vision.camera import RealSenseCamera, RGBDFrame
from waste_sorting.vision.depth import DepthEstimator
from waste_sorting.vision.segmentation import SegmentationResult, ZeroShotSegmentor

logger = logging.getLogger(__name__)


class WasteSortingPipeline:
    """Main pipeline that ties all modules together.

    Lifecycle:
        1. initialize() - Load models, connect camera/MQTT
        2. run()        - Main loop: capture -> detect -> plan -> command
        3. shutdown()   - Release all resources
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._cfg = config

        # Modules (initialized in initialize())
        self._camera: Optional[RealSenseCamera] = None
        self._segmentor: Optional[ZeroShotSegmentor] = None
        self._depth_estimator: Optional[DepthEstimator] = None
        self._transformer: Optional[CoordinateTransformer] = None
        self._planner: Optional[GraspPlanner] = None
        self._mqtt: Optional[MQTTPublisher] = None

        # State
        self._running = False
        self._frame_count = 0

    def initialize(self) -> None:
        """Load all models, connect to camera and MQTT broker."""
        setup_logging(self._cfg.get("pipeline", {}).get("log_level", "INFO"))
        logger.info("Initializing Waste Sorting Pipeline...")

        # 1. Camera
        cam_cfg = self._cfg.get("camera", {})
        self._camera = RealSenseCamera(
            width=cam_cfg.get("width", 640),
            height=cam_cfg.get("height", 480),
            fps=cam_cfg.get("fps", 30),
            bag_file=cam_cfg.get("bag_file"),
        )
        self._camera.start()

        # 2. Segmentor (SAM 2)
        seg_cfg = self._cfg.get("segmentation", {})
        self._segmentor = ZeroShotSegmentor(
            model_id=seg_cfg.get("model_id", "facebook/sam2-hiera-small"),
            device=seg_cfg.get("device", "cuda"),
            points_per_side=seg_cfg.get("points_per_side", 32),
            min_area_ratio=seg_cfg.get("min_area_ratio", 0.001),
            max_area_ratio=seg_cfg.get("max_area_ratio", 0.25),
            pred_iou_thresh=seg_cfg.get("pred_iou_thresh", 0.86),
            stability_score_thresh=seg_cfg.get("stability_score_thresh", 0.92),
        )
        self._segmentor.load_model()

        # 3. Depth Estimator (Depth Anything V2)
        depth_cfg = self._cfg.get("depth_estimation", {})
        self._depth_estimator = DepthEstimator(
            model_id=depth_cfg.get("model_id", "depth-anything/Depth-Anything-V2-Small"),
            device=depth_cfg.get("device", "cuda"),
        )
        self._depth_estimator.load_model()

        # 4. Coordinate Transformer
        coord_cfg = self._cfg.get("coordinate", {})
        cam_to_robot = np.array(
            coord_cfg.get("camera_to_robot", np.eye(4).tolist()),
            dtype=np.float64,
        )
        self._transformer = CoordinateTransformer(
            intrinsics=self._camera.intrinsics,
            camera_to_robot=cam_to_robot,
        )

        # 5. Grasp Planner
        plan_cfg = self._cfg.get("planning", {})
        self._planner = GraspPlanner(
            trash_bin_position=plan_cfg.get("trash_bin_position", [200.0, 0.0, 50.0]),
            approach_height=plan_cfg.get("approach_height", 50.0),
            grasp_height_offset=plan_cfg.get("grasp_height_offset", 5.0),
            sort_order=plan_cfg.get("sort_order", "far_to_near"),
        )

        # 6. MQTT Publisher
        mqtt_cfg = self._cfg.get("mqtt", {})
        self._mqtt = MQTTPublisher(
            broker_host=mqtt_cfg.get("broker_host", "localhost"),
            broker_port=mqtt_cfg.get("broker_port", 1883),
            client_id=mqtt_cfg.get("pc_client_id", "waste_sorting_pc"),
            command_topic=mqtt_cfg.get("command_topic", "waste_sorting/commands"),
            status_topic=mqtt_cfg.get("status_topic", "waste_sorting/status"),
            qos=mqtt_cfg.get("qos", 1),
            keepalive=mqtt_cfg.get("keepalive", 60),
        )
        self._mqtt.connect()

        logger.info("Pipeline initialized successfully.")

    def process_frame(self, frame: RGBDFrame) -> Optional[GraspSequence]:
        """Process a single RGB-D frame through the full pipeline.

        Args:
            frame: An RGBDFrame from the camera.

        Returns:
            GraspSequence if objects detected, None otherwise.
        """
        assert self._segmentor is not None
        assert self._depth_estimator is not None
        assert self._transformer is not None
        assert self._planner is not None

        # --- Step 1: Zero-shot segmentation ---
        t0 = time.time()
        seg_result: SegmentationResult = self._segmentor.segment(frame.color)
        t_seg = time.time() - t0
        logger.info("Segmentation: %d objects in %.2fs", seg_result.num_objects, t_seg)

        if seg_result.num_objects == 0:
            return None

        # --- Step 2: Depth estimation (Depth Anything V2 for hole filling) ---
        t0 = time.time()
        mono_depth = self._depth_estimator.estimate(frame.color)
        fused_depth = self._depth_estimator.fuse_with_realsense(mono_depth, frame.depth)
        t_depth = time.time() - t0
        logger.info("Depth estimation + fusion: %.2fs", t_depth)

        # --- Step 3: Get 3D positions for each object ---
        positions: list[np.ndarray] = []
        confidences: list[float] = []
        object_ids: list[int] = []
        valid_objects = []

        for obj in seg_result.objects:
            depth_value = self._transformer.get_depth_at_mask(fused_depth, obj.mask)
            if depth_value < 0.01:
                logger.warning("Object %d has no valid depth, skipping.", obj.object_id)
                continue

            robot_pos = self._transformer.pixel_to_robot(obj.centroid, depth_value)
            positions.append(robot_pos)
            confidences.append(obj.score)
            object_ids.append(obj.object_id)
            valid_objects.append(obj)

        if not positions:
            logger.info("No objects with valid depth.")
            return None

        # --- Step 4: Plan grasp sequence ---
        sequence = self._planner.plan(positions, confidences, object_ids)

        # --- Visualization ---
        if self._cfg.get("pipeline", {}).get("visualize", False):
            self._visualize(frame, seg_result, fused_depth, sequence, valid_objects)

        return sequence

    def send_grasp_sequence(self, sequence: GraspSequence) -> None:
        """Send the grasp sequence to the robot via MQTT.

        Args:
            sequence: The planned GraspSequence.
        """
        if self._mqtt is None:
            logger.warning("MQTT not connected; cannot send commands.")
            return

        plan_cfg = self._cfg.get("planning", {})
        speed = plan_cfg.get("move_speed", 60)
        bin_pos = sequence.trash_bin_position

        # Send sequence start
        start_msg = CommandMessage(
            command_type=CommandType.SEQUENCE_START.value,
            total_in_sequence=sequence.num_targets,
        )
        self._mqtt.publish_command(start_msg)
        time.sleep(0.2)

        # Send individual grasp commands
        for idx, wp in enumerate(sequence.waypoints):
            grasp_cmd = GraspCommand(
                object_id=wp.object_id,
                target_x=float(wp.position[0]),
                target_y=float(wp.position[1]),
                target_z=float(wp.position[2]),
                approach_x=float(wp.approach_position[0]),
                approach_y=float(wp.approach_position[1]),
                approach_z=float(wp.approach_position[2]),
                place_x=float(bin_pos[0]),
                place_y=float(bin_pos[1]),
                place_z=float(bin_pos[2]),
                speed=speed,
            )
            cmd_msg = CommandMessage(
                command_type=CommandType.GRASP.value,
                sequence_id=idx,
                total_in_sequence=sequence.num_targets,
                grasp=grasp_cmd,
            )

            logger.info(
                "Sending grasp %d/%d (object %d, dist=%.1fmm)",
                idx + 1,
                sequence.num_targets,
                wp.object_id,
                wp.distance_to_bin,
            )
            self._mqtt.publish_command(cmd_msg)

            # Wait for robot acknowledgement
            status = self._mqtt.wait_for_status(timeout=60.0)
            if status is None:
                logger.error("No response from robot for grasp %d.", idx)
                break
            if not status.success:
                logger.error(
                    "Robot reported failure for object %d: %s",
                    wp.object_id,
                    status.message,
                )

        # Send sequence end
        end_msg = CommandMessage(
            command_type=CommandType.SEQUENCE_END.value,
            total_in_sequence=sequence.num_targets,
        )
        self._mqtt.publish_command(end_msg)
        logger.info("Grasp sequence complete.")

    def run(self) -> None:
        """Run the main pipeline loop.

        Captures frames, processes them, and sends commands.
        Press 'q' in the visualization window to stop.
        """
        assert self._camera is not None
        self._running = True
        logger.info("Pipeline running. Press 'q' to stop.")

        try:
            while self._running:
                frame = self._camera.read_frame()
                if frame is None:
                    continue

                self._frame_count += 1
                sequence = self.process_frame(frame)

                if sequence and sequence.num_targets > 0:
                    logger.info(
                        "Frame %d: %d targets planned.",
                        self._frame_count,
                        sequence.num_targets,
                    )
                    self.send_grasp_sequence(sequence)
                    # After a grasp sequence, pause before next detection
                    time.sleep(2.0)

                # Check for quit key
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Quit key pressed.")
                    break

        except KeyboardInterrupt:
            logger.info("Pipeline interrupted by user.")
        finally:
            self._running = False

    def _visualize(
        self,
        frame: RGBDFrame,
        seg_result: SegmentationResult,
        depth: np.ndarray,
        sequence: GraspSequence,
        valid_objects: list,
    ) -> None:
        """Display visualization windows."""
        # Detection overlay
        masks = [obj.mask for obj in seg_result.objects]
        centroids = [obj.centroid for obj in seg_result.objects]
        labels = [obj.label for obj in seg_result.objects]
        scores = [obj.score for obj in seg_result.objects]

        det_vis = draw_detections(frame.color, masks, centroids, labels, scores)

        # Grasp sequence overlay
        all_centroids = [obj.centroid for obj in seg_result.objects]
        order = [wp.object_id for wp in sequence.waypoints]
        seq_vis = draw_grasp_sequence(det_vis, all_centroids, order)

        # Depth visualization
        depth_vis = colorize_depth(depth)

        cv2.imshow("Detections + Grasp Sequence", seq_vis)
        cv2.imshow("Depth Map", depth_vis)

    def shutdown(self) -> None:
        """Release all resources."""
        self._running = False
        if self._camera:
            self._camera.stop()
        if self._mqtt:
            self._mqtt.disconnect()
        cv2.destroyAllWindows()
        logger.info("Pipeline shut down.")

    def __enter__(self) -> "WasteSortingPipeline":
        self.initialize()
        return self

    def __exit__(self, *args: object) -> None:
        self.shutdown()
