# Zero-Shot Waste Sorting System

Zero-shot visual recognition combined with depth estimation for automated waste sorting using a robotic arm.

## Overview

This system detects and sorts waste objects (used tissues, packaging bags, etc.) **without any object-specific training**, using a combination of:

- **SAM 2** (Segment Anything Model 2) for zero-shot instance segmentation
- **Depth Anything V2** for monocular depth estimation
- **Intel RealSense** RGB-D camera for metric depth
- **MyCobot M5** 6-axis robot arm with suction pump

Objects are automatically detected, localized in 3D space, and sorted by distance to generate an optimal **far-to-near** grasping sequence.

## Architecture

```
 ┌─────────────────────────────────────────────────────────────┐
 │                    PC Side (Cloud)                          │
 │                                                             │
 │  RealSense ──► SAM 2 Segmentation ──► Depth Fusion ──►     │
 │  Camera        (zero-shot masks)       (DA V2 + RS)        │
 │                                            │                │
 │                                  Coordinate Transform       │
 │                                  (pixel → 3D → robot)      │
 │                                            │                │
 │                                     Grasp Planner           │
 │                                   (far-to-near sort)        │
 │                                            │                │
 │                                      MQTT Publisher  ──────►│
 └─────────────────────────────────────────────────────────────┘
                                              │ MQTT
 ┌─────────────────────────────────────────────────────────────┐
 │                  MyCobot Side (Edge)                        │
 │                                                             │
 │  ◄── MQTT Subscriber ──► Robot Controller ──► Suction Pump │
 │      (receive coords)     (pymycobot SDK)    (GPIO G2/G5)  │
 └─────────────────────────────────────────────────────────────┘
```

## Project Structure

```
waste-sorting-system/
├── configs/
│   └── default.yaml              # All configurable parameters
├── scripts/
│   ├── run_pc.py                 # PC-side entry point
│   └── run_robot.py              # Robot-side entry point
├── src/waste_sorting/
│   ├── vision/
│   │   ├── camera.py             # RealSense RGB-D interface
│   │   ├── segmentation.py       # SAM 2 zero-shot segmentation
│   │   └── depth.py              # Depth Anything V2 estimation
│   ├── planning/
│   │   ├── coordinate.py         # Pixel → 3D → robot frame transform
│   │   └── grasp_planner.py      # Far-to-near grasp sequence
│   ├── communication/
│   │   ├── mqtt_client.py        # MQTT publisher & subscriber
│   │   └── protocol.py           # JSON message protocol
│   ├── robot/
│   │   └── mycobot_controller.py # MyCobot arm + suction pump control
│   ├── pipeline.py               # Main orchestrator
│   └── utils.py                  # Visualization & helpers
├── tests/
├── pyproject.toml
└── README.md
```

## Requirements

### Hardware

| Component | Model | Purpose |
|-----------|-------|---------|
| Camera | Intel RealSense D435/D435i | RGB-D frame capture |
| Robot Arm | myCobot M5_AI (280 series) | 6-axis pick-and-place |
| End Effector | Suction Pump | Vacuum adsorption |
| PC | NVIDIA GPU (CUDA) | AI model inference |

### Software

- Python 3.10+
- CUDA-capable GPU (recommended: RTX 2060+)
- MQTT Broker (e.g., Mosquitto)

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd waste-sorting-system

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -e .

# 4. Install development dependencies (optional)
pip install -e ".[dev]"

# 5. Install MQTT Broker (Ubuntu)
sudo apt install mosquitto mosquitto-clients

# 6. Download SAM 2 checkpoints (if using direct loading)
# See: https://github.com/facebookresearch/sam2
```

## Configuration

Edit `configs/default.yaml` to match your setup:

```yaml
# Camera
camera:
  width: 640
  height: 480

# Segmentation model
segmentation:
  model_id: "facebook/sam2-hiera-small"
  device: "cuda"

# Depth model
depth_estimation:
  model_id: "depth-anything/Depth-Anything-V2-Small"
  device: "cuda"

# Robot
robot:
  serial_port: "/dev/ttyUSB0"   # MyCobot serial port

# MQTT
mqtt:
  broker_host: "192.168.1.100"  # Your MQTT broker IP

# Grasp planning
planning:
  trash_bin_position: [200.0, 0.0, 50.0]  # Calibrate for your setup
  sort_order: "far_to_near"
```

### Camera-to-Robot Calibration

The `coordinate.camera_to_robot` matrix in the config is a 4x4 homogeneous transformation from camera frame to robot base frame. You need to calibrate this for your physical setup using hand-eye calibration.

## Usage

### 1. Start the MQTT Broker

```bash
mosquitto -v
```

### 2. Start the Robot Controller (on MyCobot side)

```bash
python scripts/run_robot.py --config configs/default.yaml
```

### 3. Start the PC Vision Pipeline

```bash
python scripts/run_pc.py --config configs/default.yaml
```

The system will:
1. Capture RGB-D frames from RealSense
2. Segment all objects using SAM 2 (zero-shot)
3. Estimate depth and compute 3D coordinates
4. Sort objects by distance (far-to-near)
5. Send grasp commands to MyCobot via MQTT
6. Robot picks up each object and places it in the trash bin

### Visualization

When `pipeline.visualize: true` in config:
- **Detections + Grasp Sequence**: Shows segmentation masks with numbered grasp order
- **Depth Map**: Colorized depth visualization

Press `q` in the visualization window to stop.

## MQTT Protocol

### Command Topic: `waste_sorting/commands`

```json
{
  "command_type": "grasp",
  "sequence_id": 0,
  "total_in_sequence": 3,
  "grasp": {
    "object_id": 2,
    "target_x": 150.5,
    "target_y": -80.3,
    "target_z": 25.0,
    "approach_x": 150.5,
    "approach_y": -80.3,
    "approach_z": 75.0,
    "place_x": 200.0,
    "place_y": 0.0,
    "place_z": 50.0,
    "speed": 60
  }
}
```

### Status Topic: `waste_sorting/status`

```json
{
  "status_type": "grasp_complete",
  "object_id": 2,
  "success": true,
  "message": "Grasp object 2: success"
}
```

## Key Design Decisions

1. **Far-to-Near Sorting**: Grasping distant objects first avoids arm collision with nearby objects and maintains clear workspace.

2. **Depth Fusion**: RealSense provides metric depth, while Depth Anything V2 fills holes and provides dense depth for challenging surfaces.

3. **Edge-Cloud Split**: Heavy AI inference runs on GPU-equipped PC; lightweight motor control runs on MyCobot's embedded system with MQTT bridging.

## License

MIT
