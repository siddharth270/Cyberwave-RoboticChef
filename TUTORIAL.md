# Building an Autonomous Sandwich-Making Robot with Cyberwave & SmolVLA

*A step-by-step tutorial on training a Vision-Language-Action model for real-world robotic manipulation using the SO-101 arm and Cyberwave platform.*

## Introduction

What if you could teach a robot to make a sandwich just by showing it a few times? That's exactly what we built — a system where you physically demonstrate the task through teleoperation, and a 450M-parameter VLA model learns to replicate it autonomously.

This tutorial walks through the entire pipeline: hardware setup, Cyberwave integration, demonstration recording, SmolVLA training, and deployment.

## Prerequisites

- SO-101 dual robotic arms (leader + follower)
- Raspberry Pi 4 with Cyberwave Edge Core installed
- Logitech C275 USB webcam
- Cyberwave account with API key
- Python 3.10+, Google Colab (for training)

## Step 1: Setting Up Cyberwave

### Install the Edge Core on Raspberry Pi

```bash
ssh your_user@raspberry_pi_ip
curl -fsSL https://cyberwave.com/install.sh | bash
sudo cyberwave edge install
```

Follow the prompts to log in and select your environment. The CLI will install a systemd service and Docker driver for the SO-101.

### Calibrate the Arms

Run calibration from inside the driver container:

```bash
# Follower (12V arm)
docker exec -it $(docker ps -q --filter name=cyberwave-driver) \
    python -m scripts.cw_calibrate --type follower --port /dev/ttyACM1 --id follower1

# Leader (5V arm)
docker exec -it $(docker ps -q --filter name=cyberwave-driver) \
    python -m scripts.cw_calibrate --type leader --port /dev/ttyACM0 --id leader1
```

### Connect via the Python SDK

```python
from cyberwave import Cyberwave

cw = Cyberwave(api_key="your_api_key")
cw.affect("live")  # Essential — starts MQTT connection

robot = cw.twin(
    "the-robot-studio/so101",
    twin_id="your_twin_id",
    environment_id="your_env_id",
)
```

**Key discovery:** `cw.affect("live")` must be called before any robot interaction. Without it, MQTT never connects and all joint commands silently fail.

## Step 2: Understanding the Cyberwave SDK

### Reading Joint State

The SDK's `joints.get()` and `joints.get_all()` don't work with the SO-101 driver. Instead, use `subscribe_joints()`:

```python
import threading

positions = {}
lock = threading.Lock()

SDK_KEY_TO_NAME = {
    "_1": "shoulder_pan", "_2": "shoulder_lift",
    "_3": "elbow_flex", "_4": "wrist_flex",
    "_5": "wrist_roll", "_6": "gripper",
}

def on_joint_update(data):
    if data.get("source_type") != "edge_leader":
        return
    with lock:
        for key, val in data["positions"].items():
            name = SDK_KEY_TO_NAME.get(key)
            if name:
                positions[name] = float(val)

robot.subscribe_joints(on_joint_update)
```

### Sending Joint Commands

Commands work with standard joint names:

```python
robot.joints.set("shoulder_pan", 30, degrees=True)
robot.joints.set("gripper", 10, degrees=True)
```

### Capturing Camera Frames

The robot twin's `get_latest_frame()` returns tiny thumbnails. Instead, connect to the **camera twin** directly:

```python
camera = cw.twin(
    "the-robot-studio/so101",
    twin_id="your_camera_twin_id",
    environment_id="your_env_id",
)
import time
time.sleep(3)  # Let WebRTC connect

jpg_bytes = camera.get_latest_frame()  # Real JPEG frame
```

## Step 3: Recording Demonstrations

With teleoperation running, we record synchronized joint states + camera frames:

```bash
python scripts/record_demos.py \
    --task "Make a sandwich with bread, cheese, and bread on top" \
    --episodes 10
```

Each episode captures:
- Joint positions at 30Hz via `subscribe_joints()`
- Camera frames via `camera_twin.get_latest_frame()`
- Saved as NumPy arrays + JPEG frames

**Tip:** Record 10-15 consistent demonstrations. Vary the starting positions slightly between episodes for better generalization.

## Step 4: Converting to LeRobot Format

LeRobot v3.0 expects a specific dataset structure with parquet files, video, and metadata:

```bash
python scripts/convert_dataset.py
```

Then rebuild using LeRobot's native API for guaranteed compatibility:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset.create(
    repo_id="your_username/sandwich-bot-demos",
    fps=30,
    robot_type="so101_follower",
    features=features,
    root="data/rebuilt",
)

for episode in episodes:
    for frame in episode:
        dataset.add_frame({
            "observation.state": state,
            "action": action,
            "observation.images.image": camera_frame,
            "task": "Make a sandwich",
        })
    dataset.save_episode()

dataset.finalize()
```

## Step 5: Fine-tuning SmolVLA

SmolVLA is a 450M-parameter VLA pre-trained on SO100/SO101 community data. Fine-tuning on your specific task takes ~1.5 hours on a T4 GPU:

```bash
lerobot-train \
    --policy.path=lerobot/smolvla_base \
    --dataset.repo_id=your_username/sandwich-bot-demos \
    --dataset.root=data/rebuilt \
    --batch_size=8 \
    --steps=5000 \
    --policy.device=cuda \
    --rename_map='{"observation.images.image": "observation.images.camera1"}'
```

## Step 6: Deploying for Inference

Run the trained model in a closed loop:

```bash
python scripts/run_sandwich_vla.py --mode sequence --device mps --hz 10
```

The inference loop:
1. Captures camera frame via Cyberwave SDK
2. Reads current joint state via `subscribe_joints()`
3. Feeds both + language instruction to SmolVLA
4. Model outputs 6 joint targets
5. Sends to robot via `joints.set()`
6. Repeats at 10Hz

## Lessons Learned

1. **Cyberwave is powerful but has SDK quirks** — document everything, test each API call independently
2. **10 demonstrations is surprisingly enough** for SmolVLA on simple tasks
3. **Dataset format is the hardest part** — use LeRobot's native API, don't build parquet manually
4. **Camera access matters** — use the camera twin UUID, not the robot twin
5. **Start simple** — get hardcoded pick-and-place working before adding ML

## Conclusion

We demonstrated that a complete imitation learning pipeline — from teleoperation to autonomous execution — can be built in under 3 weeks using Cyberwave and SmolVLA. The key insight is that modern VLA models need remarkably few demonstrations when the base model is pre-trained on similar robots.

---

*Built by Siddharth Mehta as part of the Cyberwave Builder Program.*
