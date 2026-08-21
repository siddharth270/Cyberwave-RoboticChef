# 🥪 Sandwich Bot — Autonomous Sandwich Making with SO-101 & SmolVLA

[![Cyberwave Physical AI](https://raw.githubusercontent.com/cyberwave-os/.github/main/assets/brand/cyberwave-physical-ai-badge.svg)](https://cyberwave.com)

An autonomous sandwich-making robot powered by the SO-101 robotic arm, Cyberwave platform, and SmolVLA (Vision-Language-Action) imitation learning.

**Give it a voice command → it makes you a sandwich.**

https://github.com/user-attachments/assets/DEMO_VIDEO_LINK_HERE

## Problem Statement

Robotic manipulation in unstructured environments (like kitchens) remains a major challenge. Traditional pick-and-place systems require precise calibration and break when ingredient positions shift by even a centimeter. We need robots that can **see**, **understand language instructions**, and **act** — all in one model.

## Solution

We built an end-to-end sandwich-making robot that uses:

1. **Cyberwave Platform** — Cloud-connected digital twin for teleoperation, episode recording, and remote control of the SO-101 arms
2. **SmolVLA (450M params)** — A Vision-Language-Action model fine-tuned on 10 teleoperation demonstrations to predict joint actions from camera frames + natural language instructions
3. **Leader-Follower Teleoperation** — Record demonstrations by physically moving the leader arm while the follower mirrors and the camera records

The robot takes a simple instruction like *"Make a sandwich with bread and cheese"* and autonomously picks, places, and stacks ingredients.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Robot Hardware | SO-101 dual arms (leader + follower) |
| Edge Compute | Raspberry Pi 4 |
| Camera | Logitech C275 USB webcam |
| Cloud Platform | **Cyberwave** — digital twins, teleoperation, MQTT, WebRTC |
| Robot SDK | Cyberwave Python SDK (`cw.affect("live")`, `subscribe_joints`, `get_latest_frame`) |
| VLA Model | SmolVLA (450M params, pre-trained on SO100/SO101 data) |
| Training Framework | LeRobot (HuggingFace) |
| Training Infra | Google Colab (T4 GPU) |
| Inference | Mac (Apple Silicon MPS) |
| Languages | Python 3.14 |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    TRAINING PIPELINE                      │
│                                                           │
│  Leader Arm ──→ Cyberwave SDK ──→ Joint States + Camera   │
│  (human demos)   (subscribe_joints)   Frames              │
│                       │                                   │
│                       ▼                                   │
│              LeRobot Dataset ──→ SmolVLA Fine-tune        │
│              (10 episodes)       (Colab T4 GPU)           │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                   INFERENCE PIPELINE                      │
│                                                           │
│  "Make a sandwich" ──→ SmolVLA ──→ Joint Actions          │
│  Camera Frame ────────→ (450M)     [6 floats]            │
│  Joint State ─────────→                │                  │
│                                        ▼                  │
│                              Cyberwave SDK                │
│                              joints.set()                 │
│                                        │                  │
│                                        ▼                  │
│                              SO-101 Follower Arm          │
└─────────────────────────────────────────────────────────┘
```

## How Cyberwave Is Used

Cyberwave is the backbone of this entire project:

- **`cw.affect("live")`** — Connects to the robot's MQTT broker for real-time joint streaming
- **`robot.subscribe_joints(callback)`** — Streams leader arm positions at 30Hz during demonstration recording
- **`robot.joints.set(joint, angle, degrees=True)`** — Sends joint commands to the follower arm during inference
- **Camera Twin** — Separate twin connection (`get_latest_frame()`) captures synchronized camera frames through Cyberwave's WebRTC pipeline
- **Digital Twin** — 3D visualization of the robot in the Cyberwave dashboard
- **Edge Core** — Docker-based driver on the Raspberry Pi manages motor communication, camera streaming, and MQTT telemetry
- **Teleoperation** — Leader-follower control for recording demonstrations

## Demo

### Phase 1: Hardcoded Pick & Place
```bash
python scripts/run_sandwich.py --mode full --speed 0.3
```

### Phase 2: VLA Autonomous
```bash
python scripts/run_sandwich_vla.py --mode sequence --device mps --hz 10
```

## Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/sandwich-bot.git
cd sandwich-bot

# Install
pip install cyberwave lerobot pyyaml numpy rich click opencv-python

# Configure (edit with your Cyberwave credentials)
vim config/robot.yaml

# Record demonstrations
python scripts/record_demos.py --task full_sandwich --episodes 10

# Convert dataset
python scripts/convert_dataset.py

# Train (on GPU)
lerobot-train \
    --policy.path=lerobot/smolvla_base \
    --dataset.repo_id=YOUR_USERNAME/sandwich-bot-demos \
    --dataset.root=data/rebuilt \
    --batch_size=8 --steps=5000 \
    --policy.device=cuda

# Deploy
python scripts/run_sandwich_vla.py --mode sequence --device mps
```

## Results

- **10 demonstrations** recorded via Cyberwave teleoperation
- **5,000 training steps** on SmolVLA (T4 GPU, ~1.5 hours)
- **10Hz inference** on Apple Silicon
- Successfully picks and places bread and cheese to assemble a sandwich

## What I Learned

- Cyberwave SDK quirks: `joints.get()` doesn't work on SO-101, but `subscribe_joints()` streams at 30Hz
- Camera must be accessed via the camera twin UUID, not the robot twin
- `cw.affect("live")` is essential — without it, MQTT never connects
- SmolVLA works remarkably well with just 10 demonstrations
- LeRobot v3.0 dataset format requires specific parquet schemas with fixed-size list columns

## Next Steps

- Add more ingredients (lettuce, tomato, condiments)
- Train with more demonstrations (50+) for better generalization
- Integrate GelSight tactile sensors for grip force feedback
- Deploy inference directly on the Raspberry Pi

## Author

**Siddharth Mehta** — MS Computer Science, Northeastern University
- Built as part of the Cyberwave Builder Program
