#!/usr/bin/env python3
"""
Run SmolVLA Inference — Autonomous Sandwich Making

Runs the fine-tuned SmolVLA model in a closed-loop:
    Camera frame + Language instruction → Joint actions → Robot

Usage:
    python scripts/run_sandwich_vla.py --mode sequence --device mps --hz 10
    python scripts/run_sandwich_vla.py --task "Pick up the cheese" --device mps
    python scripts/run_sandwich_vla.py --model path/to/model --mode sequence
"""

import sys
import time
import signal
import threading
import click
import yaml
import numpy as np
from pathlib import Path
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]

JOINT_LIMITS = {
    "shoulder_pan":  (-1.57, 1.57),   # ±90° in radians
    "shoulder_lift": (-1.57, 1.57),
    "elbow_flex":    (-1.57, 1.57),
    "wrist_flex":    (-1.57, 1.57),
    "wrist_roll":    (-1.57, 1.57),
    "gripper":       (-0.52, 1.05),    # -30° to 60° in radians
}

SDK_KEY_TO_NAME = {
    "_1": "shoulder_pan", "_2": "shoulder_lift",
    "_3": "elbow_flex", "_4": "wrist_flex",
    "_5": "wrist_roll", "_6": "gripper",
}

SANDWICH_SEQUENCE = [
    "Pick up the bread and place it on the assembly area",
    "Pick up the cheese and place it on the bread",
    "Pick up the bread and place it on top of the cheese",
]

_stop = False


def signal_handler(sig, frame):
    global _stop
    _stop = True
    console.print("\n[bold red]🛑 STOPPING[/bold red]")


class VLARunner:
    """Runs SmolVLA inference and sends actions to SO-101 via Cyberwave."""

    def __init__(self, model_id, robot_config_path, vla_config_path, device="mps"):
        self.model_id = model_id
        self.device = device

        with open(robot_config_path) as f:
            self.robot_config = yaml.safe_load(f)
        with open(vla_config_path) as f:
            self.vla_config = yaml.safe_load(f)

        self.model = None
        self.robot = None
        self.cw = None
        self._camera_twin = None
        self._tokenizer = None
        self._joint_positions = {name: 0.0 for name in JOINT_NAMES}
        self._joint_lock = threading.Lock()

    # ──────────────────────────────────────────────
    # Setup
    # ──────────────────────────────────────────────

    def load_model(self):
        """Load SmolVLA model with groot patch."""
        import types
        import torch

        console.print(f"[yellow]Loading model: {self.model_id}...[/yellow]")

        # Patch broken groot module before any lerobot.policies import
        groot_dummy = types.ModuleType("lerobot.policies.groot")
        groot_dummy.GrootConfig = None
        groot_dummy.GrootPolicy = None
        sys.modules["lerobot.policies.groot"] = groot_dummy
        sys.modules["lerobot.policies.groot.configuration_groot"] = groot_dummy
        sys.modules["lerobot.policies.groot.modeling_groot"] = groot_dummy
        sys.modules["lerobot.policies.groot.__init__"] = groot_dummy

        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.model = SmolVLAPolicy.from_pretrained(self.model_id)
        self.model.eval()

        # Load tokenizer for language instructions
        from transformers import AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        )

        console.print(f"[green]✓ Model loaded on {self.device}[/green]")

    def connect_robot(self):
        """Connect to SO-101 via Cyberwave SDK with joint subscription."""
        from cyberwave import Cyberwave

        cw_cfg = self.robot_config["cyberwave"]
        self.cw = Cyberwave(api_key=cw_cfg["api_key"])
        self.cw.affect("live")

        self.robot = self.cw.twin(
            cw_cfg["twin_type"],
            twin_id=cw_cfg["twin_id"],
            environment_id=cw_cfg["environment_id"],
        )

        # Subscribe to follower joints for reading state
        def on_joint_update(data):
            if data.get("source_type") != "edge_follower":
                return
            with self._joint_lock:
                for key, val in data.get("positions", {}).items():
                    name = SDK_KEY_TO_NAME.get(key)
                    if name:
                        self._joint_positions[name] = float(val)

        self.robot.subscribe_joints(on_joint_update)
        time.sleep(3)
        console.print("[green]✓ Robot connected[/green]")

    def connect_camera(self):
        """Connect to camera via Cyberwave camera twin."""
        cw_cfg = self.robot_config["cyberwave"]
        camera_twin_id = cw_cfg.get("camera_twin_id")

        if not camera_twin_id:
            raise RuntimeError("No camera_twin_id in robot.yaml")

        self._camera_twin = self.cw.twin(
            cw_cfg["twin_type"],
            twin_id=camera_twin_id,
            environment_id=cw_cfg["environment_id"],
        )
        time.sleep(3)

        frame_bytes = self._camera_twin.get_latest_frame()
        if frame_bytes and len(frame_bytes) > 500:
            console.print(f"[green]✓ Camera connected ({len(frame_bytes)} bytes)[/green]")
        else:
            raise RuntimeError("Camera twin returned no data")

    # ──────────────────────────────────────────────
    # Observation
    # ──────────────────────────────────────────────

    def _get_joint_state(self):
        """Get current joint positions from subscription."""
        with self._joint_lock:
            return [self._joint_positions[name] for name in JOINT_NAMES]

    def get_observation(self, instruction):
        """
        Build a complete observation batch:
        - Camera frame from camera twin
        - Joint state from subscribe_joints
        - Tokenized language instruction
        """
        import cv2
        import torch

        # Camera frame
        jpg_bytes = self._camera_twin.get_latest_frame()
        if not jpg_bytes or len(jpg_bytes) < 500:
            raise RuntimeError("Camera frame capture failed")

        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (640, 480))

        # Joint state
        state = self._get_joint_state()

        # Tokenize instruction
        tokens = self._tokenizer(
            instruction,
            return_tensors="pt",
            padding="max_length",
            max_length=48,
            truncation=True,
        )

        # Build batch (with batch dimension)
        batch = {
            "observation.images.camera1": torch.from_numpy(
                frame_resized.transpose(2, 0, 1)  # HWC → CHW
            ).float().unsqueeze(0) / 255.0,
            "observation.state": torch.tensor(
                state, dtype=torch.float32
            ).unsqueeze(0),
            "observation.language.tokens": tokens["input_ids"],
            "observation.language.attention_mask": tokens["attention_mask"].bool(),
        }

        return batch, frame

    # ──────────────────────────────────────────────
    # Action
    # ──────────────────────────────────────────────

    def clamp_action(self, action_values):
        """Clamp action to safety limits."""
        clamped = []
        for i, name in enumerate(JOINT_NAMES):
            val = float(action_values[i])
            lo, hi = JOINT_LIMITS.get(name, (-90, 90))
            clamped.append(max(lo, min(hi, val)))
        return clamped

    def send_action(self, action_values):
        """Send joint commands to the robot (model outputs radians)."""
        for i, name in enumerate(JOINT_NAMES):
            self.robot.joints.set(name, action_values[i], degrees=False)

    # ──────────────────────────────────────────────
    # Inference Loop
    # ──────────────────────────────────────────────

    def run(self, instruction, max_steps=500, control_hz=10):
        """Run VLA inference loop for a single task instruction."""
        import torch

        global _stop
        _stop = False

        dt = 1.0 / control_hz
        console.print(f"\n[bold green]▶ Running: \"{instruction}\"[/bold green]")
        console.print(f"  Control: {control_hz} Hz | Max steps: {max_steps}")
        console.print(f"  [dim]Ctrl+C to stop[/dim]\n")

        step = 0
        start_time = time.time()

        try:
            while step < max_steps and not _stop:
                loop_start = time.time()

                # Get observation (includes tokenized language)
                batch, frame = self.get_observation(instruction)

                # Move batch to model device
                import torch
                device = next(self.model.parameters()).device
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                # Predict action
                with torch.no_grad():
                    action = self.model.select_action(batch)

                # Extract action values
                if len(action.shape) > 1:
                    action_values = action[0].cpu().numpy()
                else:
                    action_values = action.cpu().numpy()

                # Safety clamp
                clamped = self.clamp_action(action_values)

                # Send to robot
                self.send_action(clamped)

                # Log every 10 steps
                if step % 10 == 0:
                    elapsed = time.time() - start_time
                    state_str = " ".join(f"{v:.1f}" for v in clamped[:3])
                    console.print(
                        f"  [dim]Step {step:4d} | {elapsed:.1f}s | "
                        f"joints=[{state_str}...] | "
                        f"gripper={clamped[5]:.1f}°[/dim]"
                    )

                step += 1

                # Maintain control frequency
                elapsed = time.time() - loop_start
                time.sleep(max(0, dt - elapsed))

        except KeyboardInterrupt:
            pass

        elapsed = time.time() - start_time
        console.print(f"\n[bold]Completed: {step} steps in {elapsed:.1f}s[/bold]")

    def cleanup(self):
        """Nothing to close — SDK handles cleanup."""
        pass


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

@click.command()
@click.option("--task", default=None, help="Task instruction or key from config")
@click.option("--model", default=None, help="Model ID (HuggingFace or local path)")
@click.option("--config", default="config/robot.yaml", help="Robot config")
@click.option("--vla-config", default="config/vla.yaml", help="VLA config")
@click.option("--device", default="mps", help="Inference device: mps, cuda, cpu")
@click.option("--max-steps", default=300, help="Max steps per task")
@click.option("--hz", default=10.0, help="Control frequency")
@click.option("--mode", type=click.Choice(["single", "sequence"]),
              default="single", help="Single task or full sandwich sequence")
def main(task, model, config, vla_config, device, max_steps, hz, mode):
    """Run SmolVLA for autonomous sandwich making."""

    signal.signal(signal.SIGINT, signal_handler)

    with open(vla_config) as f:
        vla_cfg = yaml.safe_load(f)

    model_id = model or vla_cfg["model"]["repo_id"]
    tasks = vla_cfg.get("tasks", {})

    console.print("[bold magenta]═══ SmolVLA SANDWICH BOT ═══[/bold magenta]\n")

    runner = VLARunner(model_id, config, vla_config, device)
    runner.load_model()
    runner.connect_robot()
    runner.connect_camera()

    try:
        if mode == "sequence":
            console.print("[bold]Running full sandwich sequence...[/bold]\n")
            for i, instruction in enumerate(SANDWICH_SEQUENCE):
                if _stop:
                    break
                console.print(f"\n[bold cyan]── Step {i + 1}/{len(SANDWICH_SEQUENCE)} ──[/bold cyan]")
                runner.run(instruction, max_steps=max_steps, control_hz=hz)
                time.sleep(1)

            console.print("\n[bold green]🥪 Sandwich sequence complete![/bold green]")

        else:
            if task is None:
                console.print("[red]Specify --task or use --mode sequence[/red]")
                return
            instruction = tasks.get(task, task)
            runner.run(instruction, max_steps=max_steps, control_hz=hz)

    finally:
        runner.cleanup()
        console.print("[dim]Done.[/dim]")


if __name__ == "__main__":
    main()