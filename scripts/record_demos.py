#!/usr/bin/env python3
"""
Record Teleoperation Demonstrations for SmolVLA Training

Records synchronized camera frames + joint states while you
teleoperate the leader arm. Saves raw episodes to data/episodes/
for later conversion to LeRobot format.

Uses subscribe_joints for joint state and a separate camera twin
connection for frames — both via the Cyberwave SDK. No stream.py needed.

Usage:
    python scripts/record_demos.py --task "Pick up the cheese and place it on the bread"
    python scripts/record_demos.py --task full_sandwich --episodes 10
    python scripts/record_demos.py --list-tasks
"""

import sys
import os
import json
import time
import select
import threading
import click
import yaml
import numpy as np
from pathlib import Path
from datetime import datetime
from rich.console import Console
from rich.prompt import Confirm

sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]

SDK_KEY_TO_NAME = {
    "_1": "shoulder_pan",
    "_2": "shoulder_lift",
    "_3": "elbow_flex",
    "_4": "wrist_flex",
    "_5": "wrist_roll",
    "_6": "gripper",
}


class DemoRecorder:
    """Records teleoperation demos: camera frames + joint states via Cyberwave SDK."""

    def __init__(self, config_path="config/robot.yaml", vla_config_path="config/vla.yaml"):
        with open(config_path) as f:
            self.robot_config = yaml.safe_load(f)
        with open(vla_config_path) as f:
            self.vla_config = yaml.safe_load(f)

        self.robot = None
        self.cw = None
        self._camera_twin = None
        self._has_camera = False

        self._joint_positions = {name: 0.0 for name in JOINT_NAMES}
        self._joint_lock = threading.Lock()
        self._got_first_update = threading.Event()

        self.read_source = "edge_leader"

    def connect(self):
        """Connect to Cyberwave SDK, subscribe to joints, and connect camera twin."""
        from cyberwave import Cyberwave

        cw_cfg = self.robot_config["cyberwave"]
        self.cw = Cyberwave(api_key=cw_cfg["api_key"])
        self.cw.affect("live")

        # Connect to robot twin
        self.robot = self.cw.twin(
            cw_cfg["twin_type"],
            twin_id=cw_cfg["twin_id"],
            environment_id=cw_cfg["environment_id"],
        )

        # Subscribe to joint updates
        self.robot.subscribe_joints(self._on_joint_update)

        console.print(f"[yellow]Waiting for joint state ({self.read_source})...[/yellow]")
        if self._got_first_update.wait(timeout=10):
            console.print("[green]✓ Connected to robot — receiving joint state[/green]")
        else:
            console.print("[yellow]⚠ No joint state received — will record zeros[/yellow]")

        # Connect to camera twin directly (separate from robot twin)
        self._has_camera = False
        self._camera_twin = None
        camera_twin_id = cw_cfg.get("camera_twin_id")

        if camera_twin_id:
            console.print("[yellow]Connecting to camera twin...[/yellow]")
            try:
                self._camera_twin = self.cw.twin(
                    cw_cfg["twin_type"],
                    twin_id=camera_twin_id,
                    environment_id=cw_cfg["environment_id"],
                )
                time.sleep(3)

                frame_bytes = self._camera_twin.get_latest_frame()
                if frame_bytes and len(frame_bytes) > 500:
                    console.print(f"[green]✓ Camera connected ({len(frame_bytes)} bytes)[/green]")
                    self._has_camera = True
                else:
                    console.print(f"[yellow]⚠ Camera frame too small ({len(frame_bytes) if frame_bytes else 0} bytes)[/yellow]")
            except Exception as e:
                console.print(f"[yellow]⚠ Camera twin failed: {e}[/yellow]")
        else:
            console.print("[yellow]⚠ No camera_twin_id in robot.yaml — recording without video[/yellow]")

        if not self._has_camera:
            console.print("[yellow]⚠ Recording without video[/yellow]")

        time.sleep(1)

    def _on_joint_update(self, data):
        """Callback for subscribe_joints — stores latest positions."""
        source = data.get("source_type", "")
        if source != self.read_source:
            return

        positions = data.get("positions", {})
        with self._joint_lock:
            for sdk_key, rad_value in positions.items():
                joint_name = SDK_KEY_TO_NAME.get(sdk_key)
                if joint_name:
                    self._joint_positions[joint_name] = float(rad_value)

        self._got_first_update.set()

    def get_joint_state(self):
        """Read current leader arm joint positions in radians."""
        with self._joint_lock:
            return [self._joint_positions[name] for name in JOINT_NAMES]

    def get_frame(self):
        """Capture a frame via camera twin's get_latest_frame()."""
        if not self._has_camera or self._camera_twin is None:
            return None
        try:
            import cv2

            jpg_bytes = self._camera_twin.get_latest_frame()
            if not jpg_bytes or len(jpg_bytes) < 500:
                return None

            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                frame = cv2.resize(frame, (640, 480))
            return frame
        except Exception:
            return None

    def record_episode(self, task_instruction, output_dir, episode_idx):
        """Record a single episode of teleoperation."""
        episode_data = {
            "task": task_instruction,
            "joint_names": JOINT_NAMES,
            "fps": 30,
            "frames": [],
            "states": [],
            "actions": [],
            "timestamps": [],
        }

        episode_dir = Path(output_dir) / f"episode_{episode_idx:04d}"
        frames_dir = episode_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        console.print(f"\n[bold cyan]── Episode {episode_idx} ──[/bold cyan]")
        console.print(f"  Task: {task_instruction}")
        console.print(f"  [yellow]Move the leader arm to perform the task.[/yellow]")
        console.print(f"  Press ENTER to START recording, then ENTER again to STOP.\n")

        input("  >> Press ENTER to START recording...")
        console.print("  [bold green]🔴 RECORDING...[/bold green]")

        start_time = time.time()
        frame_idx = 0
        target_dt = 1.0 / 30

        try:
            while True:
                loop_start = time.time()

                state = self.get_joint_state()
                timestamp = time.time() - start_time

                frame = self.get_frame()
                frame_path = None
                if frame is not None:
                    import cv2
                    frame_path = str(frames_dir / f"frame_{frame_idx:06d}.jpg")
                    cv2.imwrite(frame_path, frame)

                episode_data["states"].append(state)
                episode_data["timestamps"].append(timestamp)
                if frame_path:
                    episode_data["frames"].append(frame_path)

                frame_idx += 1

                if frame_idx % 30 == 0:
                    elapsed = time.time() - start_time
                    has_vid = "🎥" if len(episode_data["frames"]) > 0 else "⚠️"
                    console.print(
                        f"  [dim]  {elapsed:.1f}s | {frame_idx} frames {has_vid} | "
                        f"pan={state[0]:.3f} lift={state[1]:.3f} "
                        f"elbow={state[2]:.3f} gripper={state[5]:.3f}[/dim]"
                    )

                elapsed = time.time() - loop_start
                sleep_time = max(0, target_dt - elapsed)
                time.sleep(sleep_time)

                if select.select([sys.stdin], [], [], 0.0)[0]:
                    sys.stdin.readline()
                    break

        except KeyboardInterrupt:
            pass

        duration = time.time() - start_time
        num_video_frames = len(episode_data["frames"])
        console.print(
            f"  [bold green]⏹ STOPPED — {frame_idx} frames "
            f"({num_video_frames} with video) in {duration:.1f}s[/bold green]"
        )

        for i in range(len(episode_data["states"]) - 1):
            episode_data["actions"].append(episode_data["states"][i + 1])
        if episode_data["states"]:
            episode_data["actions"].append(episode_data["states"][-1])

        meta_path = episode_dir / "episode.json"
        meta = {
            "task": task_instruction,
            "joint_names": JOINT_NAMES,
            "fps": 30,
            "num_frames": frame_idx,
            "num_video_frames": num_video_frames,
            "duration_s": duration,
            "num_states": len(episode_data["states"]),
            "has_video": num_video_frames > 0,
            "timestamp": datetime.now().isoformat(),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        np.save(episode_dir / "states.npy", np.array(episode_data["states"], dtype=np.float32))
        np.save(episode_dir / "actions.npy", np.array(episode_data["actions"], dtype=np.float32))
        np.save(episode_dir / "timestamps.npy", np.array(episode_data["timestamps"], dtype=np.float64))

        console.print(f"  [green]✓ Saved to {episode_dir}[/green]")
        return episode_data

    def cleanup(self):
        pass


@click.command()
@click.option("--task", default=None, help="Task instruction (or task key from vla.yaml)")
@click.option("--episodes", default=5, help="Number of episodes to record")
@click.option("--output", default="data/episodes", help="Output directory")
@click.option("--config", default="config/robot.yaml", help="Robot config")
@click.option("--vla-config", default="config/vla.yaml", help="VLA config")
@click.option("--list-tasks", is_flag=True, help="List available tasks")
@click.option("--source", default="edge_leader", help="Read source: edge_leader or edge_follower")
def main(task, episodes, output, config, vla_config, list_tasks, source):
    """Record teleoperation demonstrations for VLA training."""

    with open(vla_config) as f:
        vla_cfg = yaml.safe_load(f)

    tasks = vla_cfg.get("tasks", {})

    if list_tasks:
        console.print("\n[bold]Available tasks:[/bold]")
        for key, instruction in tasks.items():
            console.print(f"  {key:>25s}: {instruction}")
        return

    if task is None:
        console.print("[red]Specify --task (use --list-tasks to see options)[/red]")
        return

    task_instruction = tasks.get(task, task)

    console.print("[bold magenta]═══ DEMO RECORDER ═══[/bold magenta]")
    console.print(f"Task: {task_instruction}")
    console.print(f"Episodes: {episodes}")
    console.print(f"Output: {output}")
    console.print(f"Reading from: {source}")
    console.print(f"Camera: via camera twin\n")

    recorder = DemoRecorder(config, vla_config)
    recorder.read_source = source
    recorder.connect()

    recorded = 0
    for i in range(episodes):
        try:
            recorder.record_episode(task_instruction, output, i)
            recorded += 1

            if i < episodes - 1:
                if not Confirm.ask(f"\n  Record next episode ({i + 2}/{episodes})?"):
                    break
                console.print("  [cyan]Reset the arm to start position...[/cyan]")
                time.sleep(2)
        except Exception as e:
            console.print(f"[red]Error in episode {i}: {e}[/red]")
            if not Confirm.ask("Continue?"):
                break

    recorder.cleanup()

    console.print(f"\n[bold green]═══ DONE: {recorded}/{episodes} episodes recorded ═══[/bold green]")
    console.print(f"Episodes saved to: {output}/")
    console.print(f"\nNext step: python scripts/convert_dataset.py")


if __name__ == "__main__":
    main()