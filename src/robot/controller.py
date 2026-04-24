"""
Cyberwave SDK wrapper for SO-101 robotic arm control.

Uses subscribe_joints for real-time joint state reading since
the SDK's get_all()/list() don't populate with the SO-101 driver.
Joint names come as _1 through _6 from the edge and are mapped
to human-readable names.
"""

import time
import yaml
import threading
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List
from rich.console import Console

console = Console()

# Joint names in order matching SO-101 motor IDs 1–6
JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

ARM_JOINTS = JOINT_NAMES[:5]  # exclude gripper for arm-only moves

# Cyberwave SDK uses _1 through _6 for joint keys
SDK_TO_NAME = {f"_{i+1}": name for i, name in enumerate(JOINT_NAMES)}
NAME_TO_SDK = {name: f"_{i+1}" for i, name in enumerate(JOINT_NAMES)}


class RobotController:
    """
    High-level controller for the SO-101 via Cyberwave SDK.

    Reads joint state via subscribe_joints (MQTT streaming),
    sends commands via joints.set().
    """

    def __init__(self, config_path: str = "config/robot.yaml"):
        self.config = self._load_config(config_path)
        self.joint_config = self.config["joints"]
        self.motion_config = self.config["motion"]
        self.safety_config = self.config["safety"]

        # Current known joint positions (radians from SDK, stored as degrees)
        self._current_positions: Dict[str, float] = {j: 0.0 for j in JOINT_NAMES}
        self._positions_lock = threading.Lock()
        self._got_first_update = threading.Event()

        # Which source to read: 'edge_leader' for reading leader arm position
        # during calibration, 'edge_follower' for reading follower state
        self.read_source = "edge_leader"

        # Connection state
        self._connected = False
        self._robot = None
        self._cw = None

    def _load_config(self, path: str) -> dict:
        with open(path, "r") as f:
            return yaml.safe_load(f)

    # ──────────────────────────────────────────────
    # Connection
    # ──────────────────────────────────────────────

    def connect(self, read_source: str = "edge_leader") -> bool:
        """
        Connect to the SO-101 via Cyberwave SDK.

        Args:
            read_source: Which arm to read positions from.
                'edge_leader' = read leader arm (for calibration)
                'edge_follower' = read follower arm (for execution)
        """
        self.read_source = read_source
        try:
            from cyberwave import Cyberwave

            cw_config = self.config["cyberwave"]
            self._cw = Cyberwave(api_key=cw_config["api_key"])
            self._cw.affect("live")  # ensure we're in live mode to get real-time updates

            self._robot = self._cw.twin(
                cw_config["twin_type"],
                twin_id=cw_config["twin_id"],
                environment_id=cw_config["environment_id"],
            )

            console.print(f"[yellow]Connecting to robot (reading {read_source})...[/yellow]")

            # Subscribe to joint updates
            self._robot.subscribe_joints(self._on_joint_update)

            # Wait for first joint state
            if self._got_first_update.wait(timeout=10):
                self._connected = True
                console.print("[green]✓ Connected to SO-101[/green]")
                self._print_joint_state()
                return True
            else:
                console.print("[red]✗ Timeout waiting for joint state[/red]")
                return False

        except Exception as e:
            console.print(f"[red]✗ Connection failed: {e}[/red]")
            return False

    def _on_joint_update(self, data: dict):
        """Callback for subscribe_joints. Stores latest positions."""
        source = data.get("source_type", "")
        if source != self.read_source:
            return

        positions = data.get("positions", {})
        with self._positions_lock:
            for sdk_key, rad_value in positions.items():
                joint_name = SDK_TO_NAME.get(sdk_key)
                if joint_name:
                    self._current_positions[joint_name] = np.degrees(rad_value)

        self._got_first_update.set()

    def disconnect(self):
        """Disconnect from the robot."""
        if self._connected:
            self.go_home()
            self._connected = False
            console.print("[yellow]Disconnected from robot[/yellow]")

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ──────────────────────────────────────────────
    # Joint State
    # ──────────────────────────────────────────────

    def get_joint_positions(self) -> Dict[str, float]:
        """Get current joint positions in degrees."""
        with self._positions_lock:
            return dict(self._current_positions)

    def get_arm_positions(self) -> Dict[str, float]:
        """Get arm joint positions (excluding gripper) in degrees."""
        with self._positions_lock:
            return {j: self._current_positions.get(j, 0.0) for j in ARM_JOINTS}

    def wait_for_update(self, timeout: float = 2.0) -> bool:
        """Wait for a fresh joint state update. Returns True if received."""
        self._got_first_update.clear()
        return self._got_first_update.wait(timeout=timeout)

    def _print_joint_state(self):
        """Pretty-print current joint state."""
        positions = self.get_joint_positions()
        console.print("\n[bold]Joint State:[/bold]")
        for name in JOINT_NAMES:
            val = positions.get(name, 0.0)
            limits = self.joint_config[name]
            bar_range = limits["max"] - limits["min"]
            if bar_range > 0:
                bar_pos = (val - limits["min"]) / bar_range
                bar_pos = max(0, min(1, bar_pos))
            else:
                bar_pos = 0.5
            bar = "█" * int(bar_pos * 20) + "░" * (20 - int(bar_pos * 20))
            console.print(
                f"  {name:>16s}: {val:7.1f}°  [{bar}]  "
                f"({limits['min']:.0f} → {limits['max']:.0f})"
            )
        console.print()

    # ──────────────────────────────────────────────
    # Motion Control
    # ──────────────────────────────────────────────

    def _sync_positions(self):
        all_joints = self._robot.joints.get_all()
        for name in JOINT_NAMES:
            if name in all_joints:
                self._current_positions[name] = all_joints[name]

    def move_to(
        self,
        target: Dict[str, float],
        speed: float = 0.5,
        wait: bool = True,
    ):
        """
        Move arm joints to target positions with interpolation.

        Args:
            target: Dict of {joint_name: angle_degrees}
            speed: 0.0 (slowest) to 1.0 (fastest)
            wait: If True, block until motion is complete
        """
        if not self._connected:
            raise RuntimeError("Robot not connected. Call connect() first.")

        # Validate and clamp targets
        clamped_target = {}
        for joint, angle in target.items():
            if joint == "gripper":
                continue  # gripper handled separately
            clamped = self._clamp_joint(joint, angle)
            if clamped != angle:
                console.print(
                    f"[yellow]⚠ {joint}: {angle:.1f}° clamped to {clamped:.1f}°[/yellow]"
                )
            clamped_target[joint] = clamped

        # Interpolate
        steps = self._compute_steps(clamped_target, speed)

        for step_positions in steps:
            for joint, angle in step_positions.items():
                self._robot.joints.set(joint, angle, degrees=True)
            self._current_positions.update(step_positions)
            if wait:
                time.sleep(self.motion_config["step_delay"])

        # Settle
        if wait:
            time.sleep(self.motion_config["settle_time"])

    def move_joint(self, joint: str, angle: float, speed: float = 0.5):
        """Move a single joint to the target angle (degrees)."""
        self.move_to({joint: angle}, speed=speed)

    def go_home(self, speed: float = 0.3):
        """Move all joints to home position."""
        console.print("[cyan]Moving to home position...[/cyan]")
        home = {name: self.joint_config[name]["home"] for name in ARM_JOINTS}
        self.move_to(home, speed=speed)
        console.print("[green]✓ At home position[/green]")

    # ──────────────────────────────────────────────
    # Interpolation
    # ──────────────────────────────────────────────

    def _compute_steps(
        self, target: Dict[str, float], speed: float
    ) -> List[Dict[str, float]]:
        """Compute interpolated waypoints with cosine easing."""
        current = self.get_joint_positions()

        max_distance = 0.0
        for joint, angle in target.items():
            max_distance = max(max_distance, abs(angle - current.get(joint, 0.0)))

        if max_distance < 0.5:
            return [target]

        base_steps = self.motion_config["interpolation_steps"]
        speed_factor = max(0.1, min(1.0, speed))
        num_steps = max(3, int(base_steps * (max_distance / 45.0) / speed_factor))

        steps = []
        for i in range(1, num_steps + 1):
            t = i / num_steps
            t_smooth = (1 - np.cos(t * np.pi)) / 2.0

            step = {}
            for joint, angle in target.items():
                cur = current.get(joint, 0.0)
                step[joint] = cur + (angle - cur) * t_smooth
            steps.append(step)

        return steps

    # ──────────────────────────────────────────────
    # Safety
    # ──────────────────────────────────────────────

    def _clamp_joint(self, joint: str, angle: float) -> float:
        """Clamp joint angle to configured limits."""
        if joint not in self.joint_config:
            raise ValueError(f"Unknown joint: {joint}")
        limits = self.joint_config[joint]
        return max(limits["min"], min(limits["max"], angle))

    def emergency_stop(self):
        """Immediately stop all motion by sending current positions."""
        console.print("[bold red]🛑 EMERGENCY STOP[/bold red]")
        if self._connected:
            positions = self.get_joint_positions()
            for joint in ARM_JOINTS:
                sdk_key = NAME_TO_SDK.get(joint)
                if sdk_key:
                    self._robot.joints.set(sdk_key, np.radians(positions.get(joint, 0.0)))

    # ──────────────────────────────────────────────
    # Convenience
    # ──────────────────────────────────────────────

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.disconnect()

    def __repr__(self):
        status = "connected" if self._connected else "disconnected"
        return f"RobotController(status={status}, source={self.read_source})"
