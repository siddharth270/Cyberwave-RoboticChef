"""
Gripper control for SO-101.

Provides open/close/soft-grip actions with configurable
force levels for different ingredients.
"""

import time
import numpy as np
from rich.console import Console

from src.robot.controller import NAME_TO_SDK

console = Console()

GRIP_PRESETS = {
    "bread": {"angle": 5.0, "label": "soft grip (bread)"},
    "lettuce": {"angle": 8.0, "label": "soft grip (lettuce)"},
    "cheese": {"angle": 2.0, "label": "gentle grip (cheese)"},
    "tomato": {"angle": 0.0, "label": "firm grip (tomato)"},
    "default": {"angle": 3.0, "label": "default grip"},
}


class Gripper:
    """Controls the SO-101 gripper (motor ID 6, SDK key '_6')."""

    def __init__(self, robot_controller):
        self.robot = robot_controller
        self.config = robot_controller.config.get("gripper", {})

        self.open_angle = self.config.get("open_angle", 50.0)
        self.closed_angle = self.config.get("closed_angle", -10.0)
        self.settle_time = self.config.get("grip_settle_time", 0.5)

        self._is_gripping = False

    def open(self, wait: bool = True):
        console.print("[cyan]  Gripper → open[/cyan]")
        self._set_gripper(self.open_angle)
        self._is_gripping = False
        if wait:
            time.sleep(self.settle_time)

    def close(self, wait: bool = True):
        console.print("[cyan]  Gripper → closed[/cyan]")
        self._set_gripper(self.closed_angle)
        self._is_gripping = True
        if wait:
            time.sleep(self.settle_time)

    def grip_for(self, ingredient: str, wait: bool = True):
        clean_name = ingredient.replace("_bottom", "").replace("_top", "")
        preset = GRIP_PRESETS.get(clean_name, GRIP_PRESETS["default"])
        console.print(f"[cyan]  Gripper → {preset['label']}[/cyan]")
        self._set_gripper(preset["angle"])
        self._is_gripping = True
        if wait:
            time.sleep(self.settle_time)

    def release(self, wait: bool = True):
        self.open(wait=wait)

    def _set_gripper(self, angle_degrees):
        clamped = max(self.closed_angle, min(self.open_angle, angle_degrees))
        self.robot._robot.joints.set("gripper", clamped, degrees=True)
        # sdk_key = NAME_TO_SDK["gripper"]  # "_6"
        # self.robot._robot.joints.set(sdk_key, np.radians(clamped))
        # self.robot._current_positions["gripper"] = clamped

    @property
    def is_gripping(self) -> bool:
        return self._is_gripping
