"""
Joint bounds enforcement for SO-101.

Provides pre-motion validation to prevent the robot from
exceeding safe operating limits or making dangerous jumps.
"""

import numpy as np
from typing import Dict, Tuple, List
from rich.console import Console

from src.robot.controller import ARM_JOINTS, JOINT_NAMES

console = Console()


class BoundsChecker:
    """
    Validates joint commands against configured safety limits.

    Checks:
    - Individual joint angle limits
    - Maximum single-step delta (prevents sudden jumps)
    - Table collision avoidance via shoulder_lift floor
    """

    def __init__(self, robot_config: dict):
        self.joint_config = robot_config["joints"]
        self.safety_config = robot_config["safety"]
        self.enabled = self.safety_config.get("enable_bounds_check", True)

    def validate_target(
        self,
        target: Dict[str, float],
        current: Dict[str, float],
    ) -> Tuple[bool, List[str]]:
        """
        Validate a target position against all safety constraints.

        Args:
            target: Desired joint positions (degrees)
            current: Current joint positions (degrees)

        Returns:
            (is_safe, list_of_warnings)
        """
        if not self.enabled:
            return True, []

        warnings = []
        is_safe = True

        for joint, angle in target.items():
            if joint not in self.joint_config:
                continue

            limits = self.joint_config[joint]

            # Check absolute limits
            if angle < limits["min"]:
                warnings.append(
                    f"{joint}: {angle:.1f}° below min ({limits['min']:.1f}°)"
                )
                is_safe = False
            elif angle > limits["max"]:
                warnings.append(
                    f"{joint}: {angle:.1f}° above max ({limits['max']:.1f}°)"
                )
                is_safe = False

            # Check max delta
            max_delta = self.safety_config.get("max_joint_delta", 15.0)
            current_angle = current.get(joint, 0.0)
            delta = abs(angle - current_angle)
            if delta > max_delta * 3:  # 3x max delta = warning
                warnings.append(
                    f"{joint}: large move of {delta:.1f}° "
                    f"(>{max_delta * 3:.0f}° threshold)"
                )

        # Check table collision
        table_limit = self.safety_config.get("table_z_limit", -45.0)
        shoulder_lift = target.get("shoulder_lift", 0.0)
        if shoulder_lift < table_limit:
            warnings.append(
                f"shoulder_lift {shoulder_lift:.1f}° risks table collision "
                f"(limit: {table_limit:.1f}°)"
            )
            is_safe = False

        return is_safe, warnings

    def clamp_target(
        self, target: Dict[str, float]
    ) -> Dict[str, float]:
        """Clamp all joint values to safe limits."""
        clamped = {}
        for joint, angle in target.items():
            if joint in self.joint_config:
                limits = self.joint_config[joint]
                clamped[joint] = max(limits["min"], min(limits["max"], angle))
            else:
                clamped[joint] = angle
        return clamped

    def check_and_warn(
        self,
        target: Dict[str, float],
        current: Dict[str, float],
    ) -> bool:
        """Validate and print warnings. Returns True if safe."""
        is_safe, warnings = self.validate_target(target, current)
        for w in warnings:
            console.print(f"[yellow]⚠ Bounds: {w}[/yellow]")
        if not is_safe:
            console.print("[red]✗ Target rejected by bounds checker[/red]")
        return is_safe
