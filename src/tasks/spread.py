"""
Spreading motion primitive for SO-101.

Placeholder for Phase 3 — will be trained via imitation learning.
For now, provides a simple back-and-forth motion pattern.
"""

from typing import Dict
from rich.console import Console

from src.robot.controller import RobotController

console = Console()


class SpreadMotion:
    """
    Executes a spreading motion (e.g., spreading butter or mayo).

    Phase 1: Simple oscillation pattern
    Phase 3: Replaced by learned policy from demonstrations
    """

    def __init__(self, robot: RobotController):
        self.robot = robot

    def execute(
        self,
        center: Dict[str, float],
        amplitude: float = 10.0,
        cycles: int = 3,
        speed: float = 0.5,
    ) -> bool:
        """
        Perform spreading motion at a given position.

        Args:
            center: Joint positions for center of spread
            amplitude: Degrees of wrist_roll oscillation
            cycles: Number of back-and-forth passes
            speed: Motion speed

        Returns:
            True if completed
        """
        console.print("[bold]Spreading motion[/bold]")

        try:
            self.robot.move_to(center, speed=speed)

            base_roll = center.get("wrist_roll", 0.0)
            for i in range(cycles):
                # Sweep right
                spread_right = dict(center)
                spread_right["wrist_roll"] = base_roll + amplitude
                self.robot.move_to(spread_right, speed=speed * 1.5)

                # Sweep left
                spread_left = dict(center)
                spread_left["wrist_roll"] = base_roll - amplitude
                self.robot.move_to(spread_left, speed=speed * 1.5)

            # Return to center
            self.robot.move_to(center, speed=speed)
            console.print("[green]  ✓ Spreading complete[/green]")
            return True

        except Exception as e:
            console.print(f"[red]  ✗ Spreading failed: {e}[/red]")
            return False
