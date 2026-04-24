"""
Pick-and-place primitive for SO-101.

Executes the fundamental pick → transport → place motion sequence
with configurable approach heights and grip presets.
"""

import time
from typing import Dict, Optional
from rich.console import Console

from src.robot.controller import RobotController
from src.robot.gripper import Gripper
from src.robot.kinematics import WorkspaceZone

console = Console()


class PickAndPlace:
    """
    Executes pick-and-place operations between workspace zones.

    Sequence:
    1. Open gripper
    2. Move to source approach (above)
    3. Descend to source grasp position
    4. Close gripper (with ingredient-specific force)
    5. Lift to source approach
    6. Move to target approach (above)
    7. Descend to target place position
    8. Open gripper
    9. Lift to target approach
    """

    def __init__(self, robot: RobotController, gripper: Gripper):
        self.robot = robot
        self.gripper = gripper

    def execute(
        self,
        source: WorkspaceZone,
        target: WorkspaceZone,
        ingredient: str = "default",
        speed: float = 0.4,
    ) -> bool:
        """
        Pick from source zone and place at target zone.

        Args:
            source: Zone to pick from
            target: Zone to place at
            ingredient: Ingredient name for grip force preset
            speed: Motion speed (0.0–1.0)

        Returns:
            True if completed successfully
        """
        console.print(
            f"\n[bold]Pick&Place: {source.name} → {target.name} "
            f"({ingredient})[/bold]"
        )

        try:
            # Step 1: Open gripper
            console.print("  [1/8] Opening gripper")
            self.gripper.open()

            # Step 2: Move above source
            console.print(f"  [2/8] Approaching {source.name}")
            self.robot.move_to(source.above, speed=speed)

            # Step 3: Descend to grasp
            console.print(f"  [3/8] Descending to grasp")
            self.robot.move_to(source.target, speed=speed * 0.6)

            # Step 4: Grip
            console.print(f"  [4/8] Gripping {ingredient}")
            self.gripper.grip_for(ingredient)
            time.sleep(0.3)  # extra settle for grip

            # Step 5: Lift from source
            console.print(f"  [5/8] Lifting from {source.name}")
            self.robot.move_to(source.above, speed=speed * 0.6)

            # Step 6: Move above target
            console.print(f"  [6/8] Moving to {target.name}")
            self.robot.move_to(target.above, speed=speed)

            # Step 7: Descend to place
            console.print(f"  [7/8] Placing at {target.name}")
            self.robot.move_to(target.target, speed=speed * 0.6)

            # Step 8: Release
            console.print(f"  [8/8] Releasing")
            self.gripper.release()

            # Retract to above
            self.robot.move_to(target.above, speed=speed)

            console.print(
                f"[green]  ✓ {ingredient} placed at {target.name}[/green]"
            )
            return True

        except Exception as e:
            console.print(f"[red]  ✗ Pick&place failed: {e}[/red]")
            self.gripper.open()  # safety: release on failure
            return False

    def pick_only(
        self,
        source: WorkspaceZone,
        ingredient: str = "default",
        speed: float = 0.4,
    ) -> bool:
        """Pick an item from a zone without placing it."""
        console.print(f"\n[bold]Pick: {source.name} ({ingredient})[/bold]")
        try:
            self.gripper.open()
            self.robot.move_to(source.above, speed=speed)
            self.robot.move_to(source.target, speed=speed * 0.6)
            self.gripper.grip_for(ingredient)
            time.sleep(0.3)
            self.robot.move_to(source.above, speed=speed * 0.6)
            console.print(f"[green]  ✓ Picked {ingredient}[/green]")
            return True
        except Exception as e:
            console.print(f"[red]  ✗ Pick failed: {e}[/red]")
            self.gripper.open()
            return False

    def place_only(
        self,
        target: WorkspaceZone,
        speed: float = 0.4,
    ) -> bool:
        """Place currently held item at a zone."""
        console.print(f"\n[bold]Place: {target.name}[/bold]")
        try:
            self.robot.move_to(target.above, speed=speed)
            self.robot.move_to(target.target, speed=speed * 0.6)
            self.gripper.release()
            self.robot.move_to(target.above, speed=speed)
            console.print(f"[green]  ✓ Placed at {target.name}[/green]")
            return True
        except Exception as e:
            console.print(f"[red]  ✗ Place failed: {e}[/red]")
            self.gripper.open()
            return False
