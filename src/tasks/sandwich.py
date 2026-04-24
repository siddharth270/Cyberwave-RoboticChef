"""
Sandwich assembly orchestrator.

Coordinates pick-and-place operations to assemble a sandwich
following the configured recipe.
"""

import time
from typing import List, Optional
from rich.console import Console
from rich.table import Table

from src.robot.controller import RobotController
from src.robot.gripper import Gripper
from src.robot.kinematics import WorkspaceManager
from src.tasks.pick_and_place import PickAndPlace

console = Console()


class SandwichMaker:
    """
    Orchestrates the full sandwich assembly pipeline.

    Phase 1: Hardcoded pick-and-place using workspace zones
    Phase 2: + YOLO verification after each placement
    Phase 3: + Learned policies for complex motions
    """

    def __init__(
        self,
        robot: RobotController,
        gripper: Gripper,
        workspace: WorkspaceManager,
    ):
        self.robot = robot
        self.gripper = gripper
        self.workspace = workspace
        self.pick_and_place = PickAndPlace(robot, gripper)

        self._completed_steps: List[str] = []
        self._failed_steps: List[str] = []

    def make_sandwich(self, speed: float = 0.4) -> bool:
        """
        Execute the full sandwich assembly.

        Follows the recipe from workspace config, picking each
        ingredient and placing it at the assembly zone.

        Args:
            speed: Motion speed (0.0–1.0)

        Returns:
            True if sandwich completed successfully
        """
        recipe = self.workspace.get_recipe()
        assembly = self.workspace.get_zone("assembly")

        if not assembly:
            console.print("[red]✗ Assembly zone not configured![/red]")
            return False

        console.print("\n[bold magenta]═══ SANDWICH ASSEMBLY ═══[/bold magenta]")
        console.print(f"Recipe: {' → '.join(recipe)}")
        console.print(f"Steps: {len(recipe)}")
        console.print()

        self._completed_steps = []
        self._failed_steps = []

        for i, ingredient in enumerate(recipe):
            step_num = i + 1
            console.print(
                f"\n[bold cyan]── Step {step_num}/{len(recipe)}: "
                f"{ingredient} ──[/bold cyan]"
            )

            # Get the source zone for this ingredient
            source = self.workspace.get_ingredient_zone(ingredient)
            if not source:
                console.print(
                    f"[red]  ✗ No zone configured for '{ingredient}'[/red]"
                )
                self._failed_steps.append(ingredient)
                continue

            # Execute pick and place
            success = self.pick_and_place.execute(
                source=source,
                target=assembly,
                ingredient=ingredient,
                speed=speed,
            )

            if success:
                self._completed_steps.append(ingredient)
            else:
                self._failed_steps.append(ingredient)
                console.print(
                    f"[yellow]  ⚠ Continuing despite failure on {ingredient}[/yellow]"
                )

            # Brief pause between ingredients
            time.sleep(0.5)

        # Return home
        console.print("\n[cyan]Returning to home position...[/cyan]")
        self.robot.go_home(speed=0.3)

        # Print summary
        self._print_summary(recipe)

        return len(self._failed_steps) == 0

    def make_single(self, ingredient: str, speed: float = 0.4) -> bool:
        """Pick and place a single ingredient (for testing)."""
        source = self.workspace.get_ingredient_zone(ingredient)
        assembly = self.workspace.get_zone("assembly")

        if not source or not assembly:
            console.print(f"[red]✗ Zone not found for '{ingredient}'[/red]")
            return False

        return self.pick_and_place.execute(
            source=source,
            target=assembly,
            ingredient=ingredient,
            speed=speed,
        )

    def test_zone(self, zone_name: str, speed: float = 0.3):
        """Move to a zone's above and target positions (for calibration testing)."""
        zone = self.workspace.get_zone(zone_name)
        if not zone:
            console.print(f"[red]✗ Zone '{zone_name}' not found[/red]")
            return

        console.print(f"\n[bold]Testing zone: {zone_name}[/bold]")

        console.print(f"  Moving to {zone_name} → above")
        self.robot.move_to(zone.above, speed=speed)
        time.sleep(1)

        console.print(f"  Moving to {zone_name} → target")
        self.robot.move_to(zone.target, speed=speed)
        time.sleep(1)

        console.print(f"  Returning to {zone_name} → above")
        self.robot.move_to(zone.above, speed=speed)

        console.print(f"[green]  ✓ Zone test complete[/green]")

    def _print_summary(self, recipe: List[str]):
        """Print assembly summary table."""
        console.print("\n[bold magenta]═══ ASSEMBLY SUMMARY ═══[/bold magenta]")

        table = Table(show_header=True)
        table.add_column("Step", style="cyan")
        table.add_column("Ingredient")
        table.add_column("Status")

        for i, ingredient in enumerate(recipe):
            status = (
                "[green]✓ Done[/green]"
                if ingredient in self._completed_steps
                else "[red]✗ Failed[/red]"
            )
            table.add_row(str(i + 1), ingredient, status)

        console.print(table)

        total = len(recipe)
        done = len(self._completed_steps)
        console.print(f"\nResult: {done}/{total} steps completed")

        if done == total:
            console.print("[bold green]🥪 Sandwich complete![/bold green]")
        else:
            console.print("[bold yellow]⚠ Sandwich incomplete[/bold yellow]")
