#!/usr/bin/env python3
"""
Run Sandwich Assembly

Main entry point for the sandwich-making robot.

Usage:
    python scripts/run_sandwich.py                      # Full assembly
    python scripts/run_sandwich.py --mode test           # Test single pick & place
    python scripts/run_sandwich.py --mode zone-test      # Test all zones
    python scripts/run_sandwich.py --ingredient cheese   # Place one ingredient
    python scripts/run_sandwich.py --speed 0.3           # Slower speed
"""

import sys
import time
import click
from pathlib import Path
from rich.console import Console
from rich.prompt import Confirm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.robot.controller import RobotController
from src.robot.gripper import Gripper
from src.robot.kinematics import WorkspaceManager
from src.tasks.sandwich import SandwichMaker
from src.safety.emergency import EmergencyStop

console = Console()


@click.command()
@click.option(
    "--mode",
    type=click.Choice(["full", "test", "zone-test", "single"]),
    default="full",
    help="Execution mode",
)
@click.option("--ingredient", default=None, help="Single ingredient to place")
@click.option("--speed", default=0.4, type=float, help="Motion speed 0.0–1.0")
@click.option("--config", default="config/robot.yaml", help="Robot config")
@click.option("--workspace", default="config/workspace.yaml", help="Workspace config")
@click.option("--dry-run", is_flag=True, help="Print plan without executing")
def main(mode, ingredient, speed, config, workspace, dry_run):
    """Run the sandwich assembly robot."""

    console.print("\n[bold magenta]🥪 SANDWICH BOT[/bold magenta]")
    console.print(f"Mode: {mode} | Speed: {speed}")

    # Load workspace
    ws = WorkspaceManager(workspace)
    recipe = ws.get_recipe()
    console.print(f"Recipe: {' → '.join(recipe)}")
    console.print(f"Zones: {', '.join(ws.list_zones())}")

    if dry_run:
        console.print("\n[yellow]DRY RUN — no robot actions[/yellow]")
        for i, item in enumerate(recipe):
            zone = ws.get_ingredient_zone(item)
            zone_name = zone.name if zone else "MISSING"
            console.print(f"  {i + 1}. Pick {item} from {zone_name} → assembly")
        return

    # Connect to robot
    robot = RobotController(config)
    if not robot.connect(read_source="edge_follower"):
        console.print("[red]Failed to connect. Exiting.[/red]")
        return

    # Set up components
    gripper = Gripper(robot)
    maker = SandwichMaker(robot, gripper, ws)

    # Register e-stop
    estop = EmergencyStop(robot)
    estop.register()

    try:
        if mode == "full":
            # Full sandwich assembly
            console.print("\n[bold]Starting full sandwich assembly...[/bold]")
            if Confirm.ask("Ready to start?"):
                gripper.open()
                time.sleep(0.5)
                success = maker.make_sandwich(speed=speed)
                if success:
                    console.print("\n[bold green]🎉 Sandwich complete![/bold green]")
                else:
                    console.print("\n[bold yellow]⚠ Sandwich incomplete[/bold yellow]")

        elif mode == "test":
            # Test with a single pick & place
            test_ingredient = ingredient or "cheese"
            console.print(
                f"\n[bold]Test mode: picking {test_ingredient}[/bold]"
            )
            if Confirm.ask("Ready?"):
                gripper.open()
                maker.make_single(test_ingredient, speed=speed)

        elif mode == "zone-test":
            # Visit each zone's above and target positions
            console.print("\n[bold]Zone test: visiting all positions[/bold]")
            for zone_name in ws.list_zones():
                if estop.is_triggered:
                    break
                console.print(f"\n  → Testing {zone_name}")
                maker.test_zone(zone_name, speed=speed * 0.7)
                time.sleep(0.5)

        elif mode == "single":
            if not ingredient:
                console.print("[red]Specify --ingredient for single mode[/red]")
                return
            console.print(f"\n[bold]Placing: {ingredient}[/bold]")
            if Confirm.ask("Ready?"):
                gripper.open()
                maker.make_single(ingredient, speed=speed)

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")
    finally:
        robot.go_home(speed=0.2)
        robot.disconnect()
        console.print("[dim]Done.[/dim]")


if __name__ == "__main__":
    main()
