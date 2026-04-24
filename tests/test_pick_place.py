#!/usr/bin/env python3
"""
Test pick-and-place with live robot.

Runs a single pick-and-place cycle between two zones
to validate the full motion chain.

Usage:
    python tests/test_pick_place.py
    python tests/test_pick_place.py --source bread --target assembly
    python tests/test_pick_place.py --speed 0.2
"""

import sys
import time
import click
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.robot.controller import RobotController
from src.robot.gripper import Gripper
from src.robot.kinematics import WorkspaceManager
from src.tasks.pick_and_place import PickAndPlace
from src.safety.emergency import EmergencyStop
from rich.console import Console

console = Console()


@click.command()
@click.option("--source", default="cheese", help="Source zone name")
@click.option("--target", default="assembly", help="Target zone name")
@click.option("--speed", default=0.3, type=float, help="Motion speed")
@click.option("--config", default="config/robot.yaml")
@click.option("--workspace", default="config/workspace.yaml")
def test_pick_place(source, target, speed, config, workspace):
    """Test a single pick-and-place operation."""
    console.print("[bold]═══ PICK & PLACE TEST ═══[/bold]\n")

    ws = WorkspaceManager(workspace)
    source_zone = ws.get_zone(source)
    target_zone = ws.get_zone(target)

    if not source_zone:
        console.print(f"[red]Source zone '{source}' not found. "
                       f"Available: {ws.list_zones()}[/red]")
        return
    if not target_zone:
        console.print(f"[red]Target zone '{target}' not found.[/red]")
        return

    console.print(f"Source: {source}")
    console.print(f"Target: {target}")
    console.print(f"Speed:  {speed}")

    robot = RobotController(config)
    if not robot.connect(read_source="edge_follower"):
        console.print("[red]Connection failed[/red]")
        return

    gripper = Gripper(robot)
    pnp = PickAndPlace(robot, gripper)

    estop = EmergencyStop(robot)
    estop.register()

    try:
        input("\nPress ENTER to start pick & place...")

        success = pnp.execute(
            source=source_zone,
            target=target_zone,
            ingredient=source,
            speed=speed,
        )

        if success:
            console.print("\n[green]✓ Pick & place test passed[/green]")
        else:
            console.print("\n[red]✗ Pick & place test failed[/red]")

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")
    finally:
        robot.go_home(speed=0.2)
        robot.disconnect()


if __name__ == "__main__":
    test_pick_place()
