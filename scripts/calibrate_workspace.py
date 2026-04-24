#!/usr/bin/env python3
"""
Workspace Calibration Script

Guides you through positioning the leader arm at each workspace zone
and records the joint angles to config/workspace.yaml.

The script reads from the LEADER arm via subscribe_joints,
so you physically move the leader and the positions are captured in real-time.

Usage:
    python scripts/calibrate_workspace.py
    python scripts/calibrate_workspace.py --zone bread
    python scripts/calibrate_workspace.py --list
"""

import sys
import time
import yaml
import click
import numpy as np
from pathlib import Path
from rich.console import Console
from rich.prompt import Confirm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.robot.controller import RobotController, ARM_JOINTS
from src.robot.kinematics import WorkspaceManager

console = Console()

ZONES_TO_CALIBRATE = [
    ("bread", "Bread zone (left) — where bread slices are"),
    ("assembly", "Assembly zone (center) — where sandwich is built"),
    ("cheese", "Cheese zone (right) — where cheese is"),
    ("lettuce", "Lettuce zone (right) — where lettuce is"),
    ("tomato", "Tomato zone (far right) — where tomato is"),
]


def read_leader_positions(robot: RobotController) -> dict:
    """
    Read current leader arm joint positions.

    The controller is subscribed to edge_leader updates via MQTT,
    so positions update in real-time as you move the leader arm.
    """
    # Wait briefly for a fresh update
    robot.wait_for_update(timeout=1.0)
    positions = robot.get_arm_positions()

    console.print("\n  Current leader arm positions:")
    for joint in ARM_JOINTS:
        val = positions.get(joint, 0.0)
        console.print(f"    {joint:>16s}: {val:7.1f}°")
    return positions


def calibrate_zone(
    robot: RobotController,
    zone_name: str,
    description: str,
) -> tuple:
    """Calibrate a single zone by recording above and target positions."""
    console.print(f"\n[bold cyan]── Calibrating: {zone_name} ──[/bold cyan]")
    console.print(f"  {description}")

    # Record ABOVE position
    console.print(
        f"\n  [yellow]Move the LEADER arm to the APPROACH position "
        f"(above {zone_name}).[/yellow]"
    )
    input("  Press ENTER when ready...")
    above = read_leader_positions(robot)

    if not Confirm.ask(f"  Save as '{zone_name}' approach position?"):
        console.print("  Skipped.")
        return None, None

    # Record TARGET position (grasp/place)
    target_label = "PLACE" if zone_name == "assembly" else "GRASP"
    console.print(
        f"\n  [yellow]Now lower the arm to the {target_label} position "
        f"(touching {zone_name}).[/yellow]"
    )
    input("  Press ENTER when ready...")
    target = read_leader_positions(robot)

    if not Confirm.ask(f"  Save as '{zone_name}' target position?"):
        console.print("  Skipped.")
        return None, None

    return above, target


@click.command()
@click.option("--zone", default=None, help="Calibrate a specific zone only")
@click.option("--list", "list_zones", is_flag=True, help="List current zones")
@click.option("--config", default="config/robot.yaml", help="Robot config path")
@click.option("--workspace", default="config/workspace.yaml", help="Workspace config path")
@click.option("--live", is_flag=True, help="Continuously print arm positions (for testing)")
def main(zone, list_zones, config, workspace, live):
    """Calibrate workspace zones by recording leader arm positions."""

    ws = WorkspaceManager(workspace)

    if list_zones:
        console.print("\n[bold]Configured zones:[/bold]")
        for name in ws.list_zones():
            z = ws.get_zone(name)
            console.print(f"  {name:>12s}:")
            console.print(f"    above  = {z.above}")
            console.print(f"    target = {z.target}")
        return

    console.print("[bold magenta]═══ WORKSPACE CALIBRATION ═══[/bold magenta]")
    console.print(
        "\nThis script reads the LEADER arm positions via Cyberwave SDK."
    )
    console.print(
        "Move the leader arm to each position, then press ENTER to record.\n"
    )

    # Connect — read from leader arm
    robot = RobotController(config)
    if not robot.connect(read_source="edge_leader"):
        console.print("[red]Failed to connect. Exiting.[/red]")
        return

    # Live mode: just print positions continuously
    if live:
        console.print("[cyan]Live mode — move the leader arm. Ctrl+C to stop.[/cyan]")
        try:
            while True:
                robot._print_joint_state()
                time.sleep(0.5)
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopped[/yellow]")
        return

    zones = ZONES_TO_CALIBRATE
    if zone:
        zones = [(z, d) for z, d in zones if z == zone]
        if not zones:
            console.print(f"[red]Unknown zone: {zone}[/red]")
            return

    calibrated = {}
    for zone_name, description in zones:
        above, target = calibrate_zone(robot, zone_name, description)
        if above is not None and target is not None:
            ws.update_zone(zone_name, above, target)
            calibrated[zone_name] = True
            console.print(f"[green]  ✓ {zone_name} calibrated[/green]")

    # Save
    if calibrated:
        ws.save(workspace)
        console.print(
            f"\n[bold green]Saved {len(calibrated)} zone(s) to {workspace}[/bold green]"
        )
    else:
        console.print("\n[yellow]No zones calibrated.[/yellow]")

    console.print("\n[bold green]Calibration complete![/bold green]")


if __name__ == "__main__":
    main()
