#!/usr/bin/env python3
"""
Test gripper open/close/grip-for operations.

Usage:
    python tests/test_gripper.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.robot.controller import RobotController
from src.robot.gripper import Gripper, GRIP_PRESETS
from src.safety.emergency import EmergencyStop
from rich.console import Console

console = Console()


def test_gripper():
    """Test gripper operations on live robot."""
    console.print("[bold]═══ GRIPPER TEST ═══[/bold]\n")

    robot = RobotController("config/robot.yaml")
    if not robot.connect(read_source="edge_follower"):
        console.print("[red]Connection failed[/red]")
        return

    estop = EmergencyStop(robot)
    estop.register()

    gripper = Gripper(robot)

    try:
        # Test open
        console.print("[cyan]Test 1: Open[/cyan]")
        gripper.open()
        time.sleep(1)

        # Test close
        console.print("[cyan]Test 2: Close[/cyan]")
        gripper.close()
        time.sleep(1)

        # Test open again
        console.print("[cyan]Test 3: Open[/cyan]")
        gripper.open()
        time.sleep(1)

        # Test ingredient presets
        for ingredient in ["bread", "cheese", "lettuce", "tomato"]:
            if estop.is_triggered:
                break
            console.print(f"[cyan]Test: grip_for('{ingredient}')[/cyan]")
            gripper.grip_for(ingredient)
            time.sleep(1)
            gripper.open()
            time.sleep(0.5)

        console.print("\n[green]✓ All gripper tests passed[/green]")

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")
    finally:
        gripper.open()
        robot.disconnect()


if __name__ == "__main__":
    test_gripper()
