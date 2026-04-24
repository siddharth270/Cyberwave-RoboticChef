"""
Emergency stop and safety monitoring for SO-101.

Provides keyboard-based e-stop and motor temperature monitoring.
"""

import signal
import sys
from typing import Optional, Callable
from rich.console import Console

console = Console()


class EmergencyStop:
    """
    Emergency stop handler.

    Registers signal handlers for graceful shutdown and provides
    a manual e-stop mechanism via keyboard interrupt.
    """

    def __init__(self, robot_controller=None):
        self._robot = robot_controller
        self._triggered = False
        self._callbacks: list[Callable] = []

    def register(self):
        """Register signal handlers for Ctrl+C e-stop."""
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)
        console.print("[dim]E-stop registered (Ctrl+C to trigger)[/dim]")

    def add_callback(self, callback: Callable):
        """Add a function to call on e-stop."""
        self._callbacks.append(callback)

    def _handle_signal(self, signum, frame):
        """Handle interrupt signal."""
        if self._triggered:
            # Second Ctrl+C = force quit
            console.print("[bold red]Force quitting...[/bold red]")
            sys.exit(1)

        self._triggered = True
        console.print("\n[bold red]🛑 EMERGENCY STOP TRIGGERED[/bold red]")

        # Stop the robot
        if self._robot is not None:
            try:
                self._robot.emergency_stop()
            except Exception as e:
                console.print(f"[red]E-stop error: {e}[/red]")

        # Run callbacks
        for cb in self._callbacks:
            try:
                cb()
            except Exception as e:
                console.print(f"[red]Callback error: {e}[/red]")

        console.print("[yellow]Press Ctrl+C again to force quit[/yellow]")

    @property
    def is_triggered(self) -> bool:
        return self._triggered

    def reset(self):
        """Reset e-stop state."""
        self._triggered = False
        console.print("[green]E-stop reset[/green]")

    def check(self) -> bool:
        """Check if e-stop has been triggered. Use in control loops."""
        return not self._triggered
