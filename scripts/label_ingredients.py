#!/usr/bin/env python3
"""
Collect YOLO Training Images (Phase 2)

Captures frames from the wrist camera for labeling
ingredient detection training data.

Usage:
    python scripts/label_ingredients.py
    python scripts/label_ingredients.py --count 200 --output data/yolo
"""

import sys
import click
from pathlib import Path
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()


@click.command()
@click.option("--count", default=200, help="Number of images to capture")
@click.option("--output", default="data/yolo", help="Output directory")
@click.option("--stream-url", default="http://10.0.0.152:8080", help="Camera stream URL")
def main(count, output, stream_url):
    """Collect images for YOLO training."""
    console.print("[bold magenta]═══ YOLO DATA COLLECTION ═══[/bold magenta]")
    console.print(
        "\n[yellow]Phase 2: Captures frames from the wrist camera.[/yellow]"
    )
    console.print(
        f"\nPlan:\n"
        f"  1. Start the camera stream on the Pi\n"
        f"  2. This script captures {count} frames to {output}/\n"
        f"  3. Label with Roboflow or CVAT\n"
        f"  4. Classes: bread, cheese, lettuce, tomato, assembled\n"
        f"\n  Stream URL: {stream_url}"
    )
    console.print(
        "\n[dim]Requires opencv-python. Install with: "
        "pip install opencv-python[/dim]"
    )


if __name__ == "__main__":
    main()
