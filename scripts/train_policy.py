#!/usr/bin/env python3
"""
Train ACT Policy (Phase 3)

Launches ACT training on recorded demonstrations.

Usage:
    python scripts/train_policy.py
    python scripts/train_policy.py --epochs 500 --batch-size 8
"""

import sys
import click
from pathlib import Path
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()


@click.command()
@click.option("--epochs", default=500, help="Training epochs")
@click.option("--batch-size", default=8, help="Batch size")
@click.option("--config", default="config/training.yaml", help="Training config")
def main(epochs, batch_size, config):
    """Train imitation learning policy."""
    console.print("[bold magenta]═══ ACT POLICY TRAINING ═══[/bold magenta]")
    console.print(
        "\n[yellow]Phase 3: Requires recorded episodes in data/processed/[/yellow]"
    )
    console.print(
        "\nPre-requisites:\n"
        "  1. Record 50–100 episodes via Cyberwave dashboard\n"
        "  2. Run: python -m src.policy.data_converter\n"
        "  3. Install: pip install lerobot torch\n"
        "  4. GPU recommended (use Colab or Lambda if needed)\n"
    )


if __name__ == "__main__":
    main()
