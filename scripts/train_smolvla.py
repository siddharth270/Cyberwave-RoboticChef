#!/usr/bin/env python3
"""
Train SmolVLA on Sandwich-Making Demonstrations

Fine-tunes the pre-trained SmolVLA model (450M params, trained on
SO100/SO101 community data) on your recorded sandwich demos.

Usage:
    python scripts/train_smolvla.py
    python scripts/train_smolvla.py --steps 30000 --batch-size 16
    python scripts/train_smolvla.py --device cuda --wandb

Prerequisites:
    1. Record demos: python scripts/record_demos.py
    2. Convert to LeRobot: python scripts/convert_dataset.py --upload
    3. pip install lerobot torch
    4. GPU required (CUDA or MPS)
"""

import sys
import os
import subprocess
import click
import yaml
from pathlib import Path
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()


@click.command()
@click.option("--config", default="config/vla.yaml", help="VLA config path")
@click.option("--steps", default=None, type=int, help="Training steps (overrides config)")
@click.option("--batch-size", default=None, type=int, help="Batch size (overrides config)")
@click.option("--device", default=None, help="Device: cuda, mps, cpu (overrides config)")
@click.option("--wandb", is_flag=True, help="Enable Weights & Biases logging")
@click.option("--dataset-repo", default=None, help="HuggingFace dataset repo ID")
@click.option("--output-dir", default="outputs/train/smolvla_sandwich", help="Output directory")
@click.option("--resume", default=None, help="Resume from checkpoint path")
@click.option("--dry-run", is_flag=True, help="Print command without executing")
def main(config, steps, batch_size, device, wandb, dataset_repo, output_dir, resume, dry_run):
    """Fine-tune SmolVLA on your sandwich demonstrations."""

    console.print("[bold magenta]═══ SmolVLA TRAINING ═══[/bold magenta]\n")

    # Load config
    with open(config) as f:
        cfg = yaml.safe_load(f)

    model_base = cfg["model"]["base"]
    model_repo = cfg["model"]["repo_id"]
    ds_repo = dataset_repo or cfg["dataset"]["repo_id"]
    train_cfg = cfg["training"]

    _steps = steps or train_cfg["steps"]
    _batch_size = batch_size or train_cfg["batch_size"]
    _device = device or train_cfg["device"]
    _wandb = wandb or train_cfg.get("wandb_enabled", False)

    console.print(f"  Base model:   {model_base}")
    console.print(f"  Dataset:      {ds_repo}")
    console.print(f"  Output model: {model_repo}")
    console.print(f"  Steps:        {_steps}")
    console.print(f"  Batch size:   {_batch_size}")
    console.print(f"  Device:       {_device}")
    console.print(f"  W&B:          {_wandb}")
    console.print(f"  Output dir:   {output_dir}\n")

    # Build the lerobot-train command
    cmd = [
        "lerobot-train",
        f"--policy.path={model_base}",
        f"--policy.repo_id={model_repo}",
        f"--dataset.repo_id={ds_repo}",
        f"--batch_size={_batch_size}",
        f"--steps={_steps}",
        f"--output_dir={output_dir}",
        f"--job_name=sandwich_bot_smolvla",
        f"--policy.device={_device}",
        f"--save_freq={train_cfg.get('save_freq', 5000)}",
    ]

    if _wandb:
        cmd.append("--wandb.enable=true")
        cmd.append(f"--wandb.project={train_cfg.get('wandb_project', 'sandwich-bot')}")

    if resume:
        cmd.append(f"--resume={resume}")

    console.print("[bold]Command:[/bold]")
    console.print(f"  {' '.join(cmd)}\n")

    if dry_run:
        console.print("[yellow]DRY RUN — not executing[/yellow]")
        return

    # Check prerequisites
    try:
        import lerobot
        console.print(f"[green]✓ lerobot {lerobot.__version__}[/green]")
    except ImportError:
        console.print("[red]✗ lerobot not installed[/red]")
        console.print("Install: pip install lerobot")
        return

    try:
        import torch
        if _device == "cuda" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
            console.print(f"[green]✓ CUDA: {gpu_name} ({gpu_mem:.1f} GB)[/green]")
        elif _device == "mps" and torch.backends.mps.is_available():
            console.print("[green]✓ MPS (Apple Silicon) available[/green]")
        else:
            console.print(f"[yellow]⚠ Using {_device} — may be slow[/yellow]")
    except ImportError:
        console.print("[red]✗ PyTorch not installed[/red]")
        return

    # Run training
    console.print("\n[bold green]Starting training...[/bold green]\n")

    result = subprocess.run(cmd, cwd=str(Path(__file__).parent.parent))

    if result.returncode == 0:
        console.print(f"\n[bold green]═══ TRAINING COMPLETE ═══[/bold green]")
        console.print(f"Model saved to: {output_dir}")
        console.print(f"\nUpload to Hub:")
        console.print(f"  huggingface-cli upload {model_repo} "
                       f"{output_dir}/checkpoints/last/pretrained_model pretrained_model")
        console.print(f"\nNext step: python scripts/run_sandwich_vla.py")
    else:
        console.print(f"\n[red]Training failed (exit code {result.returncode})[/red]")


if __name__ == "__main__":
    main()
