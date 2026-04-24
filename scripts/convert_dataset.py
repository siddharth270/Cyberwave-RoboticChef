#!/usr/bin/env python3
"""
Convert Recorded Episodes → LeRobot Dataset Format

Takes raw episodes from data/episodes/ (recorded via record_demos.py)
and creates a LeRobot-compatible dataset that can be uploaded to
HuggingFace Hub for SmolVLA fine-tuning.

Usage:
    python scripts/convert_dataset.py
    python scripts/convert_dataset.py --episodes-dir data/episodes --repo-id siddharthmehta927/sandwich-bot-demos
    python scripts/convert_dataset.py --upload  # Upload to HuggingFace Hub

Output format (LeRobot v2):
    data/processed/
    ├── data/
    │   └── chunk-000/
    │       └── episode_000000.parquet  (state, action per frame)
    ├── videos/
    │   └── chunk-000/
    │       └── observation.images.image/
    │           └── episode_000000.mp4
    └── meta/
        ├── info.json
        ├── stats.json
        ├── episodes.jsonl
        └── tasks.jsonl
"""

import sys
import json
import shutil
import click
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]


def frames_to_video(frames_dir: Path, output_path: Path, fps: int = 30):
    """Convert a directory of JPEG frames to MP4 video."""
    import subprocess

    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame_pattern = str(frames_dir / "frame_%06d.jpg")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", frame_pattern,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "23",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        console.print(f"[yellow]⚠ ffmpeg warning: {result.stderr[:200]}[/yellow]")
    return output_path.exists()


def process_episode(episode_dir: Path, episode_idx: int, output_dir: Path, fps: int = 30):
    """
    Process a single raw episode into LeRobot format.

    Returns:
        dict with episode metadata, or None on failure
    """
    meta_path = episode_dir / "episode.json"
    states_path = episode_dir / "states.npy"
    actions_path = episode_dir / "actions.npy"
    timestamps_path = episode_dir / "timestamps.npy"
    frames_dir = episode_dir / "frames"

    if not states_path.exists():
        console.print(f"  [red]✗ Missing states.npy in {episode_dir}[/red]")
        return None

    # Load data
    with open(meta_path) as f:
        meta = json.load(f)

    states = np.load(states_path)   # (T, 6)
    actions = np.load(actions_path)  # (T, 6)
    timestamps = np.load(timestamps_path)  # (T,)

    num_frames = len(states)
    task = meta.get("task", "make a sandwich")
    has_video = frames_dir.exists() and any(frames_dir.glob("*.jpg"))

    console.print(f"  Episode {episode_idx}: {num_frames} frames, task='{task[:50]}', video={has_video}")

    # Build parquet data
    rows = []
    for t in range(num_frames):
        row = {
            "timestamp": float(timestamps[t]),
            "frame_index": t,
            "episode_index": episode_idx,
            "index": t,  # global index, will be adjusted later
            "task_index": 0,
        }
        # State: joint positions as a flat list
        for i, name in enumerate(JOINT_NAMES):
            row[f"observation.state.{i}"] = float(states[t, i])

        # Action: joint targets
        for i, name in enumerate(JOINT_NAMES):
            row[f"action.{i}"] = float(actions[t, i])

        rows.append(row)

    df = pd.DataFrame(rows)

    # Save parquet
    parquet_dir = output_dir / "data" / "chunk-000"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = parquet_dir / f"episode_{episode_idx:06d}.parquet"
    df.to_parquet(parquet_path, index=False)

    # Convert frames to video
    video_path = None
    if has_video:
        video_dir = output_dir / "videos" / "chunk-000" / "observation.images.image"
        video_path = video_dir / f"episode_{episode_idx:06d}.mp4"
        success = frames_to_video(frames_dir, video_path, fps)
        if not success:
            console.print(f"  [yellow]⚠ Video conversion failed[/yellow]")
            video_path = None

    return {
        "episode_index": episode_idx,
        "num_frames": num_frames,
        "task": task,
        "has_video": video_path is not None,
        "duration_s": float(timestamps[-1]) if len(timestamps) > 0 else 0,
    }


def build_metadata(episodes_meta: list, output_dir: Path, repo_id: str, fps: int = 30):
    """Build LeRobot metadata files."""
    meta_dir = output_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Collect all states and actions for stats
    all_states = []
    all_actions = []
    for ep in episodes_meta:
        idx = ep["episode_index"]
        parquet_path = output_dir / "data" / "chunk-000" / f"episode_{idx:06d}.parquet"
        df = pd.read_parquet(parquet_path)
        state_cols = [c for c in df.columns if c.startswith("observation.state.")]
        action_cols = [c for c in df.columns if c.startswith("action.")]
        all_states.append(df[state_cols].values)
        all_actions.append(df[action_cols].values)

    all_states = np.concatenate(all_states, axis=0)
    all_actions = np.concatenate(all_actions, axis=0)

    # tasks.jsonl
    unique_tasks = list(set(ep["task"] for ep in episodes_meta))
    with open(meta_dir / "tasks.jsonl", "w") as f:
        for i, task in enumerate(unique_tasks):
            f.write(json.dumps({"task_index": i, "task": task}) + "\n")

    # episodes.jsonl
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for ep in episodes_meta:
            task_idx = unique_tasks.index(ep["task"])
            f.write(json.dumps({
                "episode_index": ep["episode_index"],
                "tasks": [{"task_index": task_idx, "task": ep["task"]}],
                "length": ep["num_frames"],
            }) + "\n")

    # stats.json
    stats = {
        "observation.state": {
            "mean": all_states.mean(axis=0).tolist(),
            "std": all_states.std(axis=0).tolist(),
            "min": all_states.min(axis=0).tolist(),
            "max": all_states.max(axis=0).tolist(),
        },
        "action": {
            "mean": all_actions.mean(axis=0).tolist(),
            "std": all_actions.std(axis=0).tolist(),
            "min": all_actions.min(axis=0).tolist(),
            "max": all_actions.max(axis=0).tolist(),
        },
    }
    with open(meta_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # info.json
    total_frames = sum(ep["num_frames"] for ep in episodes_meta)
    has_video = any(ep["has_video"] for ep in episodes_meta)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "so101_follower",
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "fps": fps,
        "features": {
            "observation.state": {
                "dtype": "float32",
                "shape": [6],
                "names": JOINT_NAMES,
            },
            "action": {
                "dtype": "float32",
                "shape": [6],
                "names": JOINT_NAMES,
            },
        },
        "splits": {"train": f"0:{len(episodes_meta)}"},
        "data_path": "data/chunk-{chunk:03d}/episode_{episode_index:06d}.parquet",
        "repo_id": repo_id,
    }

    if has_video:
        info["features"]["observation.images.image"] = {
            "dtype": "video",
            "shape": [480, 640, 3],
            "video_info": {"video.fps": fps, "video.codec": "av1",
                           "video.pix_fmt": "yuv420p",
                           "video.is_depth_map": False,
                           "has_audio": False},
        }
        info["video_path"] = "videos/chunk-{chunk:03d}/observation.images.image/episode_{episode_index:06d}.mp4"

    with open(meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    console.print(f"[green]✓ Metadata saved to {meta_dir}[/green]")


@click.command()
@click.option("--episodes-dir", default="data/episodes", help="Raw episodes directory")
@click.option("--output-dir", default="data/processed", help="Output LeRobot dataset directory")
@click.option("--repo-id", default="siddharthmehta927/sandwich-bot-demos", help="HuggingFace repo ID")
@click.option("--fps", default=30, help="Frames per second")
@click.option("--upload", is_flag=True, help="Upload to HuggingFace Hub after conversion")
@click.option("--vla-config", default="config/vla.yaml", help="VLA config")
def main(episodes_dir, output_dir, repo_id, fps, upload, vla_config):
    """Convert raw episodes to LeRobot dataset format."""

    console.print("[bold magenta]═══ DATASET CONVERTER ═══[/bold magenta]")

    episodes_path = Path(episodes_dir)
    output_path = Path(output_dir)

    # Find all episode directories
    episode_dirs = sorted([
        d for d in episodes_path.iterdir()
        if d.is_dir() and d.name.startswith("episode_")
    ])

    if not episode_dirs:
        console.print(f"[red]No episodes found in {episodes_dir}[/red]")
        console.print("Run: python scripts/record_demos.py first")
        return

    console.print(f"Found {len(episode_dirs)} episodes in {episodes_dir}")

    # Clean output
    if output_path.exists():
        console.print(f"[yellow]Cleaning {output_dir}...[/yellow]")
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True)

    # Process each episode
    episodes_meta = []
    for idx, ep_dir in enumerate(episode_dirs):
        meta = process_episode(ep_dir, idx, output_path, fps)
        if meta:
            episodes_meta.append(meta)

    if not episodes_meta:
        console.print("[red]No episodes processed successfully[/red]")
        return

    # Build metadata
    build_metadata(episodes_meta, output_path, repo_id, fps)

    total_frames = sum(ep["num_frames"] for ep in episodes_meta)
    console.print(f"\n[bold green]═══ CONVERSION COMPLETE ═══[/bold green]")
    console.print(f"Episodes: {len(episodes_meta)}")
    console.print(f"Total frames: {total_frames}")
    console.print(f"Output: {output_dir}")

    # Upload to Hub
    if upload:
        console.print(f"\n[cyan]Uploading to {repo_id}...[/cyan]")
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
            api.upload_folder(
                folder_path=str(output_path),
                repo_id=repo_id,
                repo_type="dataset",
            )
            console.print(f"[green]✓ Uploaded to https://huggingface.co/datasets/{repo_id}[/green]")
        except Exception as e:
            console.print(f"[red]Upload failed: {e}[/red]")
            console.print("Upload manually: huggingface-cli upload --repo-type dataset "
                          f"{repo_id} {output_dir}")
    else:
        console.print(f"\nTo upload: python scripts/convert_dataset.py --upload")
        console.print(f"Or manually: huggingface-cli upload --repo-type dataset {repo_id} {output_dir}")

    console.print(f"\nNext step: python scripts/train_smolvla.py")


if __name__ == "__main__":
    main()
