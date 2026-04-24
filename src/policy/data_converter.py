"""
Cyberwave episode → LeRobot dataset converter. (Phase 3)

Converts recorded teleoperation episodes from Cyberwave's format
into the LeRobot/HuggingFace dataset format for ACT training.
"""

from pathlib import Path
from typing import Optional


class CyberwaveToLeRobot:
    """Converts Cyberwave recorded episodes to LeRobot dataset format."""

    def __init__(
        self,
        episodes_dir: str = "data/episodes",
        output_dir: str = "data/processed",
    ):
        self.episodes_dir = Path(episodes_dir)
        self.output_dir = Path(output_dir)

    def convert_all(self):
        """Convert all episodes in the episodes directory."""
        raise NotImplementedError("Phase 3: Export episodes from Cyberwave first")

    def convert_episode(self, episode_path: str):
        """Convert a single episode file."""
        raise NotImplementedError("Phase 3")

    def validate_dataset(self) -> bool:
        """Check the processed dataset is valid for training."""
        raise NotImplementedError("Phase 3")
