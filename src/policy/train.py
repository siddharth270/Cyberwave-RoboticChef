"""
ACT (Action Chunking with Transformers) policy training. (Phase 3)

Trains an imitation learning policy on recorded demonstrations
for autonomous sandwich assembly.
"""


class ACTTrainer:
    """Trains ACT policy from LeRobot-formatted demonstrations."""

    def __init__(self, config_path: str = "config/training.yaml"):
        self.config_path = config_path

    def train(self):
        """Launch training run."""
        raise NotImplementedError(
            "Phase 3: Requires recorded episodes, GPU, and lerobot installed"
        )

    def evaluate(self, checkpoint_path: str):
        """Evaluate a trained checkpoint."""
        raise NotImplementedError("Phase 3")
