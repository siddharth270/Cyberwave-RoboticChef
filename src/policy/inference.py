"""
ACT policy real-time inference. (Phase 3)

Runs a trained ACT model in closed-loop with the robot,
predicting action chunks from camera + joint state observations.
"""


class PolicyRunner:
    """Runs trained ACT policy for real-time robot control."""

    def __init__(self, model_path: str = None):
        self.model_path = model_path

    def load(self):
        """Load trained model checkpoint."""
        raise NotImplementedError("Phase 3: Train a model first")

    def predict(self, frame, joint_state):
        """Predict next action chunk given observation."""
        raise NotImplementedError("Phase 3")

    def run_episode(self, robot, camera):
        """Run full autonomous episode with the trained policy."""
        raise NotImplementedError("Phase 3")
