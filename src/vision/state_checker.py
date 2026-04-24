"""
Assembly state verification. (Phase 2)

Checks camera frames to verify ingredients have been
placed correctly during sandwich assembly.
"""


class StateChecker:
    """Verifies sandwich assembly state using vision."""

    def __init__(self, detector=None):
        self.detector = detector

    def verify_placement(self, frame, expected_ingredient: str) -> bool:
        """Check if ingredient was placed correctly. Returns True/False."""
        raise NotImplementedError("Phase 2")

    def get_assembly_state(self, frame) -> list:
        """Get list of ingredients currently in the assembly zone."""
        raise NotImplementedError("Phase 2")
