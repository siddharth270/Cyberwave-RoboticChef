"""
YOLOv8 ingredient detector. (Phase 2)

Placeholder — will detect and localize sandwich ingredients
in camera frames.
"""


class IngredientDetector:
    """Detects ingredients in camera frames using YOLOv8."""

    def __init__(self, model_path: str = "data/yolo/best.pt"):
        self.model_path = model_path
        self._model = None

    def load(self):
        """Load YOLO model. Requires ultralytics."""
        # from ultralytics import YOLO
        # self._model = YOLO(self.model_path)
        raise NotImplementedError("Phase 2: Install ultralytics and train model first")

    def detect(self, frame):
        """Detect ingredients in a frame. Returns list of detections."""
        raise NotImplementedError("Phase 2")
