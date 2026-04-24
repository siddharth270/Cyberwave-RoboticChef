"""
Camera stream from Raspberry Pi.

Phase 2: Provides frame capture for YOLO detection and state checking.
"""

from typing import Optional
import numpy as np


class Camera:
    """
    Captures frames from the SO-101's wrist camera via Pi.

    Connects to the MJPEG stream served from the Raspberry Pi.
    """

    def __init__(self, stream_url: str = "http://10.0.0.152:8080"):
        self.stream_url = stream_url
        self._connected = False

    def connect(self) -> bool:
        """Connect to camera stream. Requires opencv-python."""
        try:
            import cv2

            self._cap = cv2.VideoCapture(self.stream_url)
            self._connected = self._cap.isOpened()
            return self._connected
        except ImportError:
            print("⚠ opencv-python not installed. Camera disabled.")
            return False

    def get_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame. Returns BGR numpy array or None."""
        if not self._connected:
            return None
        ret, frame = self._cap.read()
        return frame if ret else None

    def release(self):
        if self._connected:
            self._cap.release()
            self._connected = False
