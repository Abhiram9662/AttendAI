"""Runtime verification for the OpenCV dependency bundled with the deployment."""
from pathlib import Path
import unittest

import cv2


class OpenCVRuntimeTest(unittest.TestCase):
    def test_haar_cascade_is_available_and_initializes(self):
        version = cv2.__version__
        self.assertIsInstance(version, str)
        self.assertEqual(version, "4.10.0")
        self.assertTrue(
            hasattr(cv2, "CascadeClassifier"),
            "cv2.CascadeClassifier is unavailable",
        )

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.assertTrue(Path(cascade_path).is_file(), f"Missing Haar cascade: {cascade_path}")

        detector = cv2.CascadeClassifier(cascade_path)
        self.assertFalse(detector.empty(), "Haar cascade failed to initialize")
        print(f"OpenCV version: {version}; Haar cascade: {cascade_path}")


if __name__ == "__main__":
    unittest.main()
