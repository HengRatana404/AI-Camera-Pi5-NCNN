import logging


logger = logging.getLogger(__name__)


class PiCamera2Capture:
    """Small cv2.VideoCapture-compatible adapter for Raspberry Pi CSI cameras."""

    def __init__(self, width, height):
        self.camera = None
        self.opened = False
        try:
            from picamera2 import Picamera2

            self.camera = Picamera2()
            configuration = self.camera.create_video_configuration(
                main={"size": (width, height), "format": "BGR888"},
                buffer_count=4
            )
            self.camera.configure(configuration)
            self.camera.start()
            self.opened = True
        except Exception:
            logger.exception("Could not initialize the Picamera2 camera backend")
            self.release()

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.opened or self.camera is None:
            return False, None
        try:
            return True, self.camera.capture_array("main")
        except Exception:
            logger.exception("Could not capture a Picamera2 frame")
            return False, None

    def set(self, _property, _value):
        return True

    def release(self):
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                pass
            try:
                self.camera.close()
            except Exception:
                pass
        self.camera = None
        self.opened = False

