import os
import json
import logging
import platform
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, deque

import cv2
from ultralytics import YOLO

from camera_adapters import PiCamera2Capture

TRACKER_CONFIG = "bytetrack_person.yaml"
STATUS_UPDATE_INTERVAL_SECONDS = 0.2
TRACK_PRUNE_INTERVAL_FRAMES = 30
DISPLAY_ID_REUSE_FRAMES = 90
DISPLAY_ID_REUSE_DISTANCE = 140
logger = logging.getLogger(__name__)


class DetectionEngine:
    def __init__(self):
        self.config = self._load_config_file()
        self.model_path = self._resolve_model_path()
        self.camera_index = self._load_int_setting("CAMERA_INDEX", 0)
        self.camera_backend = self._load_string_setting("CAMERA_BACKEND", "usb").lower()
        self.evidence_folder = "evidence"
        self.confidence = self._load_float_setting("CONFIDENCE", 0.25)
        self.image_size = self._load_int_setting("IMAGE_SIZE", 960)
        self.inference_interval = max(self._load_int_setting("INFERENCE_INTERVAL", 1), 1)
        self.jpeg_quality = min(max(self._load_int_setting("JPEG_QUALITY", 80), 40), 95)
        self.camera_buffer_size = max(self._load_int_setting("CAMERA_BUFFER_SIZE", 1), 1)
        self.save_cooldown = self._load_int_setting("SAVE_COOLDOWN", 5)
        self.camera_retry_delay = self._load_int_setting("CAMERA_RETRY_DELAY", 3)
        self.evidence_max_files = self._load_int_setting("EVIDENCE_MAX_FILES", 500)
        self.evidence_max_age_days = self._load_int_setting("EVIDENCE_MAX_AGE_DAYS", 7)
        self.frame_width = self._load_int_setting("FRAME_WIDTH", 640)
        self.frame_height = self._load_int_setting("FRAME_HEIGHT", 480)
        self.camera_flip = self._load_string_setting("CAMERA_FLIP", "none").lower()
        if self.camera_flip not in {"none", "horizontal", "vertical", "both"}:
            self.camera_flip = "none"
        self.line_position = min(max(self._load_float_setting("LINE_POSITION", 0.5), 0.1), 0.9)
        self.line_orientation = self._load_string_setting("LINE_ORIENTATION", "vertical").lower()
        if self.line_orientation not in {"horizontal", "vertical"}:
            self.line_orientation = "vertical"
        default_direction = "right" if self.line_orientation == "vertical" else "down"
        self.in_direction = self._load_string_setting("IN_DIRECTION", default_direction).lower()
        valid_directions = {"right", "left"} if self.line_orientation == "vertical" else {"down", "up"}
        if self.in_direction not in valid_directions:
            self.in_direction = default_direction
        self.crossing_hysteresis = max(self._load_int_setting("CROSSING_HYSTERESIS", 12), 2)
        self.use_face_fallback = self._load_bool_setting("USE_FACE_FALLBACK", True)
        self.detection_banner = "DETECTED"
        self.target_objects = self._load_target_objects()
        self.telegram_enabled = self._load_bool_setting("TELEGRAM_ENABLED", False)
        self.telegram_bot_token = self._load_string_setting("TELEGRAM_BOT_TOKEN", "")
        self.telegram_chat_id = self._load_string_setting("TELEGRAM_CHAT_ID", "")
        self.telegram_caption_prefix = self._load_string_setting(
            "TELEGRAM_CAPTION_PREFIX",
            "AI Camera Alert"
        )
        self.model_backend = self._infer_model_backend(self.model_path)

        os.makedirs(self.evidence_folder, exist_ok=True)

        self.model = None
        self.target_class_ids = None
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self.model_lock = threading.Lock()
        self.status_lock = threading.Lock()
        self.camera_lock = threading.Lock()
        self.camera_thread_lock = threading.Lock()
        self.monitoring_lock = threading.Lock()
        self.tracking_lock = threading.RLock()
        self.evidence_lock = threading.Lock()
        self.telegram_text_lock = threading.Lock()
        self.stream_clients_lock = threading.Lock()
        self.evidence_save_times = {}
        self.last_telegram_settings_message_id = None
        self.latest_jpeg = None
        self.stream_clients = 0
        self.camera_thread = None
        self.monitoring_enabled = True
        self.started_at = None
        self.frame_count = 0
        self.fps = 0.0
        self.last_fps_time = None
        self.last_fps_frame_count = 0
        self.last_status_update_time = 0.0
        self.last_tracking_status_time = 0.0
        self.last_track_prune_frame = 0
        self.last_detection_time = None
        self.in_count = 0
        self.out_count = 0
        self.track_sides = {}
        self.track_last_seen = {}
        self.track_last_positions = {}
        self.track_display_ids = {}
        self.recent_lost_tracks = deque(maxlen=20)
        self.next_display_track_id = 1
        self.last_crossing = "None"
        self.debug_tracks = []
        self.event_history = deque(maxlen=20)
        self.calibration_version = 0

        self.latest_status = {
            "monitoring_enabled": True,
            "running": False,
            "detected": False,
            "objects": [],
            "display_objects": [],
            "people_count": 0,
            "in_count": 0,
            "out_count": 0,
            "occupancy": 0,
            "last_crossing": "None",
            "line_position": self.line_position,
            "line_orientation": self.line_orientation,
            "line_pixel_position": 0,
            "in_direction": self.in_direction,
            "target_objects": sorted(self.target_objects),
            "debug_tracks": [],
            "recent_events": [],
            "last_saved": "None",
            "last_saved_url": "",
            "last_detection": "Never",
            "frame_count": 0,
            "fps": 0.0,
            "uptime_seconds": 0,
            "camera_index": self.camera_index,
            "camera_flip": self.camera_flip,
            "confidence": self.confidence,
            "confidence_source": self._describe_setting_source("CONFIDENCE", "confidence"),
            "model_path": self.model_path,
            "model_backend": self.model_backend,
            "model_loaded": False,
            "model_error": "",
            "error": ""
        }

    def _infer_model_backend(self, model_path):
        return "ncnn" if os.path.isdir(model_path) else "onnx"

    def _resolve_model_path(self):
        env_model = os.getenv("MODEL_PATH")
        if env_model:
            return env_model

        config_model = self.config.get("model_path")
        if config_model:
            return str(config_model)

        if os.path.isdir("best_ncnn_model"):
            return "best_ncnn_model"

        return "best.onnx"

    def _load_config_file(self):
        config_path = "config.json"
        if not os.path.exists(config_path):
            return {}

        try:
            with open(config_path, "r", encoding="utf-8") as config_file:
                data = json.load(config_file)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read %s: %s", config_path, exc)
            return {}

        if not isinstance(data, dict):
            logger.warning("Invalid %s: expected an object at the top level.", config_path)
            return {}

        return data

    def _load_target_objects(self):
        env_value = os.getenv("TARGET_OBJECTS")
        if env_value is not None:
            raw_value = env_value
        else:
            raw_value = self.config.get("target_objects", "person,face")

        if isinstance(raw_value, list):
            items = raw_value
        else:
            items = str(raw_value).split(",")

        return {
            str(item).strip().lower()
            for item in items
            if str(item).strip()
        }

    def _load_int_setting(self, name, default):
        raw_value = self._get_setting_value(name)
        if raw_value is None:
            return default

        try:
            return int(raw_value)
        except ValueError:
            logger.warning("Invalid %s=%r. Using default %r.", name, raw_value, default)
            return default

    def parse_int_setting(self, value, default):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _load_float_setting(self, name, default):
        raw_value = self._get_setting_value(name)
        if raw_value is None:
            return default

        try:
            return float(raw_value)
        except ValueError:
            logger.warning("Invalid %s=%r. Using default %r.", name, raw_value, default)
            return default

    def _load_bool_setting(self, name, default):
        raw_value = self._get_setting_value(name)
        if raw_value is None:
            return default

        normalized = str(raw_value).strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False

        logger.warning("Invalid %s=%r. Using default %r.", name, raw_value, default)
        return default

    def parse_bool_setting(self, value, default):
        normalized = str(value).strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        return default

    def _load_string_setting(self, name, default):
        raw_value = self._get_setting_value(name)
        if raw_value is None:
            return default
        return str(raw_value).strip()

    def _get_setting_value(self, env_name):
        env_value = os.getenv(env_name)
        if env_value is not None:
            return env_value

        return self.config.get(env_name.lower())

    def _describe_setting_source(self, env_name, config_key):
        if os.getenv(env_name) is not None:
            return f"env:{env_name}"
        if config_key in self.config:
            return "config.json"
        return "default"

    def get_configurable_settings(self):
        return {
            "image_size": self.image_size,
            "inference_interval": self.inference_interval,
            "jpeg_quality": self.jpeg_quality,
            "evidence_max_files": self.evidence_max_files,
            "evidence_max_age_days": self.evidence_max_age_days,
            "telegram_enabled": self.telegram_enabled,
            "camera_index": self.camera_index,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "line_position": self.line_position,
            "line_orientation": self.line_orientation,
            "in_direction": self.in_direction
        }

    def update_runtime_settings(self, updates):
        self.image_size = self.parse_int_setting(
            updates.get("image_size"),
            self.image_size
        )
        self.inference_interval = max(
            self.parse_int_setting(
                updates.get("inference_interval"),
                self.inference_interval
            ),
            1
        )
        self.jpeg_quality = min(
            max(
                self.parse_int_setting(
                    updates.get("jpeg_quality"),
                    self.jpeg_quality
                ),
                40
            ),
            95
        )
        self.evidence_max_files = self.parse_int_setting(
            updates.get("evidence_max_files"),
            self.evidence_max_files
        )
        self.evidence_max_age_days = self.parse_int_setting(
            updates.get("evidence_max_age_days"),
            self.evidence_max_age_days
        )
        self.camera_index = self.parse_int_setting(
            updates.get("camera_index"),
            self.camera_index
        )
        self.frame_width = self.parse_int_setting(
            updates.get("frame_width"),
            self.frame_width
        )
        self.frame_height = self.parse_int_setting(
            updates.get("frame_height"),
            self.frame_height
        )
        calibration_changed = False
        with self.tracking_lock:
            previous_calibration = (
                self.line_position,
                self.line_orientation,
                self.in_direction
            )
            if "line_position" in updates:
                try:
                    self.line_position = min(max(float(updates["line_position"]), 0.1), 0.9)
                except (TypeError, ValueError):
                    pass
            if updates.get("line_orientation") in {"horizontal", "vertical"}:
                self.line_orientation = updates["line_orientation"]
            valid_directions = (
                {"right", "left"}
                if self.line_orientation == "vertical"
                else {"down", "up"}
            )
            if updates.get("in_direction") in valid_directions:
                self.in_direction = updates["in_direction"]
            elif self.in_direction not in valid_directions:
                self.in_direction = "right" if self.line_orientation == "vertical" else "down"

            calibration_changed = previous_calibration != (
                self.line_position,
                self.line_orientation,
                self.in_direction
            )
            if calibration_changed:
                self.calibration_version += 1
                self.track_sides.clear()
                self.track_last_seen.clear()
                self.track_last_positions.clear()
                self.track_display_ids.clear()
                self.recent_lost_tracks.clear()
                self.next_display_track_id = 1
                self.debug_tracks = []

        if calibration_changed:
            self.set_status(
                line_position=self.line_position,
                line_orientation=self.line_orientation,
                in_direction=self.in_direction,
                debug_tracks=[]
            )
        if "telegram_enabled" in updates:
            self.telegram_enabled = self.parse_bool_setting(
                updates.get("telegram_enabled"),
                self.telegram_enabled
            )

    def _telegram_ready(self):
        return (
            self.telegram_enabled
            and bool(self.telegram_bot_token)
            and bool(self.telegram_chat_id)
        )

    def has_telegram_credentials(self):
        return bool(self.telegram_bot_token) and bool(self.telegram_chat_id)

    def _build_telegram_multipart(self, filepath, caption):
        boundary = f"Boundary{int(time.time() * 1000)}"
        filename = os.path.basename(filepath)

        with open(filepath, "rb") as image_file:
            image_bytes = image_file.read()

        body = bytearray()

        def add_text_field(name, value):
            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
            )
            body.extend(f"{value}\r\n".encode("utf-8"))

        add_text_field("chat_id", self.telegram_chat_id)
        add_text_field("caption", caption)

        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(
            (
                f'Content-Disposition: form-data; name="photo"; filename="{filename}"\r\n'
                "Content-Type: image/jpeg\r\n\r\n"
            ).encode("utf-8")
        )
        body.extend(image_bytes)
        body.extend(b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode("utf-8"))

        return boundary, bytes(body)

    def format_detected_counts(self, detected_counts):
        return ", ".join(
            f"{object_name} ({count})"
            for object_name, count in sorted(detected_counts.items())
        )

    def get_people_count(self, detected_counts):
        person_count = detected_counts.get("person", 0)
        if person_count > 0:
            return person_count
        return max(detected_counts.get("face", 0), detected_counts.get("head", 0))

    def get_display_objects(self, detected_counts):
        people_count = self.get_people_count(detected_counts)
        display_objects = []

        if people_count > 0:
            label = "person" if people_count == 1 else "people"
            display_objects.append(f"{label} ({people_count})")

        for object_name, count in sorted(detected_counts.items()):
            if object_name in {"person", "face", "head"}:
                continue
            display_objects.append(f"{object_name} ({count})")

        return display_objects

    def format_telegram_counts(self, detected_counts):
        display_objects = self.get_display_objects(detected_counts)
        return ", ".join(display_objects) if display_objects else "none"

    def ensure_model_loaded(self):
        with self.model_lock:
            if self.model is not None:
                return True

            model_error = ""
            try:
                self.model = YOLO(self.model_path, task="detect")
                self.target_class_ids = [
                    class_id for class_id, class_name in self.model.names.items()
                    if str(class_name).lower() in self.target_objects
                ]
            except Exception as exc:
                model_error = f"Model load failed: {exc}"
                self.model = None
                self.target_class_ids = None

            self.set_status(
                model_loaded=self.model is not None,
                model_error=model_error,
                error=model_error
            )
            return self.model is not None

    def send_telegram_photo(
        self,
        filepath,
        detected_counts,
        captured_at,
        crossing_event=None,
        track_id=None
    ):
        if not self._telegram_ready():
            return

        event_text = "Crossing detected"
        if crossing_event == "IN":
            event_text = "Person Entered"
        elif crossing_event == "OUT":
            event_text = "Person Exited"
        if track_id is not None:
            track_text = f"#{track_id}"
        else:
            track_text = "N/A"
        inside_now = max(self.in_count - self.out_count, 0)
        caption = (
            f"{self.telegram_caption_prefix}\n\n"
            f"Event: {event_text}\n"
            f"Track ID: {track_text}\n"
            f"Time: {time.strftime('%b %d, %Y %I:%M:%S %p', time.strptime(captured_at, '%Y-%m-%d %H:%M:%S'))}\n"
            "\n"
            f"Total Entered: {self.in_count}\n"
            f"Total Exited: {self.out_count}\n"
            f"Current Occupancy: {inside_now}\n"
            "\n"
            f"Detected Now: {self.format_telegram_counts(detected_counts)}"
        )

        try:
            boundary, payload = self._build_telegram_multipart(filepath, caption)
            request = urllib.request.Request(
                url=f"https://api.telegram.org/bot{self.telegram_bot_token}/sendPhoto",
                data=payload,
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Content-Length": str(len(payload))
                },
                method="POST"
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                response.read()
            logger.info("Telegram alert sent: %s", filepath)
        except (OSError, urllib.error.URLError) as exc:
            logger.warning("Telegram alert failed: %s", exc)

    def delete_telegram_message(self, message_id):
        if not self.has_telegram_credentials() or message_id is None:
            return

        payload = urllib.parse.urlencode(
            {
                "chat_id": self.telegram_chat_id,
                "message_id": message_id
            }
        ).encode("utf-8")

        try:
            request = urllib.request.Request(
                url=f"https://api.telegram.org/bot{self.telegram_bot_token}/deleteMessage",
                data=payload,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Content-Length": str(len(payload))
                },
                method="POST"
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                response.read()
            logger.info("Previous Telegram settings message deleted")
        except (OSError, urllib.error.URLError) as exc:
            logger.warning("Telegram message delete failed: %s", exc)

    def send_telegram_text(self, message, replace_previous=False):
        if not self.has_telegram_credentials():
            return

        payload = urllib.parse.urlencode(
            {
                "chat_id": self.telegram_chat_id,
                "text": message
            }
        ).encode("utf-8")

        try:
            request = urllib.request.Request(
                url=f"https://api.telegram.org/bot{self.telegram_bot_token}/sendMessage",
                data=payload,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Content-Length": str(len(payload))
                },
                method="POST"
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                response_data = response.read()
            logger.info("Telegram status message sent")

            if replace_previous:
                sent_message_id = None
                try:
                    parsed_response = json.loads(response_data.decode("utf-8"))
                    sent_message_id = parsed_response.get("result", {}).get("message_id")
                except (AttributeError, UnicodeDecodeError, json.JSONDecodeError):
                    logger.warning("Could not read Telegram status message id")

                with self.telegram_text_lock:
                    previous_message_id = self.last_telegram_settings_message_id
                    self.last_telegram_settings_message_id = sent_message_id

                if previous_message_id and previous_message_id != sent_message_id:
                    self.delete_telegram_message(previous_message_id)
        except (OSError, urllib.error.URLError) as exc:
            logger.warning("Telegram status message failed: %s", exc)

    def prune_old_evidence(self):
        if not os.path.isdir(self.evidence_folder):
            return

        now = time.time()
        max_age_seconds = max(self.evidence_max_age_days, 0) * 86400
        entries = []

        for filename in os.listdir(self.evidence_folder):
            filepath = os.path.join(self.evidence_folder, filename)
            if not os.path.isfile(filepath):
                continue
            try:
                modified_at = os.path.getmtime(filepath)
            except OSError:
                continue
            entries.append((modified_at, filepath))

        entries.sort(reverse=True)

        for modified_at, filepath in entries:
            if max_age_seconds > 0 and now - modified_at > max_age_seconds:
                try:
                    os.remove(filepath)
                except OSError:
                    pass

        if self.evidence_max_files <= 0:
            return

        remaining_entries = []
        for filename in os.listdir(self.evidence_folder):
            filepath = os.path.join(self.evidence_folder, filename)
            if not os.path.isfile(filepath):
                continue
            try:
                modified_at = os.path.getmtime(filepath)
            except OSError:
                continue
            remaining_entries.append((modified_at, filepath))

        remaining_entries.sort(reverse=True)
        for _, filepath in remaining_entries[self.evidence_max_files:]:
            try:
                os.remove(filepath)
            except OSError:
                pass

    def set_status(self, **updates):
        with self.status_lock:
            self.latest_status.update(updates)

    def should_push_status(self, now, force=False):
        return force or (now - self.last_status_update_time) >= STATUS_UPDATE_INTERVAL_SECONDS

    def push_status(self, now=None, force=False, **updates):
        if now is None:
            now = time.time()
        if not self.should_push_status(now, force=force):
            return False
        self.set_status(**updates)
        self.last_status_update_time = now
        return True

    def get_status(self):
        with self.status_lock:
            status = dict(self.latest_status)

        if self.started_at and status["running"]:
            status["uptime_seconds"] = int(time.time() - self.started_at)
        else:
            status["uptime_seconds"] = 0

        status["monitoring_enabled"] = self.is_monitoring_enabled()
        status["frame_count"] = self.frame_count
        status["fps"] = self.fps
        return status

    def is_monitoring_enabled(self):
        with self.monitoring_lock:
            return self.monitoring_enabled

    def start_monitoring(self):
        with self.monitoring_lock:
            self.monitoring_enabled = True

        self.set_status(
            monitoring_enabled=True,
            running=False,
            detected=False,
            error=""
        )

    def stop_monitoring(self):
        with self.monitoring_lock:
            self.monitoring_enabled = False

        with self.camera_lock:
            self.latest_jpeg = None

        with self.tracking_lock:
            self.debug_tracks = []
        self.set_status(
            monitoring_enabled=False,
            running=False,
            detected=False,
            debug_tracks=[],
            error=""
        )

    def update_fps(self):
        now = time.time()

        if self.last_fps_time is None:
            self.last_fps_time = now
            self.last_fps_frame_count = self.frame_count
            self.fps = 0.0
            return

        elapsed = now - self.last_fps_time
        if elapsed < 1.0:
            return

        frames_since_last = self.frame_count - self.last_fps_frame_count
        if elapsed > 0:
            self.fps = frames_since_last / elapsed

        self.last_fps_time = now
        self.last_fps_frame_count = self.frame_count

    def open_camera(self):
        if self.camera_backend == "picamera2":
            return PiCamera2Capture(self.frame_width, self.frame_height)
        if platform.system() == "Windows":
            camera = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        else:
            camera = cv2.VideoCapture(self.camera_index)

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, self.camera_buffer_size)
        return camera

    def apply_camera_flip(self, frame):
        if self.camera_flip == "horizontal":
            return cv2.flip(frame, 1)
        if self.camera_flip == "vertical":
            return cv2.flip(frame, 0)
        if self.camera_flip == "both":
            return cv2.flip(frame, -1)
        return frame

    def has_stream_clients(self):
        with self.stream_clients_lock:
            return self.stream_clients > 0

    def _encode_stream_frame(self, frame):
        ret, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        if not ret:
            self.set_status(
                monitoring_enabled=True,
                running=False,
                error="Failed to encode a camera frame."
            )
            return

        with self.camera_lock:
            self.latest_jpeg = buffer.tobytes()

    def reset_counts(self):
        with self.tracking_lock, self.status_lock:
            self.in_count = 0
            self.out_count = 0
            self.last_crossing = "None"
            self.track_sides.clear()
            self.track_last_seen.clear()
            self.track_last_positions.clear()
            self.track_display_ids.clear()
            self.recent_lost_tracks.clear()
            self.next_display_track_id = 1
            self.event_history.clear()
            self.latest_status.update(
                in_count=0,
                out_count=0,
                occupancy=0,
                last_crossing="None",
                recent_events=[]
            )

    def _classify_line_side(self, position, line_position):
        if position < line_position - self.crossing_hysteresis:
            return "before"
        if position > line_position + self.crossing_hysteresis:
            return "after"
        return "on_line"

    def _record_crossing_event(self, track_id, event, position, line_position):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self.event_history.appendleft(
            {
                "label": f"Person {event} at {timestamp}",
                "event": event,
                "timestamp": timestamp,
                "track_id": track_id,
                "position": position,
                "line_position": line_position
            }
        )

    def _find_reusable_display_track_id(self, anchor_position):
        if anchor_position is None:
            return None

        best_match = None
        best_distance_squared = None
        max_distance_squared = DISPLAY_ID_REUSE_DISTANCE * DISPLAY_ID_REUSE_DISTANCE

        for candidate in self.recent_lost_tracks:
            if self.frame_count - candidate["last_seen"] > DISPLAY_ID_REUSE_FRAMES:
                continue

            previous_x, previous_y = candidate["anchor_position"]
            current_x, current_y = anchor_position
            distance_squared = (
                (previous_x - current_x) * (previous_x - current_x)
                + (previous_y - current_y) * (previous_y - current_y)
            )
            if distance_squared > max_distance_squared:
                continue

            if best_distance_squared is None or distance_squared < best_distance_squared:
                best_match = candidate
                best_distance_squared = distance_squared

        if best_match is None:
            return None

        self.recent_lost_tracks.remove(best_match)
        return best_match["display_track_id"]

    def _get_display_track_id(self, track_id, anchor_position=None):
        display_track_id = self.track_display_ids.get(track_id)
        if display_track_id is not None:
            return display_track_id

        display_track_id = self._find_reusable_display_track_id(anchor_position)
        if display_track_id is None:
            display_track_id = self.next_display_track_id
            self.next_display_track_id += 1
        self.track_display_ids[track_id] = display_track_id
        return display_track_id

    def _update_crossing(
        self,
        track_id,
        anchor_position,
        position,
        line_position,
        in_direction,
        calibration_version
    ):
        with self.tracking_lock:
            # Ignore a frame that was inferred using calibration which changed
            # while the model was running. The next frame establishes a fresh side.
            if calibration_version != self.calibration_version:
                return None, self._get_display_track_id(track_id, anchor_position)

            current_side = self._classify_line_side(position, line_position)
            if current_side == "on_line":
                return None, self._get_display_track_id(track_id, anchor_position)

            display_track_id = self._get_display_track_id(track_id, anchor_position)
            previous_side = self.track_sides.get(track_id)
            self.track_sides[track_id] = current_side
            self.track_last_seen[track_id] = self.frame_count
            self.track_last_positions[track_id] = anchor_position
            if previous_side is None or previous_side == current_side:
                return None, display_track_id

            moving_positive = previous_side == "before" and current_side == "after"
            positive_is_in = in_direction in {"down", "right"}
            event = "IN" if moving_positive == positive_is_in else "OUT"
            if event == "IN":
                self.in_count += 1
            else:
                self.out_count += 1
            self.last_crossing = f"{event} #{display_track_id} at {time.strftime('%Y-%m-%d %H:%M:%S')}"
            self._record_crossing_event(display_track_id, event, position, line_position)
            return event, display_track_id

    def _prune_track_history(self):
        with self.tracking_lock:
            stale_before = self.frame_count - 300
            stale_ids = [
                track_id for track_id, last_seen in self.track_last_seen.items()
                if last_seen < stale_before
            ]
            for track_id in stale_ids:
                display_track_id = self.track_display_ids.get(track_id)
                anchor_position = self.track_last_positions.get(track_id)
                if display_track_id is not None and anchor_position is not None:
                    self.recent_lost_tracks.append(
                        {
                            "display_track_id": display_track_id,
                            "last_seen": self.track_last_seen[track_id],
                            "anchor_position": anchor_position
                        }
                    )
                self.track_last_seen.pop(track_id, None)
                self.track_last_positions.pop(track_id, None)
                self.track_sides.pop(track_id, None)
                self.track_display_ids.pop(track_id, None)

    def maybe_prune_track_history(self):
        if (self.frame_count - self.last_track_prune_frame) < TRACK_PRUNE_INTERVAL_FRAMES:
            return
        self._prune_track_history()
        self.last_track_prune_frame = self.frame_count

    def maybe_update_tracking_status(self, line_position, debug_tracks, crossing_events, now=None):
        if now is None:
            now = time.time()
        should_update = (
            bool(crossing_events)
            or (now - self.last_tracking_status_time) >= STATUS_UPDATE_INTERVAL_SECONDS
        )
        if not should_update:
            return

        self.debug_tracks = sorted(debug_tracks, key=lambda item: item["track_id"])
        self.set_status(
            debug_tracks=self.debug_tracks,
            recent_events=list(self.event_history),
            line_pixel_position=line_position
        )
        self.last_tracking_status_time = now

        if crossing_events:
            self.set_status(
                last_crossing=self.last_crossing,
                recent_events=list(self.event_history)
            )

    def should_use_face_fallback(self, detected_names):
        return (
            self.use_face_fallback
            and "head" in self.target_objects
            and not detected_names
        )

    def detect_objects(self, frame, annotate=True):
        detected = False
        detected_counts = Counter()
        now = time.time()
        results = self.model.track(
            frame,
            conf=self.confidence,
            imgsz=self.image_size,
            classes=self.target_class_ids,
            persist=True,
            tracker=TRACKER_CONFIG,
            verbose=False
        )

        annotated_frame = frame.copy() if annotate else None
        height, width = frame.shape[:2]
        with self.tracking_lock:
            line_orientation = self.line_orientation
            line_position_ratio = self.line_position
            in_direction = self.in_direction
            calibration_version = self.calibration_version
        line_position = int(
            (height if line_orientation == "horizontal" else width)
            * line_position_ratio
        )
        crossing_events = []
        debug_tracks = []

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            object_name = str(self.model.names[class_id]).lower()

            if object_name in self.target_objects:
                detected = True
                detected_counts[object_name] += 1
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
                track_id = int(box.id[0]) if box.id is not None else None
                anchor_position = ((x1 + x2) // 2, (y1 + y2) // 2)
                display_track_id = None
                if object_name == "person" and track_id is not None:
                    with self.tracking_lock:
                        display_track_id = self._get_display_track_id(track_id, anchor_position)
                label = f"{object_name} {confidence:.2f}"
                if object_name == "person" and track_id is not None:
                    tracked_position = y2 if line_orientation == "horizontal" else (x1 + x2) // 2
                    current_side = self._classify_line_side(tracked_position, line_position)
                    event, display_track_id = self._update_crossing(
                        track_id,
                        anchor_position,
                        tracked_position,
                        line_position,
                        in_direction,
                        calibration_version
                    )
                    debug_tracks.append(
                        {
                            "track_id": display_track_id,
                            "side": current_side,
                            "position": tracked_position,
                            "event": event or ""
                        }
                    )
                    if event:
                        crossing_events.append(
                            {
                                "event": event,
                                "track_id": track_id,
                                "display_track_id": display_track_id
                            }
                        )

                if annotate:
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )
                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

        if self.should_use_face_fallback(detected_counts):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )

            for (x, y, w, h) in faces:
                detected = True
                detected_counts["head"] += 1
                if annotate:
                    cv2.rectangle(
                        annotated_frame,
                        (x, y),
                        (x + w, y + h),
                        (255, 0, 0),
                        2
                    )
                    cv2.putText(
                        annotated_frame,
                        "head",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2
                    )

        if annotate:
            if line_orientation == "horizontal":
                line_start, line_end = (0, line_position), (width, line_position)
            else:
                line_start, line_end = (line_position, 0), (line_position, height)

            cv2.line(annotated_frame, line_start, line_end, (0, 80, 255), 3)
        self.maybe_update_tracking_status(line_position, debug_tracks, crossing_events, now=now)
        self.maybe_prune_track_history()

        return annotated_frame, detected, dict(sorted(detected_counts.items())), crossing_events

    def save_evidence_if_needed(self, raw_frame, detected_counts, crossing_events=None):
        if not crossing_events:
            return

        saved_any = False
        for crossing in crossing_events:
            crossing_event = str(crossing.get("event", "")).strip().upper()
            track_id = crossing.get("track_id")
            display_track_id = crossing.get("display_track_id", track_id)
            if crossing_event not in {"IN", "OUT"} or track_id is None:
                logger.warning("Ignoring invalid crossing event: %r", crossing)
                continue

            now = time.time()
            cooldown_key = (track_id, crossing_event)
            with self.evidence_lock:
                previous_save_time = self.evidence_save_times.get(cooldown_key, 0.0)
                if now - previous_save_time <= self.save_cooldown:
                    continue
                # Reserve this event before writing so duplicate requests cannot
                # save or notify concurrently for the same track and direction.
                self.evidence_save_times[cooldown_key] = now
                stale_before = now - max(self.save_cooldown * 2, 60)
                self.evidence_save_times = {
                    key: saved_at
                    for key, saved_at in self.evidence_save_times.items()
                    if saved_at >= stale_before
                }

            event_slug = crossing_event.lower()
            filename = (
                f"person_{event_slug}_track_{display_track_id}_"
                f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}.jpg"
            )
            filepath = os.path.join(self.evidence_folder, filename)
            captured_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
            try:
                saved = cv2.imwrite(filepath, raw_frame)
            except cv2.error as exc:
                logger.exception("Could not save evidence image %s", filepath)
                self.set_status(error=f"Could not save evidence image: {exc}")
                saved = False

            if not saved:
                with self.evidence_lock:
                    self.evidence_save_times.pop(cooldown_key, None)
                logger.error("Could not save evidence image %s", filepath)
                self.set_status(error="Could not save evidence image.")
                continue

            saved_any = True
            self.set_status(
                last_saved=filename,
                last_saved_url=f"/evidence/{filename}"
            )
            logger.info(
                "Crossing evidence saved: event=%s track=%s objects=%s path=%s",
                crossing_event,
                display_track_id,
                detected_counts,
                filepath
            )

            if self._telegram_ready():
                threading.Thread(
                    target=self.send_telegram_photo,
                    args=(filepath, detected_counts, captured_at, crossing_event, display_track_id),
                    daemon=True
                ).start()

        if saved_any:
            self.prune_old_evidence()

    def annotate_summary(self, annotated_frame, detected_counts):
        cv2.putText(
            annotated_frame,
            self.detection_banner,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if detected_counts:
            cv2.putText(
                annotated_frame,
                self.format_detected_counts(detected_counts),
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

    def camera_worker(self):
        if not self.ensure_model_loaded():
            self.set_status(running=False, detected=False, objects=[])
            return

        self.started_at = time.time()
        self.frame_count = 0
        self.fps = 0.0
        self.last_fps_time = None
        self.last_fps_frame_count = 0
        self.last_status_update_time = 0.0
        self.last_tracking_status_time = 0.0
        self.last_track_prune_frame = 0
        last_detected = False
        last_detected_counts = {}
        last_display_objects = []
        last_people_count = 0

        while True:
            if not self.is_monitoring_enabled():
                self.set_status(
                    monitoring_enabled=False,
                    running=False,
                    detected=False,
                    error=""
                )
                time.sleep(0.2)
                continue

            camera = self.open_camera()

            if not camera.isOpened():
                camera.release()
                self.set_status(
                    monitoring_enabled=True,
                    running=False,
                    error=(
                        "Camera not found. Retrying in "
                        f"{self.camera_retry_delay}s. Try camera index 1 or close other apps using the webcam."
                    )
                )
                time.sleep(max(self.camera_retry_delay, 1))
                continue

            self.set_status(monitoring_enabled=True, running=True, error="")
            with self.tracking_lock:
                self.track_sides.clear()
                self.track_last_seen.clear()
                self.track_last_positions.clear()
                self.track_display_ids.clear()
                self.recent_lost_tracks.clear()
                self.next_display_track_id = 1

            try:
                while True:
                    if not self.is_monitoring_enabled():
                        self.set_status(
                            monitoring_enabled=False,
                            running=False,
                            detected=False,
                            debug_tracks=[],
                            error=""
                        )
                        break

                    success, frame = camera.read()
                    if not success:
                        self.set_status(
                            monitoring_enabled=True,
                            running=False,
                            error=f"Cannot read a frame from the camera. Retrying in {self.camera_retry_delay}s."
                        )
                        break
                    frame = self.apply_camera_flip(frame)

                    self.frame_count += 1
                    now = time.time()
                    self.update_fps()
                    stream_active = self.has_stream_clients()
                    should_run_inference = (
                        self.inference_interval <= 1
                        or self.frame_count % self.inference_interval == 0
                    )

                    if should_run_inference:
                        annotated_frame, detected, detected_counts, crossing_events = self.detect_objects(
                            frame,
                            annotate=stream_active
                        )
                        display_objects = self.get_display_objects(detected_counts)
                        people_count = self.get_people_count(detected_counts)
                        last_detected = detected
                        last_detected_counts = detected_counts
                        last_display_objects = display_objects
                        last_people_count = people_count
                    else:
                        annotated_frame = frame.copy()
                        detected = last_detected
                        detected_counts = last_detected_counts
                        display_objects = last_display_objects
                        people_count = last_people_count
                        crossing_events = []

                    if detected:
                        if stream_active:
                            self.annotate_summary(annotated_frame, detected_counts)
                        self.last_detection_time = now

                    self.save_evidence_if_needed(frame, detected_counts, crossing_events)

                    if stream_active:
                        self._encode_stream_frame(annotated_frame)

                    self.push_status(
                        now=now,
                        monitoring_enabled=True,
                        running=True,
                        detected=detected,
                        objects=sorted(detected_counts),
                        display_objects=display_objects,
                        people_count=people_count,
                        in_count=self.in_count,
                        out_count=self.out_count,
                        occupancy=max(self.in_count - self.out_count, 0),
                        last_crossing=self.last_crossing,
                        line_position=self.line_position,
                        line_orientation=self.line_orientation,
                        in_direction=self.in_direction,
                        fps=round(self.fps, 1),
                        last_detection=(
                            time.strftime(
                                "%Y-%m-%d %H:%M:%S",
                                time.localtime(self.last_detection_time)
                            )
                            if self.last_detection_time
                            else "Never"
                        ),
                        model_loaded=True,
                        model_error="",
                        error=""
                    )
            except Exception as exc:
                logger.exception("Detection worker failed")
                self.set_status(
                    monitoring_enabled=self.is_monitoring_enabled(),
                    running=False,
                    error=f"Detection error: {exc}"
                )
            finally:
                camera.release()
                if not self.is_monitoring_enabled():
                    with self.camera_lock:
                        self.latest_jpeg = None

            time.sleep(max(self.camera_retry_delay, 1))

    def ensure_camera_thread(self):
        with self.camera_thread_lock:
            if self.camera_thread and self.camera_thread.is_alive():
                return

            self.camera_thread = threading.Thread(
                target=self.camera_worker,
                name="camera-worker",
                daemon=True
            )
            self.camera_thread.start()

    def generate_frames(self):
        self.ensure_camera_thread()
        with self.stream_clients_lock:
            self.stream_clients += 1
        try:
            while True:
                with self.camera_lock:
                    frame_bytes = self.latest_jpeg

                if frame_bytes is None:
                    # Keep the multipart response alive through temporary camera or
                    # model errors. Once the worker recovers, this same browser
                    # connection can resume receiving frames.
                    time.sleep(0.1)
                    continue

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
        finally:
            with self.stream_clients_lock:
                self.stream_clients = max(self.stream_clients - 1, 0)
