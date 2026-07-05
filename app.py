import json
import logging
import os
import socket
import subprocess
import tempfile
import threading
from werkzeug.utils import secure_filename

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from detector import DetectionEngine
from process_lock import SingleProcessLock

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
app = Flask(__name__)
project_root = os.path.dirname(os.path.abspath(__file__))
process_lock = SingleProcessLock(os.path.join(project_root, ".camera-service.lock"))
process_lock.acquire()
engine = DetectionEngine()
logger = logging.getLogger(__name__)
config_write_lock = threading.Lock()
EVIDENCE_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_EVIDENCE_ITEMS = 100
SETTINGS_FIELDS = {
    "evidence_max_files": {"default": 500, "allowed_values": [100, 300, 500, 1000]},
    "evidence_max_age_days": {"default": 7, "allowed_values": [1, 3, 7, 14, 30]}
}
BOOLEAN_SETTINGS_FIELDS = {"telegram_enabled"}
CHOICE_SETTINGS_FIELDS = {
    "line_position": {"allowed_values": [0.3, 0.4, 0.5, 0.6, 0.7], "type": float},
    "line_orientation": {"allowed_values": ["horizontal", "vertical"], "type": str},
    "in_direction": {"allowed_values": ["down", "up", "right", "left"], "type": str}
}


def get_tailscale_ip():
    """Return the primary Tailscale IPv4 address if Tailscale is available."""
    try:
        result = subprocess.run(
            ["tailscale", "ip", "-4"],
            check=True,
            capture_output=True,
            text=True
        )
    except (OSError, subprocess.SubprocessError):
        return ""

    for line in result.stdout.splitlines():
        ip = line.strip()
        if ip.startswith("100."):
            return ip

    return ""


def format_url(ip_address, port):
    if port == 80:
        return f"http://{ip_address}"
    return f"http://{ip_address}:{port}"


def can_bind_port(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def parse_port(value, source):
    try:
        port = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {source}: expected a whole number.") from exc

    if not 1 <= port <= 65535:
        raise ValueError(f"Invalid {source}: expected a value from 1 to 65535.")
    return port


def choose_port(host, env_port=None):
    if env_port is not None:
        return parse_port(env_port, "FLASK_PORT"), False

    preferred_port = 80
    fallback_port = 5000

    if can_bind_port(host, preferred_port):
        return preferred_port, False

    return fallback_port, True


def list_evidence_files():
    if not os.path.isdir(engine.evidence_folder):
        return []

    entries = []
    for filename in os.listdir(engine.evidence_folder):
        filepath = os.path.join(engine.evidence_folder, filename)
        if not os.path.isfile(filepath):
            continue
        if os.path.splitext(filename)[1].lower() not in EVIDENCE_IMAGE_EXTENSIONS:
            continue

        entries.append(
            {
                "filename": filename,
                "url": f"/evidence/{filename}",
                "modified_at": os.path.getmtime(filepath)
            }
        )

    return sorted(entries, key=lambda item: item["modified_at"], reverse=True)[:MAX_EVIDENCE_ITEMS]


def resolve_evidence_filepath(filename):
    safe_filename = secure_filename(filename)
    if safe_filename != filename:
        return None
    if os.path.splitext(safe_filename)[1].lower() not in EVIDENCE_IMAGE_EXTENSIONS:
        return None

    evidence_root = os.path.abspath(engine.evidence_folder)
    filepath = os.path.abspath(os.path.join(evidence_root, safe_filename))
    try:
        if os.path.commonpath([evidence_root, filepath]) != evidence_root:
            return None
    except ValueError:
        return None

    return filepath


def add_evidence_summary(status):
    evidence_files = list_evidence_files()
    status["evidence_count"] = len(evidence_files)

    if evidence_files and not status.get("last_saved_url"):
        latest = evidence_files[0]
        status["last_saved"] = latest["filename"]
        status["last_saved_url"] = latest["url"]

    return status


def parse_settings_payload(payload):
    parsed = {}
    errors = {}

    for key, options in SETTINGS_FIELDS.items():
        if key not in payload:
            continue

        raw_value = payload.get(key)
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            errors[key] = "Must be a whole number."
            continue

        if value not in options["allowed_values"]:
            errors[key] = "Invalid option selected."
            continue

        parsed[key] = value

    for key in BOOLEAN_SETTINGS_FIELDS:
        if key in payload:
            normalized = str(payload.get(key)).strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                parsed[key] = True
            elif normalized in {"0", "false", "no", "off"}:
                parsed[key] = False
            else:
                errors[key] = "Must be true or false."

    for key, options in CHOICE_SETTINGS_FIELDS.items():
        if key not in payload:
            continue
        try:
            value = options["type"](payload.get(key))
        except (TypeError, ValueError):
            errors[key] = "Invalid option selected."
            continue
        if value not in options["allowed_values"]:
            errors[key] = "Invalid option selected."
            continue
        parsed[key] = value

    return parsed, errors


def parse_boolean_payload(value, field_name):
    if isinstance(value, bool):
        return value

    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False

    raise ValueError(f"{field_name} must be true or false.")


def save_config_updates(updates):
    config_path = os.path.abspath("config.json")

    with config_write_lock:
        previous_telegram_enabled = engine.telegram_enabled
        config = dict(engine.config)
        config.update(updates)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=os.path.dirname(config_path),
                prefix=".config-",
                suffix=".tmp",
                delete=False
            ) as config_file:
                temporary_path = config_file.name
                json.dump(config, config_file, indent=4)
                config_file.write("\n")
                config_file.flush()
                os.fsync(config_file.fileno())
            os.replace(temporary_path, config_path)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                try:
                    os.remove(temporary_path)
                except OSError:
                    logger.warning("Could not remove temporary config file %s", temporary_path)

        engine.config = config
        engine.update_runtime_settings(updates)

    if "telegram_enabled" in updates:
        new_telegram_enabled = engine.telegram_enabled
        if previous_telegram_enabled != new_telegram_enabled:
            message = (
                "Telegram alerts enabled from web settings."
                if new_telegram_enabled
                else "Telegram alerts disabled from web settings."
            )
            threading.Thread(
                target=engine.send_telegram_text,
                args=(message,),
                kwargs={"replace_previous": True},
                daemon=True
            ).start()


def get_settings_options():
    options = {
        key: options["allowed_values"]
        for key, options in SETTINGS_FIELDS.items()
    }
    options.update({key: value["allowed_values"] for key, value in CHOICE_SETTINGS_FIELDS.items()})
    return options


@app.route("/")
def index():
    return render_template(
        "index.html",
        detection_banner=engine.detection_banner,
        settings=engine.get_configurable_settings(),
        settings_options=get_settings_options()
    )


@app.route("/evidence")
def evidence_gallery():
    return render_template(
        "evidence.html",
        evidence_files=list_evidence_files()
    )


@app.route("/video_feed")
def video_feed():
    if engine.is_monitoring_enabled():
        engine.ensure_camera_thread()
    return Response(
        engine.generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/status")
def status():
    if engine.is_monitoring_enabled():
        engine.ensure_camera_thread()
    return jsonify(add_evidence_summary(engine.get_status()))


@app.route("/monitoring", methods=["POST"])
def update_monitoring():
    payload = request.get_json(silent=True) or {}

    try:
        enabled = parse_boolean_payload(payload.get("enabled"), "enabled")
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    if enabled:
        engine.start_monitoring()
        engine.ensure_camera_thread()
        message = "Monitoring started."
    else:
        engine.stop_monitoring()
        message = "Monitoring stopped."

    return jsonify(
        {
            "ok": True,
            "monitoring_enabled": engine.is_monitoring_enabled(),
            "message": message
        }
    )


@app.route("/settings", methods=["POST"])
def update_settings():
    payload = request.get_json(silent=True) or {}
    updates, errors = parse_settings_payload(payload)
    if errors:
        return jsonify({"ok": False, "errors": errors}), 400

    try:
        save_config_updates(updates)
    except OSError:
        logger.exception("Could not save runtime settings")
        return jsonify({"ok": False, "error": "Could not save settings."}), 500
    return jsonify(
        {
            "ok": True,
            "settings": engine.get_configurable_settings()
        }
    )


@app.route("/counts/reset", methods=["POST"])
def reset_counts():
    engine.reset_counts()
    return jsonify({"ok": True, "in_count": 0, "out_count": 0, "occupancy": 0})


@app.route("/evidence/<filename>")
def evidence(filename):
    return send_from_directory(engine.evidence_folder, filename)


@app.route("/evidence/<filename>/delete", methods=["POST"])
def delete_evidence(filename):
    filepath = resolve_evidence_filepath(filename)
    if filepath is None:
        return jsonify({"ok": False, "error": "Invalid evidence filename."}), 400
    if not os.path.isfile(filepath):
        return jsonify({"ok": False, "error": "Evidence image was not found."}), 404

    try:
        os.remove(filepath)
    except OSError:
        logger.exception("Could not delete evidence image %s", filepath)
        return jsonify({"ok": False, "error": "Could not delete evidence image."}), 500

    status_updates = {}
    if engine.latest_status.get("last_saved") == filename:
        status_updates = {"last_saved": "None", "last_saved_url": ""}
        remaining = list_evidence_files()
        if remaining:
            latest = remaining[0]
            status_updates = {
                "last_saved": latest["filename"],
                "last_saved_url": latest["url"]
            }
        engine.set_status(**status_updates)

    return jsonify({"ok": True, **status_updates})


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port, used_fallback_port = choose_port(
        host,
        os.getenv("FLASK_PORT")
    )
    tailscale_ip = get_tailscale_ip()

    logger.info("Target objects: %s", ", ".join(sorted(engine.target_objects)))
    logger.info(
        "Confidence: %s (%s)",
        engine.confidence,
        engine.get_status()["confidence_source"]
    )
    if used_fallback_port:
        logger.info("Port 80 is busy. Falling back to port 5000.")
    logger.info("Local URL: %s", format_url("127.0.0.1", port))
    if tailscale_ip:
        logger.info("Tailscale URL: %s", format_url(tailscale_ip, port))
    app.run(host=host, port=port, debug=False, threaded=True)
