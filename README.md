# AI Camera Pi5 NCNN

AI-based real-time person monitoring and entry/exit counting system for Raspberry Pi 5.

The application uses a camera feed, YOLO detection, ByteTrack object tracking, and an NCNN model optimized for Raspberry Pi 5. It provides a live Flask web dashboard, counts people crossing a configurable line, saves evidence images, and can send Telegram alerts.

## Features

- Real-time camera monitoring from USB camera or Raspberry Pi CSI camera
- YOLO person detection with NCNN inference
- ByteTrack-based person tracking
- Entry, exit, and occupancy counting
- Configurable counting line and direction
- Live web dashboard with MJPEG preview
- Evidence image gallery with delete support
- Optional Telegram alert notifications

## Technology Stack

- Python
- Flask
- OpenCV
- Ultralytics YOLO
- ByteTrack
- NCNN
- Raspberry Pi 5
- Telegram Bot API

## Raspberry Pi 5 Setup

See [README_PI5.md](README_PI5.md) for installation and run instructions.

Quick start:

```bash
chmod +x install_pi5.sh run_pi5.sh
./install_pi5.sh
./run_pi5.sh
```

Then open the dashboard from another device on the same network:

```text
http://PI_ADDRESS
```

If port 80 is unavailable, the app falls back to:

```text
http://PI_ADDRESS:5000
```

## Configuration

Edit [config.json](config.json) for camera, detection, counting, evidence, and alert settings.

Keep Telegram credentials out of `config.json` when sharing the project. Use environment variables instead:

```bash
export TELEGRAM_BOT_TOKEN='your-token'
export TELEGRAM_CHAT_ID='your-chat-id'
```

## Notes

This app is designed to run as one process because it owns one camera and keeps live counts in memory.

For better Raspberry Pi 5 performance, start with:

- `frame_width`: `640`
- `frame_height`: `480`
- `image_size`: `640` or `512`
- `jpeg_quality`: `70` to `80`
- `inference_interval`: `1` for accuracy, `2` or `3` for higher FPS
