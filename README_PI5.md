# AI Camera - Raspberry Pi 5 NCNN

This package is prepared for 64-bit Raspberry Pi OS on a Raspberry Pi 5. It contains only the NCNN model; ONNX and PyTorch model files are intentionally excluded.

Bundled ARM64 NCNN and LAPX wheels support Python 3.11, 3.12, and 3.13. Internet access is still required during installation for Ultralytics and its remaining dependencies.

## Install

```bash
unzip AI_Camera_Pi5_NCNN.zip
cd AI_Camera_Pi5_NCNN
chmod +x install_pi5.sh run_pi5.sh
./install_pi5.sh
```

## Select the camera

The default is a USB camera at `/dev/video0`:

```bash
./run_pi5.sh
```

For an official Raspberry Pi CSI camera, use Picamera2:

```bash
CAMERA_BACKEND=picamera2 ./run_pi5.sh
```

Open `http://PI_ADDRESS:5000` from another computer on the same network.

## Configuration

Edit `config.json` for confidence, image size, counting line, evidence retention, camera resolution, and FPS tuning. Environment variables override matching settings. Keep Telegram credentials out of the file when sharing the package:

```bash
export TELEGRAM_BOT_TOKEN='your-token'
export TELEGRAM_CHAT_ID='your-chat-id'
```

For better performance, begin with the supplied 640x480 camera resolution and 640-pixel inference size. This application must run as one process because it owns one camera and keeps counts in memory.

Useful FPS knobs:

- `image_size`: Lower this first. `512` is often a good speed/accuracy tradeoff on Pi 5.
- `inference_interval`: `1` runs detection on every frame. `2` or `3` improves FPS by skipping some inference passes, with some counting accuracy tradeoff.
- `jpeg_quality`: Lower values reduce CPU time spent serving the MJPEG preview. `70` to `80` is usually a good range.
- `camera_buffer_size`: Keep this at `1` for USB cameras to reduce lag from queued frames.
