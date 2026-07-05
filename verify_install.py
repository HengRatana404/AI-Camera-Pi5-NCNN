import os
import platform
import sys

import cv2
import ncnn
from ultralytics import YOLO


def main():
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        raise RuntimeError("A 64-bit ARM Raspberry Pi OS installation is required.")
    if not os.path.isfile("best_ncnn_model/model.ncnn.param"):
        raise FileNotFoundError("NCNN parameter file is missing.")
    if not os.path.isfile("best_ncnn_model/model.ncnn.bin"):
        raise FileNotFoundError("NCNN weights file is missing.")

    model = YOLO("best_ncnn_model", task="detect")
    print("Architecture:", platform.machine())
    print("Python:", sys.version.split()[0])
    print("OpenCV:", cv2.__version__)
    print("NCNN module:", ncnn.__file__)
    print("Model classes:", model.names)
    print("Pi 5 NCNN installation verified.")


if __name__ == "__main__":
    main()
