import argparse
import select
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


# These labels must match ImageFolder's alphabetical index order during training.
CLASS_NAMES = ("Fresh Apples", "Rotten Apples")
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    """Match the training script's validation/test transforms, returning NCHW."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)

    # torchvision Resize(256) scales the shorter edge while preserving aspect.
    width, height = image.size
    if width < height:
        resized = (256, int(256 * height / width))
    else:
        resized = (int(256 * width / height), 256)
    image = image.resize(resized, Image.Resampling.BILINEAR)

    # Match CenterCrop(224), ToTensor(), and ImageNet normalization.
    width, height = image.size
    left = round((width - 224) / 2)
    top = round((height - 224) / 2)
    image = image.crop((left, top, left + 224, top + 224))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    return np.transpose(pixels, (2, 0, 1))[None, ...].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path,
        default=Path(__file__).resolve().with_name("apple_classifier.onnx"),
        help="Path to the exported ONNX model",
    )
    parser.add_argument("--camera", default="/dev/video0", help="Webcam device")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument(
        "--save-dir", type=Path,
        default=Path(__file__).resolve().with_name("captures"),
        help="Directory for captured JPEG images",
    )
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"ONNX model not found: {args.model}")
    args.save_dir.mkdir(parents=True, exist_ok=True)

    # ONNX Runtime executes the model on the Raspberry Pi CPU.
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open {args.camera}. Check the USB webcam device "
            "(try ls /dev/video*) and use --camera /dev/videoN."
        )

    try:
        # Request 1080p MJPEG; the webcam may choose a different supported mode.
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera ready: {actual_width}x{actual_height} ({args.camera})")
        print("Place one apple in the center. Press Enter to take a photo; q + Enter to quit.")

        # Read continually so pressing Enter captures a recent frame, even via SSH.
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("The webcam stopped returning frames.")
            if not select.select([sys.stdin], [], [], 0)[0]:
                continue

            command = sys.stdin.readline().strip().lower()
            if command == "q":
                break
            if command:
                print("Press Enter alone to capture, or q + Enter to quit.")
                continue

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            photo_path = args.save_dir / f"apple_{stamp}.jpg"
            if not cv2.imwrite(str(photo_path), frame):
                raise RuntimeError(f"Could not save photo: {photo_path}")

            # Model output is two logits, indexed like the training class folders.
            scores = session.run(None, {input_name: preprocess(frame)})[0][0]
            shifted = scores - np.max(scores)
            probabilities = np.exp(shifted) / np.exp(shifted).sum()
            predicted = int(np.argmax(probabilities))
            print(f"Saved: {photo_path}")
            print(
                f"Prediction: {CLASS_NAMES[predicted]} "
                f"({probabilities[predicted]:.1%}) | "
                f"Fresh: {probabilities[0]:.1%}, Rotten: {probabilities[1]:.1%}"
            )
            print("Press Enter for another apple; q + Enter to quit.")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        camera.release()