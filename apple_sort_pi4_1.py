#!/usr/bin/env python3
"""One apple per cycle, using a Raspberry Pi 4, UVC webcam and two positional servos.
Start over SSH with python3 -u apple_sort_pi4.py. Press Ctrl+C to stop.
"""

import argparse
import math
import signal
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from threading import Condition, Event, Thread

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


# ------------------ EDIT YOUR MACHINE SETTINGS HERE ------------------
# Physical pin 1 is 3.3 V. Use a servo-rated external supply with common GND.
# HC-SR04: VCC physical 2, GND 9; ECHO goes through a 5 V to 3.3 V divider.
BUFFER_GPIO = 17             # servo 1: physical signal 32, ground 6
SORTER_GPIO = 4              # servo 2: physical signal 7, ground 14
TRIGGER_GPIO = 23            # HC-SR04 TRIG: physical 16
ECHO_GPIO = 24               # HC-SR04 ECHO: physical 18 via divider

# Absolute target angles on an assumed 0..180 degree positional servo.
BUFFER_OPEN_DEG = 30
BUFFER_BLOCK_DEG = 180      # +120 degrees on detection
SORTER_FRESH_DEG = 45        # rest position; fresh apples pass straight through
SORTER_ROTTEN_DEG = 135      # +90 degrees for a rotten apple
# Set the pulse widths for 0 and 180 degrees from each servo's specifications.
BUFFER_PULSES_MS = (1.0, 2.0)
SORTER_PULSES_MS = (1.0, 2.0)

SENSOR_TO_BLOCK_S = 5.0     # wait after sensor detection before moving servo 1
BLOCK_TO_PHOTO_S = 2.0       # wait after blocking for the apple to settle
PHOTO_TO_INFERENCE_S = 0.0  # wait after taking the photo before inference
# Servo 1 stays blocked through the latter two waits and inference, then opens.
SORTER_DELAY_S = 0.0         # from buffer release to commanding servo 2
SORTER_HOLD_S = 2.0          # from divert command to return command
REARM_SETTLE_S = 0.5         # time for arms to settle before checking clear
DETECT_CM = 7.0           # must be below the empty-lane reading (you measured 9.5 cm)
CLEAR_CM = 15.0              # empty lane should give a valid echo beyond this
CONFIRM_READINGS = 2
POLL_S = 0.07

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "apple_resnet18_best.onnx"
CAMERA_DEVICE = "/dev/video0"
CAMERA_WIDTH, CAMERA_HEIGHT = 1920, 1080
PHOTO_DIR = BASE / "captures"
# ---------------------------------------------------------------------

CLASS_NAMES = ("Fresh Apples", "Rotten Apples")
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


def preprocess(frame_bgr):
    """Use the same Resize(256), CenterCrop(224), normalization as inference."""
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    width, height = image.size
    if width < height:
        resized = (256, int(256 * height / width))
    else:
        resized = (int(256 * width / height), 256)
    image = image.resize(resized, Image.Resampling.BILINEAR)
    width, height = image.size
    left = round((width - 224) / 2)
    top = round((height - 224) / 2)
    pixels = np.asarray(image.crop((left, top, left + 224, top + 224)), dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    return np.transpose(pixels, (2, 0, 1))[None, ...].astype(np.float32)


def classify(session, input_name, frame):
    scores = np.asarray(session.run(None, {input_name: preprocess(frame)})[0]).reshape(-1)
    if scores.size != len(CLASS_NAMES) or not np.isfinite(scores).all():
        raise RuntimeError(f"Expected two finite logits; got {scores}")
    shifted = scores - scores.max()
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum()
    return int(np.argmax(scores)), probabilities


class CameraStream:
    """Drain USB camera continuously, including during inference and gate waits."""

    def __init__(self, camera):
        self.camera = camera
        self.condition = Condition()
        self.stop = Event()
        self.frame = None
        self.captured_at = 0.0
        self.error = None
        self.worker = Thread(target=self.read_frames, daemon=True)
        self.worker.start()

    def read_frames(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.camera.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames")
                with self.condition:
                    self.frame = frame
                    self.captured_at = time.monotonic()
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()
        finally:
            self.camera.release()

    def check(self):
        with self.condition:
            if self.error is not None:
                raise RuntimeError(str(self.error)) from self.error
            if self.frame is not None and time.monotonic() - self.captured_at > 5:
                raise RuntimeError("No camera frame received for over 5 seconds")

    def fresh_frame(self):
        # Wait for a frame received AFTER this request, not the pre-delay frame.
        requested_at = time.monotonic()
        with self.condition:
            while self.frame is None or self.captured_at <= requested_at:
                if self.error is not None:
                    raise RuntimeError(str(self.error)) from self.error
                remaining = 5.0 - (time.monotonic() - requested_at)
                if remaining <= 0:
                    raise RuntimeError("Timed out waiting for a fresh camera frame")
                self.condition.wait(min(remaining, 0.2))
            return self.frame.copy()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=2.0)
        # The worker owns camera.release(), avoiding release/read races.


def wait_for_sensor(sensor, stream, *, clear):
    count = 0
    while count < CONFIRM_READINGS:
        stream.check()
        cm = 100.0 * sensor.distance
        matched = CLEAR_CM <= cm <= 100 if clear else 2 <= cm <= DETECT_CM
        count = count + 1 if matched else 0
        if count < CONFIRM_READINGS:
            time.sleep(POLL_S)


def move(servo, angle, label):
    if servo is not None:
        servo.angle = angle
    prefix = "DRY RUN: " if servo is None else ""
    print(f"{prefix}{label}: {angle:g} degrees", flush=True)


def process_apple(buffer, sorter, stream, session, input_name, photo_dir):
    print(f"Apple detected - blocking in {SENSOR_TO_BLOCK_S:g} s", flush=True)
    time.sleep(SENSOR_TO_BLOCK_S)
    move(buffer, BUFFER_BLOCK_DEG, "Blocking apple")
    print(f"Taking photo in {BLOCK_TO_PHOTO_S:g} s", flush=True)
    time.sleep(BLOCK_TO_PHOTO_S)
    frame = stream.fresh_frame()
    captured = time.monotonic()
    photo = photo_dir / f"apple_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(photo), frame):
        raise RuntimeError(f"Could not save photo: {photo}")
    print(f"Photo: {photo}", flush=True)
    print(f"Starting inference at least {PHOTO_TO_INFERENCE_S:g} s after capture", flush=True)
    time.sleep(max(0, captured + PHOTO_TO_INFERENCE_S - time.monotonic()))
    predicted, probabilities = classify(session, input_name, frame)
    print(f"{CLASS_NAMES[predicted]} | fresh {probabilities[0]:.1%}, rotten {probabilities[1]:.1%}",
          flush=True)

    move(buffer, BUFFER_OPEN_DEG, "Inference complete - releasing apple")
    time.sleep(SORTER_DELAY_S)
    if predicted == 1:
        move(sorter, SORTER_ROTTEN_DEG, "Divert rotten apple")
        time.sleep(SORTER_HOLD_S)
        move(sorter, SORTER_FRESH_DEG, "Return sorter to rest")
    else:
        print("Fresh apple - sorter stays at rest", flush=True)
        time.sleep(SORTER_HOLD_S)  # allow the apple to pass before another cycle
    time.sleep(REARM_SETTLE_S)


def validate():
    if not all(math.isfinite(a) and 0 <= a <= 180 for a in (
            BUFFER_OPEN_DEG, BUFFER_BLOCK_DEG, SORTER_FRESH_DEG, SORTER_ROTTEN_DEG)):
        raise ValueError("Servo target angles must be between 0 and 180 degrees")
    for low, high in (BUFFER_PULSES_MS, SORTER_PULSES_MS):
        if not 0 < low < high < 20:
            raise ValueError("Invalid servo pulse widths (milliseconds)")
    if not all(math.isfinite(t) and t >= 0 for t in (
            SENSOR_TO_BLOCK_S, BLOCK_TO_PHOTO_S, PHOTO_TO_INFERENCE_S,
            SORTER_DELAY_S, SORTER_HOLD_S, REARM_SETTLE_S)):
        raise ValueError("Timing settings must be finite and nonnegative")
    if not (2 <= DETECT_CM < CLEAR_CM < 100 and POLL_S > 0 and CONFIRM_READINGS >= 1):
        raise ValueError("Check distance thresholds, polling interval and confirmation count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--camera", default=CAMERA_DEVICE)
    parser.add_argument("--save-dir", type=Path, default=PHOTO_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Run sensor, camera and inference with servo signals disabled")
    args = parser.parse_args()
    validate()
    if not args.model.is_file():
        parser.error(f"Cannot find {args.model}. Place the exported ONNX beside this script or use --model.")
    from gpiozero import AngularServo, DistanceSensor

    print(f"Loading {args.model}...", flush=True)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    args.save_dir.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        try:
            if not camera.isOpened():
                raise RuntimeError(f"Could not open {args.camera}")
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            stream = CameraStream(camera)  # the reader thread now owns camera.release()
        except BaseException:
            camera.release()
            raise
        stack.callback(stream.close)
        frame = stream.fresh_frame()
        print(f"Camera ready: {frame.shape[1]}x{frame.shape[0]}", flush=True)
        sensor = stack.enter_context(DistanceSensor(echo=ECHO_GPIO, trigger=TRIGGER_GPIO,
                                                    max_distance=1, queue_len=3, partial=True))
        buffer = sorter = None
        if not args.dry_run:
            def servo(pin, rest, pulses):
                return stack.enter_context(AngularServo(
                    pin, min_angle=0, max_angle=180, initial_angle=rest,
                    min_pulse_width=pulses[0]/1000, max_pulse_width=pulses[1]/1000))
            buffer = servo(BUFFER_GPIO, BUFFER_OPEN_DEG, BUFFER_PULSES_MS)
            sorter = servo(SORTER_GPIO, SORTER_FRESH_DEG, SORTER_PULSES_MS)
            time.sleep(REARM_SETTLE_S)
        else:
            print("DRY RUN: servo signals disabled", flush=True)

        while True:
            print("READY - feed one apple", flush=True)
            wait_for_sensor(sensor, stream, clear=False)
            process_apple(buffer, sorter, stream, session, input_name, args.save_dir)
            print("Waiting for upstream sensor to clear", flush=True)
            wait_for_sensor(sensor, stream, clear=True)


if __name__ == "__main__":
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    except Exception as exc:
        raise SystemExit(f"Error: {exc}") from exc
