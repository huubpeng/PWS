#!/usr/bin/env python3
"""Export benchmark_apple_resnet18.py's best .pth weights to ONNX.

Expected input is one float32 RGB image of shape (1, 3, 224, 224), resized
to a 256-pixel short edge, center-cropped, and ImageNet-normalized by the
camera script. Output is two logits: index 0 fresh, index 1 rotten.

The exported file is suitable for apple_sort_pi.py's --model argument.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torchvision.models import resnet18


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=script_dir / "apple_resnet18_best.pth",
        help="Best validation weights saved by benchmark_apple_resnet18.py",
    )
    parser.add_argument(
        "--output", type=Path, default=script_dir / "apple_resnet18_best.onnx",
        help="ONNX destination (default: apple_resnet18_best.onnx beside this script)",
    )
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Weights file not found: {args.weights}")
    if args.weights.resolve() == args.output.resolve():
        parser.error("--output must be different from --weights")
    try:
        import onnx
    except (ImportError, OSError) as error:
        parser.error(f"A working onnx package is required: {error}. Install or repair it with python -m pip install onnx")

    # Do not download pretrained weights: the .pth file contains the entire
    # fine-tuned model, including its ImageNet-initialized backbone.
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    try:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    except (RuntimeError, ValueError, TypeError, KeyError) as error:
        parser.error(f"Cannot load ResNet-18 weights from {args.weights}: {error}")

    model.eval()
    example = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="apple_onnx_", dir=args.output.parent) as temp_dir:
        temporary_output = Path(temp_dir) / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(
                model,
                example,
                str(temporary_output),
                input_names=["image"],
                output_names=["logits"],
                opset_version=17,
                dynamo=False,
            )
        onnx.checker.check_model(str(temporary_output))
        temporary_output.replace(args.output)

    print(f"Exported: {args.output.resolve()}")
    print("Input: image, float32 [1, 3, 224, 224], ImageNet-normalized RGB")
    print("Output: logits [1, 2] | fresh=0, rotten=1")


if __name__ == "__main__":
    main()
