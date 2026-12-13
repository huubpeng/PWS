# Issue 1 — Install the apple classifier training and export dependencies

These instructions cover the two CNN benchmark scripts and the ResNet-18 ONNX export on the Windows training computer. Run the PowerShell commands from the folder containing the scripts.

| Dependency | What it provides | How to install |
|---|---|---|
| Python 3, `venv`, and `pip` | Python executes the scripts, `venv` isolates the project, and `pip` installs the Python libraries. | Install a supported 64-bit Python release from [Python.org](https://www.python.org/downloads/windows/). Python 3.13 is an option for a fresh environment. |
| PyTorch (`torch`) | Builds and trains the CNNs. Provides tensors, autograd, `DataLoader`, AdamW, cross-entropy loss, `.pth` checkpoint writing, and the ONNX export function. | Install it together with TorchVision using the CPU or CUDA instructions below. |
| TorchVision (`torchvision`) | Provides `ImageFolder`, image transforms, the ResNet-18 architecture, and access to its pretrained ImageNet weights. | Install it together with PyTorch so the versions match. |
| Pillow (`pillow`, imported as `PIL`) | Opens JPEG and PNG images for TorchVision's image loader. | Installed automatically by TorchVision. |
| NumPy (`numpy`) | Provides array operations used by TorchVision's image transforms. | Installed automatically by TorchVision. |
| ONNX (`onnx`) | Supports exporting the trained ResNet-18 to `.onnx` and checks the exported model with `onnx.checker`. | `python -m pip install onnx` in the training environment. Required for export. |
| NVIDIA driver and CUDA-enabled PyTorch | Enable GPU training when the training computer has a supported NVIDIA GPU. | Install the [NVIDIA driver](https://www.nvidia.com/en-us/drivers/) and use the CUDA instructions below. |
| OpenSSH Client | Provides the `ssh` and `scp` commands used to connect to the Pi and transfer project files. | If missing, run the OpenSSH installation command below in administrator PowerShell. |

## Set up the Python environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For **CPU training**, install the CPU builds from the PyTorch package index.

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

For **NVIDIA GPU training**, choose Windows, Pip, Python and a compatible CUDA build in the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Run the generated command in the activated environment. Install one build of PyTorch and TorchVision per environment. Verify GPU access with `torch.cuda.is_available()`.

Install the export package and check the environment.

```powershell
python -m pip install onnx
python -c "import torch, torchvision, numpy, PIL, onnx; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
python -m pip check
```

The project exporter calls `torch.onnx.export` with `dynamo=False` and validates the result with ONNX. The ResNet-18 benchmark downloads its default ImageNet weights on the first run unless they are already cached.

## Install OpenSSH Client if needed

```powershell
Add-WindowsCapability -Online -Name OpenSSH.Client~~~~0.0.1.0
```

Use the [Microsoft OpenSSH installation guide](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_install_firstuse) for Windows setup.

## Run the project and record package versions

```powershell
python benchmark_apple_cnn.py
python benchmark_apple_resnet18.py
python export_apple_resnet18_onnx.py
python -m pip freeze --all
```

The benchmarks expect the `dataset` directory with `train`, `valid` and `test` splits. The ResNet-18 benchmark writes `apple_resnet18_best.pth`, which the exporter reads to create `apple_resnet18_best.onnx`. The dataset and the model files are project inputs and outputs.

`argparse`, `copy`, `math`, `pathlib`, `tempfile` and `time` come with Python. `pip freeze --all` lists the exact installed Python package versions, including indirect dependencies, when run in the environment used for the benchmark.
