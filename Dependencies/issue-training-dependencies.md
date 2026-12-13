# Issue 1 — Afhankelijkheden voor trainen en exporteren op Windows

De eigen CNN en ResNet-18 zijn getraind op een Windows-computer met Visual Studio Code (VS Code). Voer de PowerShell-opdrachten uit in de ingebouwde terminal van VS Code, vanuit de map met de trainingsscripts.

## Visual Studio Code instellen

| Wat installeer je? | Waarvoor gebruik je het? | Hoe installeer je het? |
|---|---|---|
| Visual Studio Code | Opent en bewerkt de scripts en biedt een ingebouwde terminal. | Download het Windows-installatieprogramma via [de website van VS Code](https://code.visualstudio.com/download). |
| Python-extensie van Microsoft (`ms-python.python`) | Voegt Python-ondersteuning toe en laat je de Python-omgeving van het project selecteren. | Open **Extensions** met **Ctrl+Shift+X**, zoek **Python** van Microsoft en klik op **Install**. Zie [de Python-extensie](https://marketplace.visualstudio.com/items?itemName=ms-python.python). |

Open de projectmap via **File → Open Folder**. Open daarna een PowerShell-terminal via **Terminal → New Terminal**.

## Python en trainingspakketten

| Wat installeer je? | Waarvoor gebruik je het? | Hoe installeer je het? |
|---|---|---|
| Python 3 (64 bits) | Voert de scripts uit. | Installeer een door PyTorch ondersteunde versie via [Python.org](https://www.python.org/downloads/windows/) als Python nog ontbreekt. |
| PyTorch (`torch`) | Traint beide modellen. Levert onder meer AdamW, de cross-entropieverliesfunctie en de functie voor export naar ONNX. | Installeer samen met TorchVision. Gebruik de CPU-opdracht hieronder of kies de CUDA-versie voor een NVIDIA-GPU. |
| TorchVision (`torchvision`) | Laadt en bewerkt de afbeeldingen en levert ResNet-18 met de voorgetrainde ImageNet-gewichten. | Installeer samen met PyTorch met dezelfde opdracht. |
| ONNX (`onnx`) | Is nodig voor de export en controle van `apple_resnet18_best.onnx`. | `python -m pip install onnx` |
| NVIDIA-stuurprogramma (alleen voor GPU-training) | Geeft PyTorch toegang tot een ondersteunde NVIDIA-GPU. | Installeer zo nodig het [NVIDIA-stuurprogramma](https://www.nvidia.com/en-us/drivers/) voor je videokaart. |

## Virtuele omgeving maken

Activeer je bestaande `.venv` of maak eerst een nieuwe omgeving met de eerste opdracht.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Druk in VS Code op **Ctrl+Shift+P**, kies `Python: Select Interpreter` en selecteer de interpreter in `.venv` (`.venv\Scripts\python.exe`). De editor en de installatiestappen gebruiken dan dezelfde projectomgeving. Zie [Python-omgevingen in VS Code](https://code.visualstudio.com/docs/python/environments).

## PyTorch en TorchVision installeren

Gebruik de volgende opdracht voor training op de **CPU**.

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Voor training op een **NVIDIA-GPU** kies je Windows, Pip, Python en een passende CUDA-versie in de [PyTorch-installatiekiezer](https://pytorch.org/get-started/locally/). Voer de gegenereerde opdracht uit in je virtuele omgeving.

## ONNX installeren en de omgeving controleren

```powershell
python -m pip install onnx
python -c "import torch, torchvision, onnx; print('PyTorch:', torch.__version__); print('CUDA beschikbaar:', torch.cuda.is_available())"
```

## Trainen en exporteren

```powershell
python benchmark_apple_cnn.py
python benchmark_apple_resnet18.py
python export_apple_resnet18_onnx.py
```

De scripts verwachten een map `dataset` met de submappen `train`, `valid` en `test`. De ResNet-18-benchmark slaat de beste gewichten op als `apple_resnet18_best.pth`. Met die gewichten maakt het exportscript `apple_resnet18_best.onnx`.
