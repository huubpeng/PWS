# Issue 2 — Afhankelijkheden voor de Raspberry Pi 4

Deze instructies gelden voor de cameracheck, de appelclassificatie en de besturing van de ultrasone sensor en de twee servo's op 64-bit Raspberry Pi OS.

| Wat installeer je? | Waarvoor gebruik je het? | Hoe installeer je het? |
|---|---|---|
| `python3-venv` (indien nodig) | Maakt een virtuele Python-omgeving aan. | `sudo apt install python3-venv` als het aanmaken van de omgeving aangeeft dat het pakket ontbreekt. |
| OpenCV (`opencv-python-headless`, importnaam `cv2`) | Leest beelden van de USB-webcam, zet BGR om naar RGB en slaat foto's op. | `python -m pip install opencv-python-headless` |
| Pillow (`pillow`, importnaam `PIL`) | Verkleint de camerabeelden en snijdt ze bij voordat het model ze verwerkt. | `python -m pip install pillow` |
| ONNX Runtime (`onnxruntime`) | Voert het geëxporteerde model uit op de CPU van de Pi. | `python -m pip install onnxruntime` |
| GPIO Zero (`gpiozero`) | Leest de HC-SR04-afstandssensor uit en stuurt de servo's aan. | `python -m pip install gpiozero` |
| lgpio (`lgpio`) | Geeft GPIO Zero toegang tot de GPIO-pinnen van de Pi. | `python -m pip install lgpio` |

## Eerst ssh remote control access met de Raspberrypi

```bash
In powershell
ssh gebruikersnaam@IPaddress of naam van de raspberrypi.local
```

## Virtuele omgeving maken
Als eerst maak je een map waar al je bestanden inkomen. Dit doe je met de opdracht hieronder:

```bash
mkdir naam van de map
```

Als je al een werkende `.venv` hebt, ga je naar de projectmap en activeer je die met de laatste opdracht.

```bash
cd /home/mauro/apple-sorting (voer je eigen map naam)
python3 -m venv .venv
source .venv/bin/activate
```

## Pakketten installeren

```bash
python -m pip install opencv-python-headless pillow onnxruntime gpiozero lgpio
```

Gebruik in een bestaande omgeving de OpenCV-variant die daar al werkt. Als `lgpio` tijdens de installatie een fout over compilatie geeft, raadpleeg dan de [installatiehandleiding van GPIO Zero](https://gpiozero.readthedocs.io/en/stable/installing.html).

## Installatie controleren

```bash
python -c "import cv2, PIL, onnxruntime, gpiozero, lgpio; print('Alle pakketten zijn beschikbaar')"
```

Plaats `apple_resnet18_best.onnx` in de projectmap en test de camera en het model samen.

```bash
python -u apple_camera_test.py --model apple_resnet18_best.onnx
```
