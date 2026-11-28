# Thermal Fusion

Android app for the **HIK "HikCamera" USB-C thermal camera** (`2bdf:0102`, sold as HTI HT-203U / HT-105, 256×192).
A replacement for the vendor app: **true aligned overlay** on the phone camera instead of picture-in-picture,
calibrated per-pixel temperatures, both streams saved together, and paired dataset export.

**Install:** open the newest APK from [Releases](https://github.com/MohitBurkule/thermal-fusion/releases/latest).
The app updates itself after that.

## Features
- **No vendor SDK.** Pure-Kotlin USB driver (UVC over bulk + vendor extension unit) that switches the camera
  into its factory-calibrated *mode 8*: every pixel in °C (`code/64 − 50`).
- **Fusion view**: thermal layer drawn over the live camera with adjustable opacity; Thermal-only / Camera-only modes.
- **Alignment that survives distance changes.** The camera is rigid in the USB-C port, so one calibration per phone
  model (drag / pinch / twist, saved per model) plus a parallax model (`offset = baseline / distance`).
  Distance from a slider or **Auto** (edge matching between thermal and camera, 1-D search).
  Starts from a Pixel 10 Pro XL preset (82° main camera, ~150 mm lens-to-port baseline).
- Temperature-domain bicubic upscaling (2× / 4× "HD"), 6 palettes, hottest/coldest markers, tap for spot temperature.
- **Photo** saves: full-res camera JPEG, fused JPEG, thermal PNG, raw temperatures (`.tfr`).
- **Video** saves: camera MP4 + every thermal frame (`.tfr`, nanosecond timestamps on the same clock).
- **Export pairs**: phone photo + the thermal frame closest in time, every N seconds → `Documents/ThermalFusion/pairs/`.
  Read `.tfr` files on a PC with `tools/read_tfr.py`.

## Credits
Protocol: [Krastanov/ht-203u-linux](https://github.com/Krastanov/ht-203u-linux). Verified on firmware 4.09.
Built from [android-app-template](https://github.com/MohitBurkule/android-app-template).
