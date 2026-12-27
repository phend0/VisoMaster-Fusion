# Running VisoMaster Fusion on macOS

Macs have no CUDA or TensorRT. Models run through ONNX Runtime's CoreML provider
instead, which uses the GPU (Metal) and, on Apple Silicon, the Neural Engine.

| Mac | Default provider | Recording |
| --- | --- | --- |
| Apple Silicon, macOS 14 or later | CoreML | VideoToolbox (hardware) |
| Intel | CPU, CoreML selectable | libx265 |

## Setup

```bash
brew install uv ffmpeg
git clone https://github.com/VisoMasterFusion/VisoMaster-Fusion
cd VisoMaster-Fusion
./Start_mac.sh
```

The first run installs Python 3.12, the requirements and the models (about 16 GB).
Later runs start the app directly. After a `git pull`, run
`./Start_mac.sh --update`.

`Start.bat`, `Start_Portable.bat` and the portable launcher are Windows-only.

## How CoreML is made to work

Handing the original models to CoreML gains little. CoreML only accepts fixed
input sizes here, and has no kernel for `Pad`, `BatchNormalization`, `Flatten`,
`Gather` and `ReduceL2`. Each such node splits the model, and every split copies
data to the CPU and back.

`app/processors/utils/coreml_graph.py` rewrites a model the first time CoreML loads
it: it fixes the input sizes to those the app uses and replaces those operators with
exact equivalents. Most models a swap uses then contain nothing CoreML lacks. Weights
and results do not change, apart from rounding in half-precision models.
CodeFormer runs in single precision, as CoreML rejects it in half precision.

Rewritten and compiled models are kept in `coreml-cache/`. The first load of a model
is therefore slow and later ones are not. The folder can be deleted at any time.

If CoreML rejects a model, the app prints a warning and runs that model on the CPU.

## Measuring and tuning speed

```bash
.venv/bin/python -m app.tools.benchmark_macos --units ALL CPUAndGPU CPUAndNeuralEngine
```

This compares CPU and CoreML for each downloaded model, with the original and the
rewritten graph. `pieces` is how many parts CoreML split the model into; 1 is ideal.

Without `--units` it uses the hardware the app would. Results on an M4 Pro:

| Model | CPU | CoreML |
|---|---|---|
| RetinaFace | 25 ms | 4 ms |
| Inswapper128 | 290 ms | 36 ms |
| InStyleSwapper256 A | 960 ms | 136 ms |
| XSeg | 42 ms | 21 ms |
| FaceParser | 50 ms | 9 ms |
| GFPGAN v1.4 | 597 ms | 103 ms |
| CodeFormer | 1548 ms | 135 ms |
| RestoreFormer++ | 1531 ms | 113 ms |
| RealESRGAN x2 (512 px tile) | 6658 ms | 146 ms |

The app runs most models on the GPU and the upscalers with the Neural Engine
(`COMPUTE_UNITS` in `coreml_graph.py`). To use one setting for every model instead:

```bash
VISOMASTER_COREML_UNITS=ALL ./Start_mac.sh
```

On Intel Macs CPU stays the default. CoreML was slower there on the original graphs
(i7-9750H / Radeon Pro 5300M: `inswapper_128` 1244 ms against 1021 ms on CPU), and
the rewritten graphs have not been measured on Intel.

## Why torch stays on the CPU

Only the models run on the GPU; the image processing between them runs on the CPU.
Torch does support Metal, but the pipeline passes tensors to ONNX Runtime by memory
address, and ONNX Runtime cannot read a Metal buffer. Every tensor would have to be
copied back before each model. `platform_support.torch_device_for_provider()` is the
place that decides this.

## Notes

- **Webcam:** macOS asks for camera permission for the terminal app. If no webcam
  appears, enable it under System Settings > Privacy & Security > Camera, then
  restart the terminal.
- **Virtual camera:** needs OBS with its virtual camera installed.
- **SDR presets:** p1-p7 are NVIDIA presets. With libx265 they select the nearest
  equivalent; VideoToolbox has none and ignores them, as it does the AQ switches.
- **Memory bar:** shows system memory, which the GPU shares.
- **Workspaces from Windows:** a saved TensorRT or CUDA setting falls back to the best
  provider available, and a Windows webcam backend to the default one.
- **Rosetta:** an Intel Python on Apple Silicon has no GPU acceleration.
  `Start_mac.sh` refuses to run with one.
