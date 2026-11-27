# voz-openwhispr

Run `desert-ant-labs/voz` locally inside [OpenWhispr](https://github.com/OpenWhispr/openwhispr) on Windows.

OpenWhispr runs local Parakeet models through `sherpa-onnx-ws-win32-x64.exe`, which expects the `sherpa-onnx` `nemo_transducer` layout (`encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`). `desert-ant-labs/voz` ships a different ONNX export (`mel.onnx`, `encoder.onnx` + `encoder.weights`, `decoder.onnx` + `embedding.f16`, `vocab.json`, `meta.json`). This repository bridges the two with a single Rust executable and an optional single-file installer.

## What is in here

- `voz-openwhispr-bridge` (`sherpa-onnx-ws-win32-x64.exe`): A standalone WebSocket server that implements OpenWhispr's `sherpa-onnx-ws` CLI flags and binary audio protocol while running `desert-ant-labs/voz` (`onnx-fp16`) through statically linked ONNX Runtime (`ort`). It discovers the `voz` model directory automatically and falls back to `sherpa-onnx-ws-win32-x64.orig.exe` if `voz` is missing or a non-transducer model (such as `cohere-transcribe`) is selected.
- `voz-openwhispr-installer` (`voz-openwhispr-installer.exe`): A single-file installer that embeds `sherpa-onnx-ws-win32-x64.exe`, checks for OpenWhispr, locates or downloads `desert-ant-labs/voz` (`onnx-fp16`) from Hugging Face into `%USERPROFILE%\.cache\openwhispr\voz-models\onnx-fp16`, backs up the original OpenWhispr binary, installs the bridge, and runs `--check`.

## Quick start (pre-built installer)

1. Download `voz-openwhispr-installer.exe` from Releases.
2. Right-click Command Prompt or PowerShell and choose **Run as administrator**.
3. Run:

```bat
voz-openwhispr-installer.exe
```

Use `--dry-run` to inspect what it will do without modifying `C:\Program Files\OpenWhispr`:

```bat
voz-openwhispr-installer.exe --dry-run
```

4. Launch OpenWhispr and select **Parakeet TDT 0.6B** as your local transcription model.

## Building from source

Requires [Rust](https://rustup.rs/) (`cargo`). Build the bridge first because the installer embeds the compiled bridge binary at compile time:

```bat
cargo build --release --manifest-path voz-openwhispr-bridge\Cargo.toml
cargo build --release --manifest-path voz-openwhispr-installer\Cargo.toml
```

Outputs:
- `voz-openwhispr-bridge\target\release\sherpa-onnx-ws-win32-x64.exe`
- `voz-openwhispr-installer\target\release\voz-openwhispr-installer.exe`

## Model discovery order

The bridge checks for `desert-ant-labs/voz` (`onnx-fp16`) in this order:

1. `VOZ_MODEL_DIR` environment variable
2. The parent directory of `--encoder`
3. `.\voz-models\onnx-fp16` or `.\onnx-fp16` next to the executable
4. `%USERPROFILE%\.cache\openwhispr\voz-models\onnx-fp16`
5. `%USERPROFILE%\.cache\voz\onnx-fp16`
6. `%LOCALAPPDATA%\voz\onnx-fp16`
7. `%APPDATA%\open-whispr\voz-models\onnx-fp16`

## Restoring the original OpenWhispr binary

Run in an **Administrator** Command Prompt:

```bat
taskkill /F /IM OpenWhispr.exe /IM sherpa-onnx-ws-win32-x64.exe 2>nul
move /Y "C:\Program Files\OpenWhispr\resources\bin\sherpa-onnx-ws-win32-x64.orig.exe" "C:\Program Files\OpenWhispr\resources\bin\sherpa-onnx-ws-win32-x64.exe"
```

## License

Code in this repository is licensed under the [MIT License](LICENSE). `desert-ant-labs/voz` model weights are subject to the [Desert Ant Labs Source-Available License](https://huggingface.co/desert-ant-labs/voz).
