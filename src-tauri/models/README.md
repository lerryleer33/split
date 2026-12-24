# ONNX model

The default model is **htdemucs** (Demucs v4, 4-stem), exported to ONNX with
STFT/iSTFT inside the graph so the model has no complex-valued inputs or
outputs.

- Source: <https://huggingface.co/smank/htdemucs-onnx>
- File: `htdemucs.onnx`, 304,321,552 bytes
- SHA-256: `d2b401f322558cd57d67a752ed7be3fa55178a0626011eda8ac7bb74e17280c0`
- Input: `mix`, float32 `[1, 2, N]` — stereo, 44.1 kHz, dynamic length
- Output: `sources`, float32 `[1, 4, 2, N]` — stems ordered `drums`, `bass`,
  `other`, `vocals`

Processing uses 7.8-second segments (343,980 samples, divisible by 4 as
required by the model's downsampling) with 25% overlap and linear crossfade.

## Lookup order

1. `STEM_MODEL` environment variable, if set
2. `~/Library/Application Support/com.stemsplitter.app/models/htdemucs.onnx`
3. `Contents/Resources/models/htdemucs.onnx` inside the app bundle
4. `src-tauri/models/htdemucs.onnx` (development builds)

If the file is not present in any of these locations, the app downloads it from
the source URL into location 2, shows progress in the UI, checks the file size,
and verifies the SHA-256 before using it. A partial download is kept as
`htdemucs.onnx.part` and resumed on the next attempt.

## Manual download

```bash
curl -L -o src-tauri/models/htdemucs.onnx \
  https://huggingface.co/smank/htdemucs-onnx/resolve/main/htdemucs.onnx
shasum -a 256 src-tauri/models/htdemucs.onnx
```

The checksum must match the value above.

## Bundling

`tauri.conf.json` lists `models/*` under `bundle.resources`, so
`npm run tauri build` copies the model into the `.app` bundle. The model file
itself is not committed to git (see `.gitignore`); only this README is.

## Custom models

Set `STEM_MODEL=/path/to/model.onnx` to use a different compatible model. The
model must have a single float32 input `[1, 2, N]` (stereo, 44.1 kHz) and a
`[1, 4, 2, N]` output in `drums, bass, other, vocals` order. Output validation
at runtime rejects models with a different stem count or channel layout.
