# Stem Splitter

Stem Splitter is a macOS desktop app that separates a song into four stems:
vocals, drums, bass, and other. It runs the
[htdemucs](https://github.com/facebookresearch/demucs) model (Demucs v4) in ONNX
format with ONNX Runtime, locally on the CPU. No Python environment, account, or
internet connection is needed once the model is on disk.

## Requirements

- macOS on Intel (x86_64). On Apple Silicon the app runs through Rosetta 2.
- About 1 GB of free disk space for the app, model, and temporary output.
- For the Gatekeeper step on downloaded builds, see [Install](#install).

## Install

Release builds are distributed as a DMG. Open the DMG, drag **Stem Splitter**
into `/Applications`, and launch it.

The bundle is ad-hoc signed and not notarized by Apple, so Gatekeeper blocks the
first launch of a downloaded copy. Starting with macOS 15, right-click → Open no
longer bypasses this. Use one of these instead:

1. Open the app once and dismiss the dialog. Then go to
   **System Settings → Privacy & Security → Security**, click **Open Anyway**
   for Stem Splitter, and enter your password.
2. Or remove the quarantine attribute in Terminal:

   ```bash
   xattr -dr com.apple.quarantine "/Applications/Stem Splitter.app"
   open "/Applications/Stem Splitter.app"
   ```

If macOS still refuses to launch it, re-sign the copy on the target Mac:

```bash
codesign --force --deep --sign - "/Applications/Stem Splitter.app"
xattr -cr "/Applications/Stem Splitter.app"
open "/Applications/Stem Splitter.app"
```

The quarantine step is needed once per downloaded copy. A new download or a
copy transferred to another Mac is quarantined again; apps built locally are
not.

The release build is x86_64. If Rosetta 2 is not installed on an Apple Silicon
Mac, install it first:

```bash
softwareupdate --install-rosetta --agree-to-license
```

## Build from source

Requirements:

- macOS with Xcode Command Line Tools (`xcode-select --install`)
- Node.js 20 or newer
- Rust stable via [rustup](https://rustup.rs)
- Network access on the first build (npm packages, Cargo crates, and the ONNX
  Runtime binary are fetched at build time)
- Python 3 with `numpy` and `Pillow` only if you want to regenerate the app icon

```bash
npm install
npm run tauri dev      # run in development
npm run tauri build    # build release .app and .dmg
```

Build output:

- `src-tauri/target/release/bundle/dmg/Stem Splitter_0.1.0_x64.dmg`
- `src-tauri/target/release/bundle/macos/Stem Splitter.app`

The DMG includes the model weights (`src-tauri/models/htdemucs.onnx`, about
304 MB), so the installed app works offline.

To build without the Tauri CLI:

```bash
npm run build
cd src-tauri && cargo build --release
./target/release/stem-splitter
```

## Usage

1. Launch Stem Splitter. The line below the header shows whether the model is
   already available or will be downloaded on the first run.
2. Drop an audio file onto the window or click **Pilih File Audio**. Supported
   extensions are MP3, WAV, FLAC, OGG (Vorbis), M4A, and AAC.
3. Select the stems you want. All four are enabled by default.
4. Click **Proses**. Progress and the current stage are shown below the
   controls; **Batal** cancels the running job.
5. When processing finishes, each stem is listed with a **Tampilkan** button
   that reveals the file in Finder. **Buka Folder** opens the output folder.

Only one job can run at a time.

## Output

Stems are written next to the source file:

```
<folder lagu>/<nama lagu>_stems/<nama lagu>_<stem>.wav
```

Each file is 32-bit float WAV, 44.1 kHz, stereo. If the song folder is not
writable, output falls back to:

```
~/Library/Application Support/com.stemsplitter.app/outputs/<nama lagu>_stems/
```

Only the selected stems are written. An existing file with the same name is
overwritten.

## Model

The bundled model is `htdemucs.onnx` (304,321,552 bytes, SHA-256
`d2b401f322558cd57d67a752ed7be3fa55178a0626011eda8ac7bb74e17280c0`), hosted at
[huggingface.co/smank/htdemucs-onnx](https://huggingface.co/smank/htdemucs-onnx).

At startup the app looks for the model in this order:

1. `STEM_MODEL` environment variable, if set
2. `~/Library/Application Support/com.stemsplitter.app/models/htdemucs.onnx`
3. `Contents/Resources/models/htdemucs.onnx` inside the app bundle
4. `src-tauri/models/htdemucs.onnx` (development builds)

If the model is not found anywhere, the first **Proses** action downloads it to
location 2 with a progress indicator, verifies the size and SHA-256, and then
runs it. Downloads require `curl`, which ships with macOS. Details and manual
download instructions are in [`src-tauri/models/README.md`](src-tauri/models/README.md).

A compatible custom model can be used via `STEM_MODEL=/path/to/model.onnx`. It
must accept input `mix` of shape `[1, 2, N]` (float32, stereo, 44.1 kHz) and
return `sources` of shape `[1, 4, 2, N]` with stem order `drums, bass, other,
vocals`.

## How it works

1. **Decode.** The file is decoded with [Symphonia](https://github.com/pdeljanov/Symphonia),
   converted to stereo, and linearly resampled to 44.1 kHz.
2. **Chunk.** Audio is cut into 7.8-second segments (343,980 samples) with 25%
   overlap. If the last segment would run past the end, it is shifted back so
   it ends exactly at the end of the song.
3. **Separate.** A single ONNX Runtime session runs the model segment by
   segment on the CPU, using up to 6 threads. Cancellation terminates the
   current inference call and stops at the next segment boundary.
4. **Reconstruct.** Segment outputs are overlap-added with linear crossfade
   weights that sum to 1 in the overlapping regions, then normalized by the
   accumulated weight.
5. **Write.** Each requested stem is clamped to `[-1, 1]` and written as a
   float32 stereo WAV.

Inference speed depends on the CPU. On a 6-core Intel Mac it runs at roughly
0.5–0.8× realtime: a 4-minute song takes about 5–8 minutes. Processing is CPU
only; no GPU or Neural Engine is used.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `STEM_MODEL` | Path to a compatible ONNX model; overrides the bundled model. |

The ignored integration tests use `STEM_PROBE_AUDIO` (path to an audio file),
and optionally `STEM_PROBE_SECONDS` (default `12`, `0` for the whole file) and
`STEM_PROBE_OUT` (directory for WAV output).

## Tests

Unit tests cover SHA-256, segment chunking, and resampling:

```bash
cd src-tauri
cargo test --lib
```

The remaining tests are marked `#[ignore]` because they need the model file
(and, for the last two, an audio file):

```bash
cargo test --release --lib model_checksum_matches -- --ignored --nocapture

STEM_PROBE_AUDIO="/path/song.mp3" \
  cargo test --release --lib probe_real_model -- --ignored --nocapture

STEM_PROBE_AUDIO="/path/song.mp3" \
  cargo test --release --lib cancel_stops_inference -- --ignored --nocapture
```

`probe_real_model` checks reconstruction error (sum of stems vs. input) and
can also write the resulting stems to `STEM_PROBE_OUT`.

## Project layout

```
.
├── index.html                 app shell and controls
├── src/
│   ├── main.js                Tauri commands, drag/drop, progress, results
│   └── styles.css
├── scripts/
│   └── make_icon.py           generates the app icon with numpy + Pillow
├── src-tauri/
│   ├── Cargo.toml
│   ├── tauri.conf.json        window, bundle, icons, ad-hoc signing
│   ├── capabilities/          Tauri window permissions
│   ├── icons/                 generated icon set
│   ├── models/
│   │   ├── README.md          model format and download notes
│   │   └── htdemucs.onnx      model weights (not committed)
│   └── src/
│       ├── main.rs
│       ├── lib.rs             Tauri commands, state, model download
│       ├── separate.rs        ONNX session, chunking, crossfade
│       ├── audio.rs           decode, resample, WAV writer
│       └── sha256.rs
├── CONTRIBUTING.md
└── LICENSE
```

## Troubleshooting

**"The application 'Stem Splitter' can't be opened."**
Gatekeeper quarantine on a downloaded, non-notarized build. Follow
[Install](#install); the second launch and later ones work from Finder or Dock
without Terminal.

**"You need to install Rosetta"**
The build is x86_64. Install Rosetta 2 with
`softwareupdate --install-rosetta --agree-to-license`.

**Model download fails**
Check the network connection and retry. `curl` writes to
`~/Library/Application Support/com.stemsplitter.app/models/htdemucs.onnx.part`
and resumes partial downloads. You can also download the file manually; see
[`src-tauri/models/README.md`](src-tauri/models/README.md).

**Processing is slow**
Expected on CPU. Close other CPU-heavy apps; the model uses up to 6 threads.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md)
for what to include in a bug report and the checks to run before submitting a
change.

## License

[MIT](LICENSE). The bundled model and the Demucs architecture are from
[facebookresearch/demucs](https://github.com/facebookresearch/demucs) (MIT,
Meta Research); the ONNX export is hosted by
[smank](https://huggingface.co/smank/htdemucs-onnx). ONNX Runtime is
[MIT](https://github.com/microsoft/onnxruntime) licensed. Other dependencies
keep their respective licenses as listed in `src-tauri/Cargo.lock` and
`package-lock.json`.
