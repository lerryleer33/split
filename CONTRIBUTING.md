# Contributing

Bug reports and pull requests are welcome.

## Reporting a bug

Please include:

- macOS version and whether the Mac is Intel or Apple Silicon
- how the app was installed (DMG, release archive, or local build)
- steps to reproduce, expected result, and actual result
- any error text shown in the app, plus the output of `codesign -dv --verbose=4 "/Applications/Stem Splitter.app"` when the problem is launch related

Do not attach the model file or a full build directory to issues.

## Pull requests

- Keep changes focused and describe what problem they solve.
- Run the checks below before opening a PR.
- Leave generated files (`dist/`, `src-tauri/target/`, `src-tauri/gen/`, icon
  exports) and model weights out of commits; they are covered by `.gitignore`.
- If a change affects the model format, download behavior, or output layout,
  update `README.md` and `src-tauri/models/README.md` in the same PR.

Checks:

```bash
# Rust unit tests
cd src-tauri
cargo fmt --check
cargo test --lib

# Frontend build
cd ..
npm run build
```

Real-model tests are optional and require `src-tauri/models/htdemucs.onnx`:

```bash
cd src-tauri
STEM_PROBE_AUDIO="/path/song.mp3" \
  cargo test --release --lib probe_real_model -- --ignored --nocapture
```

By contributing, you agree that your changes are licensed under the MIT
License in this repository.
