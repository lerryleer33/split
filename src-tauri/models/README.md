# Model ONNX

Model default: **htdemucs** (Demucs v4, 4 stem) yang sudah diekspor ke ONNX dengan
STFT/iSTFT tertanam di dalam graph (tanpa tipe data complex).

- Sumber: <https://huggingface.co/smank/htdemucs-onnx> (`htdemucs.onnx`, 304.321.552 byte)
- SHA-256: `d2b401f322558cd57d67a752ed7be3fa55178a0626011eda8ac7bb74e17280c0`
- Input: `mix` `[1, 2, N]` f32 (stereo, 44.1 kHz), `N` dinamis
- Output: `sources` `[1, 4, 2, N]` f32, urutan stem `drums, bass, other, vocals`

Aplikasi memakai segmen 7.8 detik (343.980 sampel, sesuai konfigurasi training
htdemucs, habis dibagi 4) dengan overlap 25% + crossfade linear.

## Pencarian model (berurutan)

1. Environment variable `STEM_MODEL=/path/ke/model.onnx`
2. `<app data>/models/htdemucs.onnx`
   (`~/Library/Application Support/com.stemsplitter.app/models/htdemucs.onnx`)
3. `<resource bundle>/models/htdemucs.onnx` (saat aplikasi di-bundle)
4. `src-tauri/models/htdemucs.onnx` (saat dev / `cargo run`)

Jika model belum ada di semua lokasi tersebut, aplikasi **mengunduh otomatis**
dari URL di atas ke lokasi (2), menampilkan progres di UI, dan memverifikasi
SHA-256 sebelum dipakai. Unduhan bisa dibatalkan dengan tombol Batal.

## Unduh manual

```bash
curl -L -o src-tauri/models/htdemucs.onnx \
  https://huggingface.co/smank/htdemucs-onnx/resolve/main/htdemucs.onnx
shasum -a 256 src-tauri/models/htdemucs.onnx
```

Di-bundle lewat `bundle.resources` di `tauri.conf.json` (`models/*`), jadi
`npm run tauri build` akan menyertakan model ke dalam aplikasi.
