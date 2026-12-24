# Stem Splitter

Aplikasi desktop (Tauri 2 + Rust) untuk memisahkan lagu menjadi 4 stem —
**vocals, drums, bass, other** — sepenuhnya lokal di komputer, memakai model
[htdemucs](https://github.com/facebookresearch/demucs) yang diekspor ke ONNX
lewat [ONNX Runtime](https://onnxruntime.ai/).

## Menjalankan

Butuh Node.js 20+ dan Rust (stable).

```bash
npm install
npm run tauri dev      # mode pengembangan
npm run tauri build    # build .app + .dmg (release)
```

Atau tanpa CLI Tauri:

```bash
npm run build
cd src-tauri && cargo build --release
./target/release/stem-splitter
```

## Installer

```bash
npm run tauri build
```

Menghasilkan:

- `src-tauri/target/release/bundle/dmg/Stem Splitter_0.1.0_x64.dmg` — installer (tarik app ke Applications)
- `src-tauri/target/release/bundle/macos/Stem Splitter.app` — aplikasi siap pakai (model sudah dibundel)

Build ditandatangani ad-hoc (`bundle.macOS.signingIdentity: "-"`), belum
notarized. Jika DMG diunduh/pindah ke Mac lain (browser, AirDrop, chat), macOS
memberi atribut karantina dan menolak app dengan dialog
`The application "Stem Splitter" can't be opened.` — terutama di macOS 26
Tahoe, di mana klik kanan → Open sudah tidak bisa dipakai.

Salin dulu app ke `/Applications`, lalu pilih salah satu:

1. Terminal:
   ```bash
   xattr -dr com.apple.quarantine "/Applications/Stem Splitter.app"
   open "/Applications/Stem Splitter.app"
   ```
   Kalau masih ditolak, re-sign ad-hoc di Mac tujuan lalu buka lagi:
   ```bash
   codesign --force --deep --sign - "/Applications/Stem Splitter.app"
   xattr -cr "/Applications/Stem Splitter.app"
   ```
2. Klik **OK** pada dialog, buka **System Settings → Privacy & Security**,
   gulir ke bagian **Security**, klik **Open Anyway** untuk Stem Splitter, lalu
   masukkan password.

Build ini x86_64. Di Mac Apple Silicon app berjalan lewat Rosetta 2; jika belum
terpasang: `softwareupdate --install-rosetta --agree-to-license`.

## Ikon

Ikon dibuat secara programatik oleh `scripts/make_icon.py` (numpy + Pillow):
squircle ala macOS (body 824/1024, sudut superellipse, margin transparan,
bayangan lembut, gradient biru-violet, empat gelombang stem berwarna dengan glow).

```bash
/usr/local/bin/python3 scripts/make_icon.py src-tauri/app-icon.png
npx tauri icon src-tauri/app-icon.png   # regenerasi icons/ (icns, ico, png, android, ios)
```

## Model

Saat pertama kali menekan **Proses**, jika model belum ada aplikasi mengunduh
`htdemucs.onnx` (±304 MB) dari Hugging Face ke
`~/Library/Application Support/com.stemsplitter.app/models/`, menampilkan
progres, lalu memverifikasi SHA-256. Untuk memakai model lain yang kompatibel
(input `mix [1,2,N]` → output `sources [1,4,2,N]`, urutan `drums, bass, other,
vocals`), set `STEM_MODEL=/path/model.onnx`. Detail ada di
[`src-tauri/models/README.md`](src-tauri/models/README.md).

## Cara kerja

1. File audio (mp3/wav/flac/ogg/m4a/aac) di-decode dengan Symphonia lalu
   di-resample ke 44.1 kHz stereo.
2. Audio dipotong per 7.8 detik (343.980 sampel) dengan overlap 25%.
   Segmen terakhir digeser agar berakhir tepat di ujung lagu.
3. Tiap segmen diinferensi oleh model ONNX (satu session, multi-thread).
   Hasil tiap stem dijumlahkan dengan bobot crossfade linear yang berjumlah 1
   di area tumpang tindih, lalu dinormalisasi.
4. Stem ditulis sebagai WAV float 32-bit 44.1 kHz stereo ke
   `<folder lagu>/<nama>_stems/<nama>_<stem>.wav`.
   Jika folder lagu tidak bisa ditulis, output jatuh ke
   `~/Library/Application Support/com.stemsplitter.app/outputs/<nama>_stems/`.

Pemrosesan berjalan di thread terpisah sehingga UI tetap responsif, progres
dikirim per segmen, dan tombol **Batal** menghentikan inferensi ONNX yang
sedang berjalan. Hanya satu proses yang boleh berjalan pada satu waktu.

## Catatan performa

Inferensi berjalan di CPU (ONNX Runtime, 6 thread). Di Mac Intel 6-core
kecepatannya sekitar 0,5–0,8× realtime, jadi lagu 4 menit butuh sekitar
5–8 menit. Ini normal untuk Demucs di CPU.

## Tes

```bash
cd src-tauri
cargo test --lib                                   # unit test (sha256, chunking, resample)
STEM_PROBE_AUDIO="/path/lagu.mp3" cargo test --release --lib probe_real_model -- --ignored --nocapture
STEM_PROBE_AUDIO="/path/lagu.mp3" cargo test --release --lib cancel_stops_inference -- --ignored --nocapture
cargo test --release --lib model_checksum_matches -- --ignored --nocapture
```
