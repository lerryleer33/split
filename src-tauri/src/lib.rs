mod audio;
mod separate;
mod sha256;

use serde::Serialize;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

/// Sumber model htdemucs ONNX (4-stem, stereo, 44.1 kHz, STFT/iSTFT tertanam di graph).
const MODEL_URL: &str = "https://huggingface.co/smank/htdemucs-onnx/resolve/main/htdemucs.onnx";
const MODEL_SHA256: &str = "d2b401f322558cd57d67a752ed7be3fa55178a0626011eda8ac7bb74e17280c0";
const MODEL_SIZE: u64 = 304_321_552;
const MODEL_FILE: &str = "htdemucs.onnx";

#[derive(Clone, Serialize)]
struct Progress {
    percent: f64,
    stage: String,
}

#[derive(Serialize)]
struct StemOutput {
    stem: String,
    path: String,
}

#[derive(Default)]
struct AppState {
    running: AtomicBool,
    cancel: Mutex<Option<Arc<separate::CancelToken>>>,
}

/// Menjamin flag `running` selalu dilepas saat proses selesai, error, atau panic.
struct RunningGuard<'a>(&'a AtomicBool);
impl Drop for RunningGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

fn model_candidates(app: &AppHandle) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("STEM_MODEL") {
        if !p.trim().is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    if let Ok(dir) = app.path().app_data_dir() {
        out.push(dir.join("models").join(MODEL_FILE));
    }
    if let Ok(res) = app.path().resource_dir() {
        out.push(res.join("models").join(MODEL_FILE));
    }
    // saat dev / cargo run: src-tauri/models/htdemucs.onnx
    out.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join(MODEL_FILE),
    );
    out
}

fn find_model(app: &AppHandle) -> Option<PathBuf> {
    model_candidates(app).into_iter().find(|p| p.is_file())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("Gagal membuka file model: {e}"))?;
    let mut hasher = sha256::Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("Gagal membaca file model: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Unduh model ke direktori data aplikasi bila belum ada di mana pun.
/// Memakai `curl` bawaan macOS agar tidak menambah dependensi berat.
fn download_model(
    app: &AppHandle,
    cancel: &separate::CancelToken,
    emit: &dyn Fn(f64, &str),
) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Direktori data aplikasi tidak tersedia: {e}"))?
        .join("models");
    fs::create_dir_all(&dir).map_err(|e| format!("Gagal membuat folder model: {e}"))?;
    let dest = dir.join(MODEL_FILE);
    let tmp = dir.join(format!("{MODEL_FILE}.part"));

    for attempt in 0..2 {
        let resume = attempt == 0 && tmp.is_file();
        let mut cmd = Command::new("curl");
        cmd.args([
            "-L",
            "-f",
            "-sS",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "30",
        ]);
        if resume {
            cmd.args(["-C", "-"]);
        }
        cmd.arg("-o").arg(&tmp).arg(MODEL_URL);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Gagal menjalankan curl untuk mengunduh model: {e}"))?;

        loop {
            if cancel.is_cancelled() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&tmp);
                return Err("Dibatalkan.".into());
            }
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    let got = fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
                    let frac = (got as f64 / MODEL_SIZE as f64).clamp(0.0, 1.0);
                    emit(
                        frac * 100.0,
                        &format!(
                            "Mengunduh model htdemucs ({:.0} / {} MB)…",
                            got as f64 / 1e6,
                            MODEL_SIZE / 1_000_000
                        ),
                    );
                    std::thread::sleep(Duration::from_millis(400));
                }
                Err(e) => {
                    let _ = child.kill();
                    return Err(format!("Gagal memantau proses unduhan: {e}"));
                }
            }
        }

        let status = child
            .wait()
            .map_err(|e| format!("Proses unduhan gagal: {e}"))?;
        if !status.success() {
            let mut msg = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut msg);
            }
            let _ = fs::remove_file(&tmp);
            // Coba ulang sekali dari awal (mis. file parsial rusak).
            if attempt == 0 {
                continue;
            }
            return Err(format!(
                "Unduhan model gagal ({}). Periksa koneksi internet. {}",
                status,
                msg.trim()
            ));
        }

        let size = fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        if size != MODEL_SIZE {
            let _ = fs::remove_file(&tmp);
            if attempt == 0 {
                continue;
            }
            return Err(format!(
                "Ukuran model tidak sesuai ({} byte, seharusnya {} byte).",
                size, MODEL_SIZE
            ));
        }
        emit(100.0, "Memverifikasi model…");
        let hash = sha256_file(&tmp)?;
        if !hash.eq_ignore_ascii_case(MODEL_SHA256) {
            let _ = fs::remove_file(&tmp);
            return Err("Checksum model tidak cocok; unduhan dibatalkan.".into());
        }
        fs::rename(&tmp, &dest).map_err(|e| format!("Gagal menyimpan model: {e}"))?;
        return Ok(dest);
    }
    Err("Unduhan model gagal.".into())
}

fn ensure_model(
    app: &AppHandle,
    cancel: &separate::CancelToken,
    emit: &dyn Fn(f64, &str),
) -> Result<PathBuf, String> {
    if let Some(p) = find_model(app) {
        return Ok(p);
    }
    emit(0.0, "Model belum ada — mengunduh model htdemucs (±304 MB)…");
    let downloaded = download_model(app, cancel, emit)?;
    Ok(downloaded)
}

fn split_audio_blocking(
    app: &AppHandle,
    file_path: String,
    stems: Vec<String>,
    cancel: Arc<separate::CancelToken>,
) -> Result<Vec<StemOutput>, String> {
    let emit = |percent: f64, stage: &str| {
        let _ = app.emit(
            "progress",
            Progress {
                percent,
                stage: stage.to_string(),
            },
        );
    };

    if !Path::new(&file_path).is_file() {
        return Err(format!("File audio tidak ditemukan: {file_path}"));
    }
    let requested: Vec<&str> = separate::DEMUCS_STEMS
        .iter()
        .copied()
        .filter(|name| stems.iter().any(|s| s == name))
        .collect();
    if requested.is_empty() {
        return Err("Pilih minimal satu stem yang valid (vocals/drums/bass/other).".into());
    }

    // Fase 1: pastikan model tersedia (unduh bila perlu) — 0..10%
    let model = ensure_model(app, &cancel, &|frac, stage| emit(frac * 0.10, stage))?;
    if cancel.is_cancelled() {
        return Err("Dibatalkan.".into());
    }

    // Fase 2: decode + resample — 10..15%
    emit(10.0, "Membaca file audio…");
    let decoded = audio::decode_file(&file_path)?;
    emit(12.0, "Menyiapkan audio (resample ke 44.1 kHz)…");
    let stereo = separate::to_model_stereo(&decoded)?;
    drop(decoded);
    if cancel.is_cancelled() {
        return Err("Dibatalkan.".into());
    }
    let duration_secs = stereo[0].len() as f64 / separate::MODEL_SR as f64;
    if duration_secs < 0.2 {
        return Err("Audio terlalu pendek untuk diproses.".into());
    }

    // Fase 3: inferensi Demucs — 15..95%
    emit(15.0, "Memuat model & memisahkan stem…");
    let sep = separate::separate(&stereo, model.to_string_lossy().as_ref(), &cancel, |p| {
        emit(15.0 + p * 0.80, "Memisahkan stem…");
    })?;
    drop(stereo);
    if cancel.is_cancelled() {
        return Err("Dibatalkan.".into());
    }

    // Fase 4: tulis WAV — 95..100%
    emit(95.0, "Menulis WAV…");
    let input_path = Path::new(&file_path);
    let base = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let input_dir = input_path.parent().unwrap_or(Path::new("."));
    let fallback_dir = app
        .path()
        .app_data_dir()
        .map(|d| d.join("outputs"))
        .unwrap_or_else(|_| std::env::temp_dir());
    let dir_name = format!("{base}_stems");
    let candidates = [input_dir.join(&dir_name), fallback_dir.join(&dir_name)];

    let sr = sep.sample_rate as usize;
    let mut outputs = Vec::new();
    let mut last_err: Option<String> = None;
    let mut chosen_dir: Option<PathBuf> = None;
    for dir in &candidates {
        if let Err(e) = fs::create_dir_all(dir) {
            last_err = Some(format!(
                "Gagal membuat folder output {}: {e}",
                dir.display()
            ));
            continue;
        }
        let mut written: Vec<StemOutput> = Vec::new();
        let mut ok = true;
        for (idx, name) in separate::DEMUCS_STEMS.iter().enumerate() {
            if !requested.contains(name) {
                continue;
            }
            let st = &sep.stems[idx];
            let frames = st[0].len().min(st[1].len());
            let mut interleaved = Vec::with_capacity(frames * 2);
            for i in 0..frames {
                interleaved.push(st[0][i].clamp(-1.0, 1.0));
                interleaved.push(st[1][i].clamp(-1.0, 1.0));
            }
            let out_path = dir.join(format!("{base}_{name}.wav"));
            match audio::write_wav(
                out_path.to_string_lossy().as_ref(),
                &interleaved,
                2,
                sr as u32,
            ) {
                Ok(()) => written.push(StemOutput {
                    stem: name.to_string(),
                    path: out_path.to_string_lossy().to_string(),
                }),
                Err(e) => {
                    last_err = Some(format!("Gagal menulis {}: {e}", out_path.display()));
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            outputs = written;
            chosen_dir = Some(dir.clone());
            break;
        }
    }
    if chosen_dir.is_none() {
        return Err(last_err.unwrap_or_else(|| "Gagal menulis file output.".into()));
    }

    emit(100.0, "Selesai.");
    Ok(outputs)
}

#[tauri::command]
async fn split_audio(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
    file_path: String,
    stems: Vec<String>,
) -> Result<Vec<StemOutput>, String> {
    if state
        .running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err(
            "Masih ada proses pemisahan yang berjalan. Tunggu selesai atau batalkan dulu.".into(),
        );
    }
    let _guard = RunningGuard(&state.running);

    let cancel = Arc::new(separate::CancelToken::new());
    {
        let mut slot = state
            .cancel
            .lock()
            .map_err(|_| "State terkunci".to_string())?;
        *slot = Some(cancel.clone());
    }

    // Command sync yang panic bisa meng-abort seluruh app; jalankan di thread lain.
    let result = tauri::async_runtime::spawn_blocking(move || {
        split_audio_blocking(&app, file_path, stems, cancel)
    })
    .await
    .map_err(|e| format!("Worker gagal: {e}"))?;

    if let Ok(mut slot) = state.cancel.lock() {
        *slot = None;
    }
    result
}

#[derive(Serialize)]
struct ModelStatus {
    available: bool,
    path: Option<String>,
    error: Option<String>,
}

/// Cek apakah model sudah ada di disk (tanpa mengunduh).
#[tauri::command]
fn model_status(app: AppHandle) -> ModelStatus {
    match find_model(&app) {
        Some(p) => ModelStatus {
            available: true,
            path: Some(p.to_string_lossy().to_string()),
            error: None,
        },
        None => ModelStatus {
            available: false,
            path: None,
            error: None,
        },
    }
}

#[tauri::command]
fn cancel_split(state: tauri::State<'_, AppState>) -> bool {
    if let Ok(slot) = state.cancel.lock() {
        if let Some(token) = slot.as_ref() {
            token.cancel();
            return true;
        }
    }
    false
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(AppState::default())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![
            split_audio,
            cancel_split,
            model_status
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "butuh src-tauri/models/htdemucs.onnx"]
    fn model_checksum_matches() {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join(MODEL_FILE);
        assert!(p.is_file(), "model tidak ada di {}", p.display());
        assert_eq!(fs::metadata(&p).unwrap().len(), MODEL_SIZE);
        assert_eq!(sha256_file(&p).unwrap(), MODEL_SHA256);
    }
}
