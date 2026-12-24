use crate::audio;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::run_options::RunOptions;
use ort::session::Session;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const MODEL_SR: u32 = 44100;
/// Urutan output stem model Demucs.
pub const DEMUCS_STEMS: [&str; 4] = ["drums", "bass", "other", "vocals"];

/// Panjang segmen yang dipakai saat training htdemucs: 7.8 dtk = 343980 sampel.
/// (habis dibagi 4, sesuai syarat arsitektur Demucs yang melakukan downsampling 4x)
const SEGMENT_SECONDS: f32 = 7.8;
/// Porsi tumpang-tindih antar segmen (default Demucs: 25%).
const OVERLAP_FRACTION: f32 = 0.25;

pub type Stereo = [Vec<f32>; 2];
/// output[stem_index] = stereo f32
pub type Stems = Vec<Stereo>;

pub struct Separated {
    pub stems: Stems,
    pub sample_rate: u32,
}

/// Token pembatalan yang bisa dipakai dari command lain (mis. tombol "Batal").
/// `cancel()` menghentikan inferensi ONNX yang sedang berjalan dan membuat
/// loop pemrosesan berhenti di batas segmen berikutnya.
pub struct CancelToken {
    cancelled: AtomicBool,
    run_options: Mutex<Option<Arc<RunOptions>>>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            run_options: Mutex::new(None),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Ok(guard) = self.run_options.lock() {
            if let Some(opts) = guard.as_ref() {
                let _ = opts.terminate();
            }
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

fn cancelled_err() -> String {
    "Dibatalkan.".to_string()
}

/// Hitung titik awal tiap segmen.
/// Segmen normal berjarak `step = seg_len - overlap`; segmen terakhir digeser
/// mundur agar berakhir tepat di akhir audio (tanpa zero-padding di ekor).
fn chunk_starts(n: usize, seg_len: usize, step: usize) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    if n <= seg_len {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut s = 0usize;
    while s + seg_len < n {
        starts.push(s);
        s += step;
    }
    let last = n - seg_len;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

pub fn separate(
    stereo: &Stereo,
    model_path: &str,
    cancel: &CancelToken,
    mut on_progress: impl FnMut(f64),
) -> Result<Separated, String> {
    let sr = MODEL_SR as usize;
    let n = stereo[0].len();
    if stereo[1].len() != n {
        return Err("Panjang kanal L/R tidak sama".into());
    }
    if n == 0 {
        return Err("Audio kosong".into());
    }
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }

    // ONNX Runtime paling efisien di sekitar jumlah core fisik; lebih dari itu
    // (hyper-threading) justru melambat karena model sudah memakai SIMD penuh.
    let threads = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(4)
        .clamp(1, 6);
    let mut session = Session::builder()
        .map_err(|e| format!("Gagal membuat session ONNX: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("Gagal set optimization level: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("Gagal set jumlah thread: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| format!("Gagal memuat model ONNX ({model_path}): {e}"))?;

    let input_name = session
        .inputs
        .first()
        .map(|i| i.name.clone())
        .ok_or("Model ONNX tidak memiliki input")?;

    let seg_len = (((SEGMENT_SECONDS * sr as f32) as usize) / 4) * 4;
    let overlap = ((seg_len as f32 * OVERLAP_FRACTION) as usize).max(1);
    let step = seg_len - overlap;

    let starts = chunk_starts(n, seg_len, step);
    let ends: Vec<usize> = starts.iter().map(|&s| (s + seg_len).min(n)).collect();
    let total_chunks = starts.len();

    let run_options = Arc::new(RunOptions::new().map_err(|e| format!("RunOptions gagal: {e}"))?);
    if let Ok(mut guard) = cancel.run_options.lock() {
        *guard = Some(run_options.clone());
    }

    let mut acc: Vec<[Vec<f32>; 2]> = (0..DEMUCS_STEMS.len())
        .map(|_| [vec![0.0f32; n], vec![0.0f32; n]])
        .collect();
    let mut weight: Vec<f32> = vec![0.0; n];

    for (k, &start) in starts.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(cancelled_err());
        }
        let end = ends[k];
        let take = end - start;

        // Panjang area fade-in (tumpang tindih dengan segmen sebelumnya) dan
        // fade-out (tumpang tindih dengan segmen berikutnya).
        let fade_in = if k == 0 {
            0
        } else {
            ends[k - 1].saturating_sub(start).min(take)
        };
        let fade_out = if k + 1 < total_chunks {
            end.saturating_sub(starts[k + 1]).min(take)
        } else {
            0
        };

        // Susun input [1, 2, seg_len]; sisa ruang diisi nol (hanya mungkin terjadi
        // bila audio lebih pendek dari satu segmen).
        let mut input = vec![0.0f32; 2 * seg_len];
        for c in 0..2 {
            input[c * seg_len..c * seg_len + take].copy_from_slice(&stereo[c][start..end]);
        }

        let input_tensor = ort::value::Tensor::from_array(([1usize, 2usize, seg_len], input))
            .map_err(|e| format!("Tensor input gagal dibuat: {e}"))?;
        let outputs = match session.run_with_options(
            ort::inputs![input_name.as_str() => &input_tensor],
            &run_options,
        ) {
            Ok(o) => o,
            Err(e) => {
                if cancel.is_cancelled() {
                    return Err(cancelled_err());
                }
                return Err(format!("Inferensi gagal pada segmen {}: {e}", k + 1));
            }
        };
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Output model tidak valid: {e}"))?;
        // shape seharusnya [1, 4, 2, out_len]
        let dims: &[i64] = shape;
        if dims.len() != 4 {
            return Err(format!("Bentuk output model tidak didukung: {dims:?}"));
        }
        let n_stems = dims[1].max(0) as usize;
        let n_ch = dims[2].max(0) as usize;
        let out_len = dims[3].max(0) as usize;
        if n_stems != DEMUCS_STEMS.len() || n_ch != 2 {
            return Err(format!(
                "Output model harus [1, 4, 2, N], didapat {dims:?} (apakah model ini model 4-stem stereo?)"
            ));
        }
        if out_len < take {
            return Err(format!(
                "Output model lebih pendek dari input ({out_len} < {take})"
            ));
        }
        if data.len() < n_stems * n_ch * out_len {
            return Err("Data output model tidak lengkap".into());
        }

        // Crossfade: bobot = fade-in * fade-out; jumlah bobot di area tumpang
        // tindih selalu ~1 sehingga rekonstruksi mulus.
        let inv_in = if fade_in > 0 {
            1.0 / fade_in as f32
        } else {
            0.0
        };
        let inv_out = if fade_out > 0 {
            1.0 / fade_out as f32
        } else {
            0.0
        };
        let out_fade_start = take - fade_out;
        for i in 0..take {
            let mut w = 1.0f32;
            if fade_in > 0 && i < fade_in {
                w *= i as f32 * inv_in;
            }
            if fade_out > 0 && i >= out_fade_start {
                let t = i - out_fade_start;
                w *= (fade_out - t) as f32 * inv_out;
            }
            if w == 0.0 {
                continue;
            }
            weight[start + i] += w;
            let dst = start + i;
            for s in 0..n_stems {
                for c in 0..n_ch {
                    let src = ((s * n_ch + c) * out_len) + i;
                    acc[s][c][dst] += data[src] * w;
                }
            }
        }

        on_progress(((k + 1) as f64) / (total_chunks as f64) * 100.0);
    }

    if let Ok(mut guard) = cancel.run_options.lock() {
        *guard = None;
    }
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }

    // Normalisasi bobot. Titik dengan bobot ~0 hanya mungkin terjadi pada
    // kasus ekstrem (audio sangat pendek); biarkan nol agar tidak ada NaN.
    let mut stems: Stems = Vec::with_capacity(DEMUCS_STEMS.len());
    for s in 0..DEMUCS_STEMS.len() {
        let mut st: Stereo = [vec![0.0; n], vec![0.0; n]];
        for c in 0..2 {
            for i in 0..n {
                let w = weight[i];
                st[c][i] = if w > 1e-6 { acc[s][c][i] / w } else { 0.0 };
            }
        }
        stems.push(st);
    }

    on_progress(100.0);
    Ok(Separated {
        stems,
        sample_rate: MODEL_SR,
    })
}

/// Pecah audio interleaved menjadi stereo, resample ke 44.1 kHz bila perlu.
pub fn to_model_stereo(decoded: &audio::DecodedAudio) -> Result<Stereo, String> {
    let resampled = audio::resample(
        &decoded.samples,
        decoded.sample_rate,
        MODEL_SR,
        decoded.channels,
    );
    let ch = decoded.channels.max(1);
    let frames = resampled.len() / ch;
    let mut l = Vec::with_capacity(frames);
    let mut r = Vec::with_capacity(frames);
    if decoded.channels == 1 {
        for i in 0..frames {
            let s = resampled[i];
            l.push(s);
            r.push(s);
        }
    } else {
        for i in 0..frames {
            l.push(resampled[i * ch]);
            r.push(resampled[i * ch + 1]);
        }
    }
    Ok([l, r])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn chunk_starts_cover_audio_without_tiny_tail() {
        let seg = 100;
        let ov = 25;
        let step = seg - ov;
        for n in [1usize, 50, 100, 101, 175, 176, 200, 250, 251, 1000, 1013] {
            let starts = chunk_starts(n, seg, step);
            let ends: Vec<usize> = starts.iter().map(|&s| (s + seg).min(n)).collect();
            assert_eq!(*starts.first().unwrap(), 0, "n={n}");
            assert_eq!(*ends.last().unwrap(), n, "n={n}");
            for w in starts.windows(2) {
                assert!(w[1] > w[0], "n={n} starts={starts:?}");
            }
            for k in 0..starts.len() {
                assert!(starts[k] < n, "n={n}");
                assert!(ends[k] - starts[k] >= 1, "n={n}");
                if k > 0 {
                    let fade_in = ends[k - 1]
                        .saturating_sub(starts[k])
                        .min(ends[k] - starts[k]);
                    assert!(fade_in > 0, "n={n} k={k} starts={starts:?} ends={ends:?}");
                }
            }
        }
    }

    #[test]
    #[ignore = "butuh model ONNX; jalankan manual dengan STEM_PROBE_AUDIO=<file>"]
    fn probe_real_model() {
        let audio_path = std::env::var("STEM_PROBE_AUDIO").expect("STEM_PROBE_AUDIO");
        let secs: f64 = std::env::var("STEM_PROBE_SECONDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12.0);
        let model = std::env::var("STEM_MODEL").unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("models")
                .join("htdemucs.onnx")
                .to_string_lossy()
                .to_string()
        });
        let t0 = std::time::Instant::now();
        let decoded = audio::decode_file(&audio_path).expect("decode");
        eprintln!(
            "decode: sr={} ch={} frames={} ({:.2}s audio) in {:.2}s",
            decoded.sample_rate,
            decoded.channels,
            decoded.samples.len() / decoded.channels.max(1),
            decoded.samples.len() as f64
                / decoded.channels.max(1) as f64
                / decoded.sample_rate as f64,
            t0.elapsed().as_secs_f64()
        );
        let mut stereo = to_model_stereo(&decoded).expect("stereo");
        let full_len = stereo[0].len();
        let want = if secs <= 0.0 {
            full_len
        } else {
            ((secs * MODEL_SR as f64) as usize).min(full_len)
        };
        stereo[0].truncate(want);
        stereo[1].truncate(want);

        let t1 = std::time::Instant::now();
        let cancel = CancelToken::new();
        let sep = separate(&stereo, &model, &cancel, |p| {
            if (p as i32) % 25 == 0 {
                eprintln!("progress {:.0}%", p);
            }
        })
        .expect("separate");
        let elapsed = t1.elapsed().as_secs_f64();
        eprintln!(
            "separate: {:.2}s audio in {:.2}s (x{:.1} realtime)",
            want as f64 / MODEL_SR as f64,
            elapsed,
            (want as f64 / MODEL_SR as f64) / elapsed
        );

        let mut max_err = 0.0f32;
        let mut rms_in = 0.0f64;
        let mut rms_sum = 0.0f64;
        let mut stem_energy = vec![0.0f64; DEMUCS_STEMS.len()];
        for c in 0..2 {
            let mut sum = vec![0.0f32; want];
            for s in 0..DEMUCS_STEMS.len() {
                for i in 0..want {
                    let v = sep.stems[s][c][i];
                    assert!(v.is_finite(), "non-finite output at stem {s} ch {c} i {i}");
                    sum[i] += v;
                    stem_energy[s] += (v as f64) * (v as f64);
                }
            }
            for i in 0..want {
                let e = (sum[i] - stereo[c][i]).abs();
                if e > max_err {
                    max_err = e;
                }
                rms_in += (stereo[c][i] as f64).powi(2);
                rms_sum += (sum[i] as f64).powi(2);
            }
        }
        let mut err_energy = 0.0f64;
        for c in 0..2 {
            let mut sum = vec![0.0f32; want];
            for s in 0..DEMUCS_STEMS.len() {
                for i in 0..want {
                    sum[i] += sep.stems[s][c][i];
                }
            }
            for i in 0..want {
                err_energy += ((sum[i] - stereo[c][i]) as f64).powi(2);
            }
        }
        let rms_err = err_energy / rms_in.max(1e-12);
        eprintln!(
            "reconstruction: rms_in={:.4} rms_sum={:.4} rel_rms_err={:.4} max_abs_err={:.4}",
            (rms_in / (2 * want) as f64).sqrt(),
            (rms_sum / (2 * want) as f64).sqrt(),
            rms_err.sqrt(),
            max_err
        );
        for (s, name) in DEMUCS_STEMS.iter().enumerate() {
            eprintln!(
                "  {name}: rms={:.4}",
                (stem_energy[s] / (2 * want) as f64).sqrt()
            );
        }
        assert!(
            rms_err.sqrt() < 0.15,
            "rekonstruksi terlalu buruk: {:.3}",
            rms_err.sqrt()
        );

        if let Ok(out_dir) = std::env::var("STEM_PROBE_OUT") {
            let out_dir = PathBuf::from(out_dir);
            std::fs::create_dir_all(&out_dir).expect("mkdir out");
            for (s, name) in DEMUCS_STEMS.iter().enumerate() {
                let mut interleaved = Vec::with_capacity(want * 2);
                for i in 0..want {
                    interleaved.push(sep.stems[s][0][i].clamp(-1.0, 1.0));
                    interleaved.push(sep.stems[s][1][i].clamp(-1.0, 1.0));
                }
                let p = out_dir.join(format!("probe_{name}.wav"));
                audio::write_wav(p.to_string_lossy().as_ref(), &interleaved, 2, MODEL_SR)
                    .expect("write wav");
                let reader = hound::WavReader::open(&p).expect("buka wav");
                let spec = reader.spec();
                assert_eq!(spec.channels, 2);
                assert_eq!(spec.sample_rate, MODEL_SR);
                assert_eq!(reader.len() as usize, want * 2);
                eprintln!("  wrote {} ({} samples)", p.display(), reader.len());
            }
        }
    }

    #[test]
    #[ignore = "butuh model ONNX; jalankan manual dengan STEM_PROBE_AUDIO=<file>"]
    fn cancel_stops_inference() {
        let audio_path = std::env::var("STEM_PROBE_AUDIO").expect("STEM_PROBE_AUDIO");
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("htdemucs.onnx")
            .to_string_lossy()
            .to_string();
        let decoded = audio::decode_file(&audio_path).expect("decode");
        let mut stereo = to_model_stereo(&decoded).expect("stereo");
        let want = (40.0 * MODEL_SR as f64) as usize;
        stereo[0].truncate(want);
        stereo[1].truncate(want);

        let token = Arc::new(CancelToken::new());
        let token2 = token.clone();
        let model2 = model.clone();
        let handle = std::thread::spawn(move || {
            let t = std::time::Instant::now();
            let res = separate(&stereo, &model2, &token2, |_| {});
            (res.err(), t.elapsed().as_secs_f64())
        });
        std::thread::sleep(std::time::Duration::from_millis(2000));
        let tc = std::time::Instant::now();
        token.cancel();
        let (err, elapsed) = handle.join().expect("join");
        eprintln!(
            "cancel: err={err:?} total_elapsed={elapsed:.2}s since_cancel={:.2}s",
            tc.elapsed().as_secs_f64()
        );
        assert_eq!(err.as_deref(), Some("Dibatalkan."));
        assert!(tc.elapsed().as_secs_f64() < 5.0, "pembatalan terlalu lama");
    }

    #[test]
    fn decode_and_resample_smoke() {
        let out = audio::resample(&[0.0, 1.0, 0.0, -1.0], 2, 4, 1);
        assert_eq!(out.len(), 8);
        assert!(out[0].abs() < 1e-6);
    }
}
