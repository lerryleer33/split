use std::fs::File;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub struct DecodedAudio {
    pub sample_rate: u32,
    /// interleaved f32 samples
    pub samples: Vec<f32>,
    pub channels: usize,
}

pub fn decode_file(path: &str) -> Result<DecodedAudio, String> {
    let src = File::open(path).map_err(|e| format!("Gagal membuka file: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(src), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
    {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Format audio tidak dikenali: {e}"))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or("Tidak ada track audio")?
        .clone();

    let track_id = track.id;
    let mut sample_rate = track.codec_params.sample_rate;
    let mut channels = track.codec_params.channels.map(|c| c.count());

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Codec tidak didukung: {e}"))?;

    let mut samples: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(symphonia::core::errors::Error::ResetRequired) => break,
            Err(e) => return Err(format!("Gagal membaca packet: {e}")),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = decoder
            .decode(&packet)
            .map_err(|e| format!("Gagal decode: {e}"))?;

        let spec = *decoded.spec();
        if sample_rate.is_none() {
            sample_rate = Some(spec.rate);
        }
        if channels.is_none() {
            channels = Some(spec.channels.count());
        }
        let mut buf = SampleBuffer::new(decoded.frames() as u64, spec);
        buf.copy_interleaved_ref(decoded);
        samples.extend_from_slice(buf.samples());
    }

    if samples.is_empty() {
        return Err("File audio kosong".into());
    }

    let sample_rate = sample_rate.ok_or("Sample rate audio tidak diketahui")?;
    let channels = channels.unwrap_or(2).max(1);
    if samples.len() % channels != 0 {
        // Buang sisa sampel yang tidak membentuk frame utuh.
        let keep = samples.len() - (samples.len() % channels);
        samples.truncate(keep);
    }

    Ok(DecodedAudio {
        sample_rate,
        samples,
        channels,
    })
}

/// Resample linear sederhana ke target sample rate.
pub fn resample(input: &[f32], from: u32, to: u32, channels: usize) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let frames = input.len() / channels.max(1);
    let out_frames = ((frames as f64) * (to as f64) / (from as f64)).round() as usize;
    let ratio = (frames as f64) / (out_frames as f64);
    let mut out = Vec::with_capacity(out_frames * channels);
    for i in 0..out_frames {
        let pos = i as f64 * ratio;
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(frames - 1);
        let frac = (pos - i0 as f64) as f32;
        for c in 0..channels {
            let a = input[i0 * channels + c];
            let b = input[i1 * channels + c];
            out.push(a + (b - a) * frac);
        }
    }
    out
}

pub fn write_wav(
    path: &str,
    interleaved: &[f32],
    channels: usize,
    sample_rate: u32,
) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: channels as u16,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| format!("Gagal membuat WAV: {e}"))?;
    for s in interleaved {
        writer
            .write_sample(*s)
            .map_err(|e| format!("Gagal menulis sample: {e}"))?;
    }
    writer
        .finalize()
        .map_err(|e| format!("Gagal finalize WAV: {e}"))?;
    Ok(())
}
