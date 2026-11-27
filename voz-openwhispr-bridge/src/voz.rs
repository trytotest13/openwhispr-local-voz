use anyhow::{anyhow, bail, Context, Result};
use half::f16;
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize, Clone)]
pub struct VozConfig {
    pub sample_rate: usize,
    pub hop_length: usize,
    pub n_samples: usize,
    pub n_rows: usize,
    #[allow(dead_code)]
    pub n_mels: usize,
    pub n_fft: usize,
    pub preemph: f32,
    pub n_padded_samples: usize,
    pub valid_frames: usize,
    pub enc_frames: usize,
    pub joint_hidden: usize,
    pub pred_hidden: usize,
    pub pred_layers: usize,
    pub vocab_size: usize,
    pub blank_idx: usize,
    pub durations: Vec<usize>,
    pub decode_width: usize,
    pub decode_lanes: usize,
}

pub struct VozModel {
    pub config: VozConfig,
    mel: Session,
    encoder: Session,
    decoder: Session,
    embedding: Vec<f32>,
    vocab: Vec<String>,
}

fn load_session(env: &Environment, path: &Path, threads: usize) -> Result<Session> {
    let mut builder = Session::builder(env)
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?;
    builder
        .commit_from_file(path)
        .map_err(|e| anyhow!("Failed to load {}: {e}", path.display()))
}

impl VozModel {
    pub fn load(env: &Environment, model_dir: &Path, num_threads: usize) -> Result<Self> {
        let meta_path = model_dir.join("meta.json");
        let meta_str = fs::read_to_string(&meta_path)
            .with_context(|| format!("Failed to read {}", meta_path.display()))?;
        let config: VozConfig = serde_json::from_str(&meta_str)
            .with_context(|| format!("Failed to parse {}", meta_path.display()))?;

        let vocab_path = model_dir.join("vocab.json");
        let vocab_str = fs::read_to_string(&vocab_path)
            .with_context(|| format!("Failed to read {}", vocab_path.display()))?;
        let vocab: Vec<String> = serde_json::from_str(&vocab_str)
            .with_context(|| format!("Failed to parse {}", vocab_path.display()))?;

        let emb_path = model_dir.join("embedding.f16");
        let emb_bytes = fs::read(&emb_path)
            .with_context(|| format!("Failed to read {}", emb_path.display()))?;
        if emb_bytes.len() % 2 != 0 {
            bail!("embedding.f16 has odd byte length: {}", emb_bytes.len());
        }
        let embedding: Vec<f32> = emb_bytes
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();

        let threads = num_threads.max(1);
        let mel = load_session(env, &model_dir.join("mel.onnx"), threads)?;
        let encoder = load_session(env, &model_dir.join("encoder.onnx"), threads)?;
        let decoder = load_session(env, &model_dir.join("decoder.onnx"), threads)?;

        Ok(Self {
            config,
            mel,
            encoder,
            decoder,
            embedding,
            vocab,
        })
    }

    pub fn transcribe(&mut self, samples: &[f32], sample_rate: u32) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }

        let resampled: Vec<f32>;
        let pcm: &[f32] = if sample_rate as usize != self.config.sample_rate {
            resampled = resample_linear(samples, sample_rate as usize, self.config.sample_rate);
            &resampled
        } else {
            samples
        };

        let mut all_tokens: Vec<usize> = Vec::new();
        let mut offset = 0;
        while offset < pcm.len() {
            let end = (offset + self.config.n_samples).min(pcm.len());
            let window = &pcm[offset..end];
            let tokens = self.transcribe_window(window)?;
            all_tokens.extend(tokens);
            offset = end;
        }

        Ok(self.decode_tokens(&all_tokens))
    }

    fn transcribe_window(&mut self, window: &[f32]) -> Result<Vec<usize>> {
        let c = &self.config;
        let hop = c.hop_length;
        let n_rows = c.n_rows;

        // 1. Frame PCM into rows [1, hop_length, 1, n_rows]
        let mut rows = vec![0.0f32; hop * n_rows];
        let pad = c.n_fft / 2;
        let total = c.n_padded_samples.min(n_rows * hop);
        let n = c.n_samples;
        let last = if window.len() == n {
            *window.last().unwrap_or(&0.0)
        } else {
            0.0
        };
        for i in pad..total {
            let k = i - pad;
            let value = if k < n {
                if k < window.len() { window[k] } else { 0.0 }
            } else if last == 0.0 {
                0.0
            } else {
                c.preemph.powi((k - n + 1) as i32) * last
            };
            if value != 0.0 {
                rows[(i % hop) * n_rows + (i / hop)] = value;
            }
        }

        // 2. mel_mask [1, 1, 1, valid_frames]
        let mel_valid = (window.len() / hop + 1).clamp(1, c.valid_frames);
        let mut mel_mask = vec![0.0f32; c.valid_frames];
        mel_mask[..mel_valid].fill(1.0);

        // 3. key_bias [1, enc_frames, 1, 1]
        let samples_per_frame = hop * 8;
        let attended = ((window.len() + samples_per_frame - 1) / samples_per_frame).clamp(1, c.enc_frames);
        let mut key_bias = vec![0.0f32; c.enc_frames];
        key_bias[attended..c.enc_frames].fill(-40000.0);

        // 4. Run mel.onnx
        let rows_t = Tensor::from_array(([1usize, hop, 1, n_rows], rows)).map_err(|e| anyhow!("{e}"))?;
        let mel_mask_t = Tensor::from_array(([1usize, 1, 1, c.valid_frames], mel_mask)).map_err(|e| anyhow!("{e}"))?;
        let mel_outputs = self.mel.run(ort::inputs![rows_t, mel_mask_t]).map_err(|e| anyhow!("{e}"))?;
        let (mel_shape, mel_data) = mel_outputs[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        let mel_shape_usize: [usize; 4] = [
            mel_shape[0] as usize,
            mel_shape[1] as usize,
            mel_shape[2] as usize,
            mel_shape[3] as usize,
        ];
        let mel_vec = mel_data.to_vec();
        drop(mel_outputs);

        // 5. Run encoder.onnx
        let mel_in_t = Tensor::from_array((mel_shape_usize, mel_vec)).map_err(|e| anyhow!("{e}"))?;
        let key_bias_t = Tensor::from_array(([1usize, c.enc_frames, 1, 1], key_bias)).map_err(|e| anyhow!("{e}"))?;
        let enc_outputs = self.encoder.run(ort::inputs![mel_in_t, key_bias_t]).map_err(|e| anyhow!("{e}"))?;
        let (_, enc_data) = enc_outputs[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        let enc_vec = enc_data.to_vec();
        drop(enc_outputs);

        // 6. Greedy TDT decode (decoder.onnx has static batch = decode_lanes; we use lane 0)
        let valid_enc = ((mel_valid + 7) / 8).min(c.enc_frames);
        let hidden = c.pred_layers * c.pred_hidden;
        let width = c.decode_width;
        let lanes = c.decode_lanes.max(1);

        let mut h_in = vec![0.0f32; lanes * hidden];
        let mut c_in = vec![0.0f32; lanes * hidden];
        let mut label = c.blank_idx;
        let mut position = 0usize;
        let mut emitted = 0usize;
        let mut tokens: Vec<usize> = Vec::new();

        while position < valid_enc {
            let mut embed = vec![0.0f32; lanes * c.pred_hidden];
            let emb_offset = label * c.pred_hidden;
            embed[..c.pred_hidden].copy_from_slice(&self.embedding[emb_offset..emb_offset + c.pred_hidden]);

            let mut enc_step = vec![0.0f32; lanes * c.joint_hidden * width];
            for w in 0..width {
                let frame_idx = (position + w).min(c.enc_frames - 1);
                for ch in 0..c.joint_hidden {
                    enc_step[ch * width + w] = enc_vec[ch * c.enc_frames + frame_idx];
                }
            }

            let dec_out = self.decoder.run(ort::inputs![
                Tensor::from_array(([lanes, c.pred_hidden, 1, 1], embed)).map_err(|e| anyhow!("{e}"))?,
                Tensor::from_array(([lanes, hidden, 1, 1], h_in.clone())).map_err(|e| anyhow!("{e}"))?,
                Tensor::from_array(([lanes, hidden, 1, 1], c_in.clone())).map_err(|e| anyhow!("{e}"))?,
                Tensor::from_array(([lanes, c.joint_hidden, 1, width], enc_step)).map_err(|e| anyhow!("{e}"))?,
            ]).map_err(|e| anyhow!("{e}"))?;

            let (_, logits) = dec_out[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
            let (_, h_next) = dec_out[1].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
            let (_, c_next) = dec_out[2].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;

            let mut did_emit = false;
            for offset in 0..width {
                if position + offset >= valid_enc {
                    break;
                }
                let mut best = 0usize;
                let mut best_val = logits[offset];
                for k in 1..=c.vocab_size {
                    let val = logits[k * width + offset];
                    if val > best_val {
                        best_val = val;
                        best = k;
                    }
                }

                let mut best_dur_idx = 0usize;
                let mut best_dur_val = logits[(c.vocab_size + 1) * width + offset];
                for k in 1..c.durations.len() {
                    let val = logits[(c.vocab_size + 1 + k) * width + offset];
                    if val > best_dur_val {
                        best_dur_val = val;
                        best_dur_idx = k;
                    }
                }
                let duration = c.durations[best_dur_idx];

                if best != c.blank_idx {
                    tokens.push(best);
                    h_in[..hidden].copy_from_slice(&h_next[..hidden]);
                    c_in[..hidden].copy_from_slice(&c_next[..hidden]);
                    label = best;
                    emitted += 1;
                    let mut step = duration;
                    if step == 0 && emitted >= 10 {
                        step = 1;
                        emitted = 0;
                    }
                    position += offset + step;
                    did_emit = true;
                    break;
                }
            }

            if !did_emit {
                position += width;
                emitted = 0;
            }
        }

        Ok(tokens)
    }

    fn decode_tokens(&self, tokens: &[usize]) -> String {
        let mut out = String::new();
        for &tok in tokens {
            if let Some(piece) = self.vocab.get(tok) {
                if piece.starts_with('<') && piece.ends_with('>') {
                    continue;
                }
                out.push_str(&piece.replace('\u{2581}', " "));
            }
        }
        out.trim().to_string()
    }
}

fn resample_linear(samples: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let out_len = ((samples.len() as f64 / ratio).round() as usize).max(1);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let at = i as f64 * ratio;
        let low = at.floor() as usize;
        let high = (low + 1).min(samples.len() - 1);
        let frac = (at - low as f64) as f32;
        out.push(samples[low] + (samples[high] - samples[low]) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_voz_inference() {
        let env = ort::init().with_name("test").build().unwrap();
        let dir = dirs::home_dir().unwrap().join(".cache/openwhispr/voz-models/onnx-fp16");
        let mut model = VozModel::load(&env, &dir, 4).unwrap();
        let wav_bytes = fs::read("test_speech.wav").unwrap();
        let samples: Vec<f32> = wav_bytes[44..]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
            .collect();
        let text = model.transcribe(&samples, 16000).unwrap();
        println!("TRANSCRIPT: {:?}", text);
        assert!(!text.is_empty(), "Expected non-empty transcript");
    }
}
