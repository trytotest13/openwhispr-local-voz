mod voz;

use anyhow::{anyhow, bail, Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;
use voz::VozModel;

struct CliArgs {
    port: u16,
    num_threads: usize,
    model_type: Option<String>,
    encoder_path: Option<PathBuf>,
    check_only: bool,
    raw_args: Vec<String>,
}

fn parse_args() -> CliArgs {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut port = 6006u16;
    let mut num_threads = 4usize;
    let mut model_type = None;
    let mut encoder_path = None;
    let mut check_only = false;

    for arg in &raw_args {
        if let Some(v) = arg.strip_prefix("--port=") {
            if let Ok(p) = v.parse() {
                port = p;
            }
        } else if let Some(v) = arg.strip_prefix("--num-threads=") {
            if let Ok(t) = v.parse() {
                num_threads = t;
            }
        } else if let Some(v) = arg.strip_prefix("--model-type=") {
            model_type = Some(v.to_string());
        } else if let Some(v) = arg.strip_prefix("--encoder=") {
            encoder_path = Some(PathBuf::from(v));
        } else if arg == "--check" {
            check_only = true;
        }
    }

    CliArgs {
        port,
        num_threads,
        model_type,
        encoder_path,
        check_only,
        raw_args,
    }
}

fn has_voz_files(dir: &Path) -> bool {
    dir.join("mel.onnx").is_file()
        && dir.join("encoder.onnx").is_file()
        && dir.join("decoder.onnx").is_file()
        && dir.join("embedding.f16").is_file()
        && dir.join("vocab.json").is_file()
        && dir.join("meta.json").is_file()
}

fn find_voz_model_dir(encoder_hint: Option<&Path>) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = env::var("VOZ_MODEL_DIR") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(enc) = encoder_hint {
        if let Some(parent) = enc.parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("voz-models").join("onnx-fp16"));
            candidates.push(exe_dir.join("onnx-fp16"));
        }
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".cache").join("openwhispr").join("voz-models").join("onnx-fp16"));
        candidates.push(home.join(".cache").join("voz").join("onnx-fp16"));
    }
    if let Some(local) = dirs::data_local_dir() {
        candidates.push(local.join("voz").join("onnx-fp16"));
    }
    if let Some(roaming) = dirs::config_dir() {
        candidates.push(roaming.join("open-whispr").join("voz-models").join("onnx-fp16"));
    }

    candidates.into_iter().find(|d| has_voz_files(d))
}

fn find_onnxrt_dll() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = env::var("ORT_DYLIB_PATH") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("ow-onnxrt.dll"));
            candidates.push(exe_dir.join("onnxruntime.dll"));
        }
    }
    candidates.push(PathBuf::from(r"C:\Program Files\OpenWhispr\resources\bin\ow-onnxrt.dll"));
    if let Some(local) = dirs::data_local_dir() {
        candidates.push(local.join("Programs").join("OpenWhispr").join("resources").join("bin").join("ow-onnxrt.dll"));
    }

    candidates.into_iter().find(|p| p.is_file())
}

fn try_fallback_orig(raw_args: &[String]) -> Option<i32> {
    let exe = env::current_exe().ok()?;
    let orig = exe.parent()?.join("sherpa-onnx-ws-win32-x64.orig.exe");
    if !orig.is_file() {
        return None;
    }
    let status = Command::new(orig)
        .args(raw_args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .ok()?;
    Some(status.code().unwrap_or(1))
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = parse_args();

    // If OpenWhispr requested a non-transducer model (e.g. cohere-transcribe), delegate to original binary if present.
    if matches!(args.model_type.as_deref(), Some(t) if t != "nemo_transducer") {
        if let Some(code) = try_fallback_orig(&args.raw_args) {
            std::process::exit(code);
        }
    }

    let voz_dir = match find_voz_model_dir(args.encoder_path.as_deref()) {
        Some(dir) => dir,
        None => {
            if !args.check_only {
                if let Some(code) = try_fallback_orig(&args.raw_args) {
                    std::process::exit(code);
                }
            }
            bail!("Could not locate desert-ant-labs/voz onnx-fp16 model directory");
        }
    };

    let ort_env = ort::init()
        .with_name("voz-openwhispr-bridge")
        .build()
        .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;

    let model = VozModel::load(&ort_env, &voz_dir, args.num_threads)?;

    if args.check_only {
        println!("OK: model={}", voz_dir.display());
        return Ok(());
    }

    let model = Arc::new(Mutex::new(model));
    let addr = format!("127.0.0.1:{}", args.port);
    let listener = TcpListener::bind(&addr)
        .await
        .with_context(|| format!("Failed to bind {addr}"))?;

    // OpenWhispr waits for "Listening on:" on stderr before connecting.
    eprintln!("Listening on: {addr}");

    loop {
        let (stream, _) = listener.accept().await?;
        let model = Arc::clone(&model);
        tokio::spawn(async move {
            let mut ws = match accept_async(stream).await {
                Ok(ws) => ws,
                Err(_) => return,
            };

            while let Some(msg) = ws.next().await {
                match msg {
                    Ok(Message::Binary(buf)) => {
                        if buf.len() < 8 {
                            let _ = ws.send(Message::Text(json!({"text": ""}).to_string().into())).await;
                            continue;
                        }
                        let sample_rate = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u32;
                        let num_bytes = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
                        let audio_end = (8 + num_bytes).min(buf.len());
                        let samples: Vec<f32> = buf[8..audio_end]
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();

                        let text = {
                            let mut guard = model.lock().await;
                            match guard.transcribe(&samples, sample_rate) {
                                Ok(t) => t,
                                Err(e) => {
                                    eprintln!("voz transcribe error: {e:#}");
                                    String::new()
                                }
                            }
                        };

                        let payload = json!({ "text": text }).to_string();
                        if ws.send(Message::Text(payload.into())).await.is_err() {
                            break;
                        }
                    }
                    Ok(Message::Text(t)) if t.trim() == "Done" => {
                        let _ = ws.close(None).await;
                        break;
                    }
                    Ok(Message::Close(_)) | Err(_) => break,
                    _ => {}
                }
            }
        });
    }
}
