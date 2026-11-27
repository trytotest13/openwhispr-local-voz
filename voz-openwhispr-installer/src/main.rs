use anyhow::{bail, Context, Result};
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

const BRIDGE_BYTES: &[u8] =
    include_bytes!("../../voz-openwhispr-bridge/target/release/sherpa-onnx-ws-win32-x64.exe");

const VOZ_FILES: &[&str] = &[
    "meta.json",
    "vocab.json",
    "embedding.f16",
    "mel.onnx",
    "decoder.onnx",
    "encoder.onnx",
    "encoder.weights",
];

const HF_BASE_URL: &str = "https://huggingface.co/desert-ant-labs/voz/resolve/main/onnx-fp16";

fn find_openwhispr_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(p) = env::var("OPENWHISPR_DIR") {
        candidates.push(PathBuf::from(p));
    }
    candidates.push(PathBuf::from(r"C:\Program Files\OpenWhispr"));
    if let Some(local) = dirs::data_local_dir() {
        candidates.push(local.join("Programs").join("OpenWhispr"));
    }
    candidates.into_iter().find(|d| {
        d.join("OpenWhispr.exe").is_file()
            && d.join("resources").join("app.asar").is_file()
            && d.join("resources").join("bin").is_dir()
    })
}

fn has_all_voz_files(dir: &Path) -> bool {
    VOZ_FILES
        .iter()
        .all(|f| fs::metadata(dir.join(f)).map(|m| m.len() > 0).unwrap_or(false))
}

fn find_existing_voz_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(p) = env::var("VOZ_MODEL_DIR") {
        candidates.push(PathBuf::from(p));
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
    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("voz-models").join("onnx-fp16"));
            candidates.push(exe_dir.join("onnx-fp16"));
        }
    }
    candidates.into_iter().find(|d| has_all_voz_files(d))
}

fn default_voz_dir() -> Result<PathBuf> {
    let home = dirs::home_dir().context("Could not determine user home directory")?;
    Ok(home.join(".cache").join("openwhispr").join("voz-models").join("onnx-fp16"))
}

fn download_voz_model(dest: &Path) -> Result<()> {
    fs::create_dir_all(dest)
        .with_context(|| format!("Failed to create {}", dest.display()))?;

    let agent = ureq::Agent::new_with_defaults();
    for file in VOZ_FILES {
        let out_path = dest.join(file);
        if fs::metadata(&out_path).map(|m| m.len() > 0).unwrap_or(false) {
            println!("  [ok] {file} (already present)");
            continue;
        }
        let url = format!("{HF_BASE_URL}/{file}");
        println!("  [downloading] {file}...");
        let mut resp = agent
            .get(&url)
            .call()
            .with_context(|| format!("Failed to fetch {url}"))?;
        let tmp_path = dest.join(format!("{file}.part"));
        {
            let mut reader = resp.body_mut().as_reader();
            let mut out = fs::File::create(&tmp_path)
                .with_context(|| format!("Failed to create {}", tmp_path.display()))?;
            io::copy(&mut reader, &mut out)
                .with_context(|| format!("Failed while downloading {file}"))?;
        }
        fs::rename(&tmp_path, &out_path)
            .with_context(|| format!("Failed to finalize {}", out_path.display()))?;
    }
    Ok(())
}

fn connect_bridge(openwhispr_dir: &Path) -> Result<()> {
    let bin_dir = openwhispr_dir.join("resources").join("bin");
    let target_exe = bin_dir.join("sherpa-onnx-ws-win32-x64.exe");
    let backup_exe = bin_dir.join("sherpa-onnx-ws-win32-x64.orig.exe");

    let _ = Command::new("taskkill")
        .args(["/F", "/IM", "OpenWhispr.exe", "/IM", "sherpa-onnx-ws-win32-x64.exe"])
        .output();

    if target_exe.is_file() && !backup_exe.is_file() {
        fs::rename(&target_exe, &backup_exe).with_context(|| {
            format!(
                "Failed to back up {} (try running as Administrator)",
                target_exe.display()
            )
        })?;
        println!("  [ok] Backed up original binary to {}", backup_exe.display());
    }

    fs::write(&target_exe, BRIDGE_BYTES).with_context(|| {
        format!(
            "Failed to write {} (try running as Administrator)",
            target_exe.display()
        )
    })?;
    println!("  [ok] Installed Voz bridge to {}", target_exe.display());

    let check = Command::new(&target_exe)
        .arg("--check")
        .output()
        .context("Failed to execute installed bridge --check")?;
    if !check.status.success() {
        bail!(
            "Bridge verification failed: {}",
            String::from_utf8_lossy(&check.stderr)
        );
    }
    println!(
        "  [ok] Verified: {}",
        String::from_utf8_lossy(&check.stdout).trim()
    );
    Ok(())
}

fn main() -> Result<()> {
    let dry_run = env::args().any(|a| a == "--dry-run" || a == "--check");

    println!("[1/3] Checking OpenWhispr installation...");
    let openwhispr_dir = find_openwhispr_dir()
        .context("OpenWhispr not found. Install OpenWhispr or set OPENWHISPR_DIR.")?;
    println!("  [ok] Found OpenWhispr at {}", openwhispr_dir.display());

    println!("[2/3] Locating desert-ant-labs/voz model...");
    let voz_dir = match find_existing_voz_dir() {
        Some(dir) => {
            println!("  [ok] Found existing voz model at {}", dir.display());
            dir
        }
        None => {
            let dest = default_voz_dir()?;
            if dry_run {
                println!("  [missing] Would download voz model to {}", dest.display());
                dest
            } else {
                println!("  [missing] Downloading voz model to {}...", dest.display());
                download_voz_model(&dest)?;
                dest
            }
        }
    };

    println!("[3/3] Connecting bridge to OpenWhispr...");
    if dry_run {
        println!(
            "  [dry-run] Ready to connect {} <-> {}",
            openwhispr_dir.display(),
            voz_dir.display()
        );
        return Ok(());
    }

    connect_bridge(&openwhispr_dir)?;
    println!("Done! Launch OpenWhispr and select Parakeet TDT 0.6B to use desert-ant-labs/voz.");
    Ok(())
}
