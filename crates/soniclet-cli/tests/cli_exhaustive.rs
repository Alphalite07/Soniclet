//! Exhaustive cross-platform subprocess integration tests for the compiled `soniclet-cli` binary.
//!
//! Exercises `--help`, `--version`, `presets`, `verify --json -`, `inspect`, `metrics --json -`,
//! `spice-batch`, ALL 25+ detector modes (including low-SR 2 kHz `sperm_ipi`), export formats
//! (CSV, Raven TSV, Audacity, JSON, Tethys XML, SQLite, TPWS1.mat), `--tf` calibration, paths
//! with spaces + non-existent parent dirs, and zero-panic fault injection.

use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_soniclet-cli")
}

fn make_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "soniclet_cli_exhaustive_{}_{}_{}",
        label,
        std::process::id(),
        seq
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn write_pcm16_wav(path: &Path, sr: u32, channels: u16, samples_interleaved: &[f64]) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).expect("create wav parent dir");
    }
    let data_bytes = (samples_interleaved.len() * 2) as u32;
    let byte_rate = sr * channels as u32 * 2;
    let block_align = channels * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples_interleaved {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        wav.extend_from_slice(&q.to_le_bytes());
    }
    std::fs::write(path, wav).expect("write synthetic wav");
}

fn run_cli(cwd: &Path, args: &[&str]) -> Output {
    Command::new(cli_bin())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn soniclet-cli")
}

fn assert_no_panic(tag: &str, out: &Output) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("panicked at") && !stderr.contains("RUST_BACKTRACE"),
        "{tag}: soniclet-cli panicked! stderr={stderr}"
    );
}

fn synth_rich_bioacoustic_wav(sr: u32, dur_sec: f64) -> Vec<f64> {
    let n = (sr as f64 * dur_sec).round() as usize;
    let mut sig = vec![0.0_f64; n];
    let mut seed = 0x51A7_2027u64;
    for s in &mut sig {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s = (((seed >> 33) as f64 / u32::MAX as f64) - 0.5) * 0.004;
    }
    // Whistle chirp 4..9 kHz at 0.2..0.7 s (kept well below clipping when combined with clicks)
    if sr >= 24_000 {
        for (i, s) in sig.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            if (0.20..=0.70).contains(&t) {
                let u = t - 0.20;
                *s += 0.22 * (TAU * (4_000.0 * u + 5_000.0 * u * u)).sin();
            }
        }
    }
    // Broadband echolocation clicks at 25 kHz (when SR >= 96 kHz, unclipped peak ~0.67)
    if sr >= 96_000 {
        for k in 0..8usize {
            let c = ((0.15 + k as f64 * 0.10) * sr as f64).round() as isize;
            for d in -40..=40 {
                let idx = c + d;
                if idx >= 0 && (idx as usize) < n {
                    let dt = d as f64 / sr as f64;
                    let env = (-0.5 * (dt / 55e-6).powi(2)).exp();
                    sig[idx as usize] += 0.45 * env * (TAU * 25_000.0 * dt).cos();
                }
            }
        }
    }
    sig
}

#[test]
fn cli_help_version_presets_and_verify_json_stdout_purity() {
    let dir = make_temp_dir("help_verify");

    let out_help = run_cli(&dir, &["--help"]);
    assert!(out_help.status.success());
    assert_no_panic("--help", &out_help);
    let help_txt = String::from_utf8_lossy(&out_help.stdout);
    assert!(
        help_txt.contains("soniclet-cli"),
        "Expected soniclet-cli name in --help, got: {help_txt}"
    );

    let out_ver = run_cli(&dir, &["--version"]);
    assert!(out_ver.status.success());
    assert_no_panic("--version", &out_ver);
    let ver_txt = String::from_utf8_lossy(&out_ver.stdout);
    assert!(
        ver_txt.contains("soniclet-cli") && ver_txt.contains("1.0.0"),
        "Expected `soniclet-cli 1.0.0`, got: {ver_txt}"
    );

    let out_presets = run_cli(&dir, &["presets", "--json"]);
    assert!(out_presets.status.success());
    assert_no_panic("presets --json", &out_presets);
    let presets_val: serde_json::Value =
        serde_json::from_slice(&out_presets.stdout).expect("presets --json valid JSON");
    assert!(presets_val.is_array() && !presets_val.as_array().unwrap().is_empty());

    let out_verify = run_cli(&dir, &["verify", "--json", "-"]);
    assert!(
        out_verify.status.success(),
        "verify --json - failed: {}",
        String::from_utf8_lossy(&out_verify.stderr)
    );
    assert_no_panic("verify --json -", &out_verify);
    assert!(
        !dir.join("-").exists(),
        "verify --json - must NOT create literal '-' file in CWD"
    );
    let verify_val: serde_json::Value =
        serde_json::from_slice(&out_verify.stdout).expect("verify --json - must be pure JSON");
    assert_eq!(verify_val["all_passed"].as_bool(), Some(true));
    assert_eq!(verify_val["total_count"].as_u64(), Some(20));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_all_25_detector_modes_and_low_sr_sperm_ipi() {
    let dir = make_temp_dir("all_25_modes");
    let wav96 = dir.join("rich_96k.wav");
    write_pcm16_wav(&wav96, 96_000, 1, &synth_rich_bioacoustic_wav(96_000, 1.2));

    let wav2k = dir.join("baleen_2k.wav");
    let sig2k: Vec<f64> = (0..4_000)
        .map(|i| 0.3 * (TAU * 120.0 * i as f64 / 2_000.0).sin())
        .collect();
    write_pcm16_wav(&wav2k, 2_000, 1, &sig2k);

    let wav96_str = wav96.to_string_lossy().to_string();
    let wav2k_str = wav2k.to_string_lossy().to_string();

    let modes = [
        "bled",
        "spice",
        "click_classifier",
        "beaked",
        "nbhf",
        "click_template",
        "cti",
        "chinese_whispers",
        "whistle",
        "rocca",
        "gpl",
        "airgun",
        "fin_whale",
        "ship",
        "fish_chorus",
        "sperm_ipi",
        "right_whale",
        "xcorr",
        "xcorr_blue_bcall",
        "xcorr_fish",
        "bearing",
        "beamformer",
        "reef_snap",
        "vad",
        "nonlinear_nlp",
    ];

    for mode in modes {
        let out = run_cli(&dir, &["detect", &wav96_str, "--mode", mode, "--json", "-"]);
        assert_no_panic(mode, &out);
        assert!(
            out.status.success(),
            "detect --mode {mode} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "detect --mode {mode} --json - stdout was not valid JSON ({e}): {}",
                String::from_utf8_lossy(&out.stdout)
            )
        });
        assert!(
            val["detections"].is_array(),
            "{mode}: missing detections array"
        );
    }

    // Also verify --shrimp-veto flag runs cleanly with SPICE
    let out_veto = run_cli(
        &dir,
        &[
            "detect",
            &wav96_str,
            "--mode",
            "spice",
            "--shrimp-veto",
            "--json",
            "-",
        ],
    );
    assert_no_panic("spice --shrimp-veto", &out_veto);
    assert!(out_veto.status.success());
    let _: serde_json::Value =
        serde_json::from_slice(&out_veto.stdout).expect("spice --shrimp-veto valid JSON");

    // Low-SR 2 kHz regression check: sperm_ipi and spice must exit 0 with valid JSON (0 panics)
    for mode in ["sperm_ipi", "spice", "click_classifier"] {
        let out = run_cli(&dir, &["detect", &wav2k_str, "--mode", mode, "--json", "-"]);
        assert_no_panic(&format!("2khz-{mode}"), &out);
        assert!(
            out.status.success(),
            "2 kHz detect --mode {mode} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let val: serde_json::Value = serde_json::from_slice(&out.stdout).expect("2 kHz valid JSON");
        assert_eq!(val["detections_count"].as_u64(), Some(0));
    }

    assert!(
        !dir.join("-").exists(),
        "detect --json - must NOT create literal '-' file"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_metrics_spice_batch_exports_spaces_and_nested_dirs() {
    let dir = make_temp_dir("exports_spaces");
    let wav = dir.join("audio with spaces.wav");
    write_pcm16_wav(&wav, 96_000, 1, &synth_rich_bioacoustic_wav(96_000, 1.2));
    let tf = dir.join("cal table.tf");
    std::fs::write(&tf, "10.0 -170.0\n10000.0 -170.0\n48000.0 -170.0\n").expect("write tf");

    let wav_str = wav.to_string_lossy().to_string();
    let tf_str = tf.to_string_lossy().to_string();

    // 1. metrics --json - stdout purity
    let out_m = run_cli(&dir, &["metrics", &wav_str, "--tf", &tf_str, "--json", "-"]);
    assert_no_panic("metrics --json -", &out_m);
    assert!(
        out_m.status.success(),
        "metrics --json - failed: {}",
        String::from_utf8_lossy(&out_m.stderr)
    );
    let m_val: serde_json::Value =
        serde_json::from_slice(&out_m.stdout).expect("metrics --json - must emit pure JSON");
    assert!(m_val["metrics"]["spl_rms_db"].is_f64());
    assert!(!dir.join("-").exists(), "metrics --json - wrote '-' file!");

    // 2. spice-batch --json - stdout purity + TPWS1.mat in nested dir with spaces
    let tpws_path = dir
        .join("my export dir")
        .join("nested mat")
        .join("TPWS1.mat");
    let tpws_str = tpws_path.to_string_lossy().to_string();
    let out_sb = run_cli(
        &dir,
        &[
            "spice-batch",
            &wav_str,
            "--snr",
            "12",
            "--save-tpws",
            &tpws_str,
            "--json",
            "-",
        ],
    );
    assert_no_panic("spice-batch", &out_sb);
    assert!(
        out_sb.status.success(),
        "spice-batch failed: {}",
        String::from_utf8_lossy(&out_sb.stderr)
    );
    let sb_val: serde_json::Value =
        serde_json::from_slice(&out_sb.stdout).expect("spice-batch --json - must emit pure JSON");
    assert!(sb_val["click_count"].as_u64().unwrap_or(0) >= 4);
    assert!(tpws_path.exists() && std::fs::metadata(&tpws_path).unwrap().len() > 128);
    assert!(
        !dir.join("-").exists(),
        "spice-batch --json - wrote '-' file!"
    );

    // 3. detect with --tf and ALL archival exports into nested non-existent dir with spaces
    let out_dir = dir.join("export dir with spaces").join("sub folder");
    let csv_p = out_dir.join("dets.csv").to_string_lossy().to_string();
    let raven_p = out_dir.join("dets.txt").to_string_lossy().to_string();
    let aud_p = out_dir.join("dets_aud.txt").to_string_lossy().to_string();
    let json_p = out_dir.join("dets.json").to_string_lossy().to_string();
    let tethys_p = out_dir.join("dets.xml").to_string_lossy().to_string();
    let db_p = out_dir.join("dets.sqlite").to_string_lossy().to_string();

    let out_d = run_cli(
        &dir,
        &[
            "detect",
            &wav_str,
            "--mode",
            "spice",
            "--tf",
            &tf_str,
            "--csv",
            &csv_p,
            "--raven",
            &raven_p,
            "--audacity",
            &aud_p,
            "--json",
            &json_p,
            "--tethys",
            &tethys_p,
            "--db",
            &db_p,
        ],
    );
    assert_no_panic("detect multi-export", &out_d);
    assert!(
        out_d.status.success(),
        "detect multi-export failed: {}",
        String::from_utf8_lossy(&out_d.stderr)
    );
    for p in [&csv_p, &raven_p, &aud_p, &json_p, &tethys_p, &db_p] {
        assert!(
            Path::new(p).exists() && std::fs::metadata(p).unwrap().len() > 0,
            "Expected non-empty export file at {p}"
        );
    }
    let tethys_txt = std::fs::read_to_string(&tethys_p).expect("read tethys xml");
    assert!(tethys_txt.contains("Detections"));
    let json_txt = std::fs::read_to_string(&json_p).expect("read dets json");
    let _: serde_json::Value = serde_json::from_str(&json_txt).expect("valid dets json");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_fault_injection_zero_panics() {
    let dir = make_temp_dir("faults");

    let empty = dir.join("empty.wav");
    std::fs::write(&empty, b"").unwrap();
    let garbage = dir.join("garbage.wav");
    std::fs::write(&garbage, b"NOT_AN_AUDIO_FILE_0123456789_RANDOM_BYTES").unwrap();
    let trunc = dir.join("trunc.wav");
    std::fs::write(&trunc, b"RIFF\x24\x00\x00\x00WAVEfmt ").unwrap();

    // Bogus huge WAV data_size = 0xFFFF_FFFF on 76-byte file (must clamp safely, 0 panic/OOM)
    let bogus_wav = dir.join("bogus_huge.wav");
    let mut bwav = Vec::new();
    bwav.extend_from_slice(b"RIFF");
    bwav.extend_from_slice(&68u32.to_le_bytes());
    bwav.extend_from_slice(b"WAVEfmt ");
    bwav.extend_from_slice(&16u32.to_le_bytes());
    bwav.extend_from_slice(&1u16.to_le_bytes());
    bwav.extend_from_slice(&1u16.to_le_bytes());
    bwav.extend_from_slice(&16_000u32.to_le_bytes());
    bwav.extend_from_slice(&32_000u32.to_le_bytes());
    bwav.extend_from_slice(&2u16.to_le_bytes());
    bwav.extend_from_slice(&16u16.to_le_bytes());
    bwav.extend_from_slice(b"data");
    bwav.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    bwav.extend_from_slice(&[0u8; 32]);
    std::fs::write(&bogus_wav, &bwav).unwrap();

    // Bogus XFLAC huge metadata block length (15 MB declared in 16 bytes)
    let bogus_xflac = dir.join("bogus_xflac.flac");
    std::fs::write(&bogus_xflac, b"fLaC\x82\xF0\x00\x00riffharp").unwrap();

    // Valid small WAV for invalid-flag checks
    let valid_wav = dir.join("valid.wav");
    write_pcm16_wav(&valid_wav, 16_000, 1, &vec![0.01; 16_000]);

    let missing_s = dir.join("does_not_exist.wav").to_string_lossy().to_string();
    let empty_s = empty.to_string_lossy().to_string();
    let garbage_s = garbage.to_string_lossy().to_string();
    let trunc_s = trunc.to_string_lossy().to_string();
    let bogus_wav_s = bogus_wav.to_string_lossy().to_string();
    let bogus_xflac_s = bogus_xflac.to_string_lossy().to_string();
    let valid_s = valid_wav.to_string_lossy().to_string();

    let must_fail_cases: &[(&str, &[&str])] = &[
        ("missing file", &["inspect", &missing_s]),
        ("empty file", &["detect", &empty_s, "--mode", "bled"]),
        ("garbage file", &["detect", &garbage_s, "--mode", "bled"]),
        ("truncated wav", &["detect", &trunc_s, "--mode", "bled"]),
        ("bogus xflac", &["inspect", &bogus_xflac_s]),
        (
            "out-of-range channel",
            &["detect", &valid_s, "--mode", "bled", "--channel", "99"],
        ),
        (
            "inverted band",
            &[
                "detect",
                &valid_s,
                "--mode",
                "bled",
                "--low-hz",
                "5000",
                "--high-hz",
                "1000",
            ],
        ),
        (
            "inverted time",
            &[
                "detect",
                &valid_s,
                "--mode",
                "bled",
                "--start-sec",
                "2.0",
                "--end-sec",
                "1.0",
            ],
        ),
        (
            "zero max-sec",
            &["detect", &valid_s, "--mode", "bled", "--max-sec", "0"],
        ),
        (
            "unknown mode",
            &["detect", &valid_s, "--mode", "nonexistent_detector"],
        ),
    ];

    for (tag, args) in must_fail_cases {
        let out = run_cli(&dir, args);
        assert_no_panic(tag, &out);
        assert!(
            !out.status.success(),
            "{tag}: expected non-zero exit code, got success (stdout={})",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // Bogus huge data_size WAV should recover cleanly (clamped to 16 frames) without panicking or OOMing
    let out_bogus = run_cli(
        &dir,
        &["detect", &bogus_wav_s, "--mode", "bled", "--json", "-"],
    );
    assert_no_panic("bogus huge wav", &out_bogus);

    let _ = std::fs::remove_dir_all(&dir);
}
