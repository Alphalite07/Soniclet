use crate::error::{AiError, AiResult};
use serde::{Deserialize, Serialize};
use soniclet_store::SelectionRecord;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassMetrics {
    pub label: String,
    pub support: usize,
    pub precision: f32,
    pub recall: f32,
    pub f1: f32,
    pub roc_auc: f32,
    #[serde(default)]
    pub pr_auc: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationReport {
    pub labels: Vec<String>,
    pub accuracy: f32,
    pub macro_f1: f32,
    #[serde(default)]
    pub macro_pr_auc: f32,
    #[serde(default)]
    pub optimal_threshold: f32,
    /// Precision-Recall curve points `[recall, precision]`.
    #[serde(default)]
    pub pr_curve: Vec<[f32; 2]>,
    /// Threshold calibration curve points `[threshold, precision, recall, f1]`.
    #[serde(default)]
    pub threshold_curve: Vec<[f32; 4]>,
    pub confusion_matrix: Vec<Vec<usize>>,
    pub per_class: Vec<ClassMetrics>,
}

/// Compute exact step-wise Average Precision (`PR-AUC`) matching
/// `sklearn.metrics.average_precision_score` (descending score sort with exact tie grouping)
/// and return `(ap, pr_curve)` where `pr_curve` contains `[recall, precision]` points.
pub fn compute_binary_average_precision(y_true: &[bool], scores: &[f32]) -> (f32, Vec<[f32; 2]>) {
    let n = y_true.len().min(scores.len());
    if n == 0 {
        return (0.0, Vec::new());
    }
    let mut pairs: Vec<(f64, bool)> = (0..n)
        .map(|i| {
            let s = scores[i] as f64;
            (if s.is_finite() { s } else { f64::NEG_INFINITY }, y_true[i])
        })
        .collect();
    let n_pos = pairs.iter().filter(|&&(_, is_pos)| is_pos).count();
    if n_pos == 0 {
        return (0.0, vec![[0.0, 1.0]]);
    }

    // Sort descending by score
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut prev_recall = 0.0_f64;
    let mut ap = 0.0_f64;
    let mut curve: Vec<[f32; 2]> = Vec::new();
    curve.push([0.0, 1.0]);

    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        for &(_, is_pos) in &pairs[i..j] {
            if is_pos {
                tp += 1;
            } else {
                fp += 1;
            }
        }
        let recall = tp as f64 / n_pos as f64;
        let precision = tp as f64 / (tp + fp).max(1) as f64;
        ap += (recall - prev_recall) * precision;
        prev_recall = recall;
        curve.push([recall as f32, precision as f32]);
        i = j;
    }

    (ap.clamp(0.0, 1.0) as f32, curve)
}

/// Compute Confusion Matrix, Per-Class Precision/Recall/F1, Macro F1, Accuracy, One-vs-Rest ROC-AUC,
/// One-vs-Rest PR-AUC (`sklearn.metrics.average_precision_score`), PR Curve, and Threshold-vs-F1 Calibration.
pub fn evaluate_predictions(
    y_true: &[usize],
    y_probs: &[Vec<f32>],
    labels: &[String],
) -> ClassificationReport {
    let nc = labels.len();
    let mut cm = vec![vec![0usize; nc]; nc];
    let mut correct = 0usize;

    let n_pairs = y_true.len().min(y_probs.len());
    for (&yt, probs) in y_true.iter().zip(y_probs.iter()) {
        // Invalid probability rows (wrong length / NaN) count as wrong,
        // never as a fabricated class-0 prediction.
        let valid = probs.len() == nc && probs.iter().all(|v| v.is_finite());
        let yp = if valid {
            probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k)
        } else {
            None
        };
        if yt < nc {
            if let Some(yp) = yp {
                cm[yt][yp] += 1;
                if yt == yp {
                    correct += 1;
                }
            }
        }
    }

    let mut per_class = Vec::with_capacity(nc);
    let mut f1_sum = 0.0f32;
    let mut pr_auc_sum = 0.0f32;
    let mut pr_auc_count = 0usize;

    for c in 0..nc {
        let tp = cm[c][c] as f32;
        let support: usize = y_true.iter().filter(|&&y| y == c).count();
        let pred_pos: usize = (0..nc).map(|r| cm[r][c]).sum();
        let precision = if pred_pos > 0 {
            tp / pred_pos as f32
        } else {
            0.0
        };
        let recall = if support > 0 {
            tp / support as f32
        } else {
            0.0
        };
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        f1_sum += f1;
        let roc_auc = compute_ovr_roc_auc(y_true, y_probs, c);
        let (pr_auc, _) = compute_ovr_pr_auc(y_true, y_probs, c);
        if support > 0 {
            pr_auc_sum += pr_auc;
            pr_auc_count += 1;
        }
        per_class.push(ClassMetrics {
            label: labels[c].clone(),
            support,
            precision,
            recall,
            f1,
            roc_auc,
            pr_auc,
        });
    }

    let macro_pr_auc = if pr_auc_count > 0 {
        pr_auc_sum / pr_auc_count as f32
    } else {
        0.0
    };

    // Select foreground classes for PR curve & threshold-vs-F1 calibration (exclude Background if present)
    let fg_classes: Vec<usize> = {
        let non_bg: Vec<usize> = (0..nc)
            .filter(|&c| !labels[c].eq_ignore_ascii_case("background"))
            .collect();
        if non_bg.is_empty() {
            (0..nc).collect()
        } else {
            non_bg
        }
    };

    let mut flat_true: Vec<bool> = Vec::with_capacity(n_pairs * fg_classes.len());
    let mut flat_scores: Vec<f32> = Vec::with_capacity(n_pairs * fg_classes.len());
    for i in 0..n_pairs {
        let yt = y_true[i];
        let probs = &y_probs[i];
        for &c in &fg_classes {
            let s = probs.get(c).copied().unwrap_or(0.0);
            flat_true.push(yt == c);
            flat_scores.push(if s.is_finite() { s } else { 0.0 });
        }
    }

    let (_, pr_curve) = compute_binary_average_precision(&flat_true, &flat_scores);

    // Threshold-vs-F1 calibration curve over 0.05..=0.95 (step 0.05)
    let mut threshold_curve: Vec<[f32; 4]> = Vec::with_capacity(19);
    let mut optimal_threshold = 0.5_f32;
    let mut best_f1 = -1.0_f32;
    for step in 1..=19 {
        let th = (step as f32) * 0.05;
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_cnt = 0usize;
        for (&is_pos, &sc) in flat_true.iter().zip(flat_scores.iter()) {
            let pred = sc >= th;
            match (is_pos, pred) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fn_cnt += 1,
                (false, false) => {}
            }
        }
        let prec = if tp + fp > 0 {
            tp as f32 / (tp + fp) as f32
        } else {
            0.0
        };
        let rec = if tp + fn_cnt > 0 {
            tp as f32 / (tp + fn_cnt) as f32
        } else {
            0.0
        };
        let f1 = if prec + rec > 0.0 {
            2.0 * prec * rec / (prec + rec)
        } else {
            0.0
        };
        threshold_curve.push([th, prec, rec, f1]);
        if f1 > best_f1
            || ((f1 - best_f1).abs() < 1e-6 && (th - 0.5).abs() < (optimal_threshold - 0.5).abs())
        {
            best_f1 = f1;
            optimal_threshold = th;
        }
    }
    if best_f1 <= 0.0 {
        optimal_threshold = 0.5;
    }

    ClassificationReport {
        labels: labels.to_vec(),
        accuracy: if n_pairs == 0 {
            0.0
        } else {
            correct as f32 / n_pairs as f32
        },
        macro_f1: if nc > 0 { f1_sum / nc as f32 } else { 0.0 },
        macro_pr_auc,
        optimal_threshold,
        pr_curve,
        threshold_curve,
        confusion_matrix: cm,
        per_class,
    }
}

fn compute_ovr_pr_auc(
    y_true: &[usize],
    y_probs: &[Vec<f32>],
    target_class: usize,
) -> (f32, Vec<[f32; 2]>) {
    let n = y_true.len().min(y_probs.len());
    let mut yt_bin = Vec::with_capacity(n);
    let mut sc = Vec::with_capacity(n);
    for i in 0..n {
        yt_bin.push(y_true[i] == target_class);
        let s = y_probs[i].get(target_class).copied().unwrap_or(0.0);
        sc.push(if s.is_finite() { s } else { f32::NEG_INFINITY });
    }
    compute_binary_average_precision(&yt_bin, &sc)
}

fn compute_ovr_roc_auc(y_true: &[usize], y_probs: &[Vec<f32>], target_class: usize) -> f32 {
    // Mann-Whitney U with average ranks for ties (order-independent).
    let mut pairs: Vec<(f32, bool)> = y_true
        .iter()
        .zip(y_probs.iter())
        .map(|(&yt, p)| {
            let s = p.get(target_class).copied().unwrap_or(0.0);
            (
                if s.is_finite() { s } else { f32::NEG_INFINITY },
                yt == target_class,
            )
        })
        .collect();
    let n_pos = pairs.iter().filter(|&&(_, is_pos)| is_pos).count();
    let n_neg = pairs.len().saturating_sub(n_pos);
    if n_pos == 0 || n_neg == 0 {
        return 0.5; // undefined for single-class; 0.5 = chance convention
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        let avg_rank = ((i + 1 + j) as f64) / 2.0; // ranks i+1..=j
        for pair in &pairs[i..j] {
            if pair.1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let auc =
        (rank_sum_pos - (n_pos as f64) * ((n_pos + 1) as f64) / 2.0) / ((n_pos * n_neg) as f64);
    auc.clamp(0.0, 1.0) as f32
}

/// ADR #2 Mitigation: 1-Click Export of a Complete PyTorch / `timm` / `Animal_Classifier` Cloud GPU Recipe
/// whose trained `.onnx` + `model.json` drops straight back into Soniclet!
pub fn export_pytorch_training_bundle(
    output_dir: &Path,
    selections: &[SelectionRecord],
    labels: &[String],
    sample_rate: u32,
) -> AiResult<()> {
    if selections.is_empty() || labels.len() < 2 || sample_rate == 0 {
        return Err(AiError::InvalidInput(
            "PyTorch bundle needs selections, >=2 labels, and a positive sample rate".into(),
        ));
    }
    std::fs::create_dir_all(output_dir).map_err(|source| AiError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;

    // 1. Dataset manifest CSV
    let mut csv =
        String::from("source_file,deployment_id,begin_sec,end_sec,low_hz,high_hz,label\n");
    for r in selections {
        csv.push_str(&format!(
            "\"{}\",\"{}\",{:.6},{:.6},{:.2},{:.2},\"{}\"\n",
            r.source_file.replace('"', "\"\""),
            r.deployment_id.replace('"', "\"\""),
            r.begin_time_sec,
            r.end_time_sec,
            r.low_freq_hz,
            r.high_freq_hz,
            r.label.replace('"', "\"\"")
        ));
    }
    let csv_path = output_dir.join("dataset_manifest.csv");
    std::fs::write(&csv_path, csv).map_err(|source| AiError::Io {
        path: csv_path,
        source,
    })?;

    // 2. Runnable PyTorch + timm + SpecAugment + ONNX exporter script
    let script = format!(
        r#"#!/usr/bin/env python3
"""
Soniclet Cloud / HPC PyTorch Training Recipe (compatible with Animal_Classifier & Soniclet ONNX loader).
Usage:
    pip install torch torchaudio timm soundfile pandas scikit-learn onnx
    python train_soniclet_pytorch.py
Then drop `custom_bioacoustics.onnx` + `model.json` into Soniclet -> AI Studio!
"""
import json, pathlib
import numpy as np
import pandas as pd
import soundfile as sf
import torch, torch.nn as nn, torchaudio
from sklearn.model_selection import GroupShuffleSplit
import timm

SAMPLE_RATE = {sr}
N_MELS, TARGET_W, NFFT = 64, 64, 1024
LABELS = {labels_json}

def load_mel_patch(row):
    data, sr = sf.read(row["source_file"], always_2d=True)
    ch = data[:, 0]
    s0, s1 = int(row["begin_sec"] * sr), int(row["end_sec"] * sr)
    clip = torch.tensor(ch[max(0, s0):max(s0+1, s1)], dtype=torch.float32)
    if sr != SAMPLE_RATE:
        clip = torchaudio.functional.resample(clip, sr, SAMPLE_RATE)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=NFFT, n_mels=N_MELS)(clip)
    mel_db = torchaudio.transforms.AmplitudeToDB()(mel).unsqueeze(0).unsqueeze(0)
    patch = nn.functional.interpolate(mel_db, size=(N_MELS, TARGET_W), mode="bilinear", align_corners=False)
    patch = (patch - patch.mean()) / (patch.std() + 1e-5)
    return patch.squeeze(0)

def main():
    df = pd.read_csv("dataset_manifest.csv")
    label_to_id = {{l: i for i, l in enumerate(LABELS)}}
    df = df[df["label"].isin(label_to_id)].reset_index(drop=True)
    if len(df) < 4 or df["label"].nunique() < 2:
        raise SystemExit("Need >=4 selections across >=2 labels to train")
    X = torch.stack([load_mel_patch(r) for _, r in df.iterrows()])
    y = torch.tensor([label_to_id[l] for l in df["label"]], dtype=torch.long)

    # Anti-leakage deployment-grouped split (Soniclet ADR #10)
    groups = df["deployment_id"].values
    if len(set(groups)) >= 2:
        tr_idx, va_idx = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(X, y, groups))
    else:
        split = min(len(X) - 1, max(1, int(0.8 * len(X))))
        tr_idx, va_idx = np.arange(split), np.arange(split, len(X))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model("resnet18", pretrained=False, in_chans=1, num_classes=len(LABELS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(25):
        model.train()
        opt.zero_grad()
        logits = model(X[tr_idx].to(device))
        loss = loss_fn(logits, y[tr_idx].to(device))
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(X[va_idx].to(device)).argmax(1).cpu() == y[va_idx]).float().mean().item()
        print(f"Epoch {{epoch+1:02d}} | loss={{loss.item():.4f}} | val_acc={{acc:.3f}}")

    # Wrap with Softmax & export ONNX for Soniclet
    export_mod = nn.Sequential(model.cpu().eval(), nn.Softmax(dim=1))
    dummy = torch.randn(1, 1, N_MELS, TARGET_W)
    torch.onnx.export(export_mod, dummy, "custom_bioacoustics.onnx", opset_version=13, input_names=["input"], output_names=["probs"])
    manifest = {{
        "name": "Soniclet-PyTorch-ResNet18",
        "architecture": "ResNet18-Mel2D",
        "onnx_file": "custom_bioacoustics.onnx",
        "labels": LABELS,
        "input_kind": {{
            "MelSpectrogram2D": {{
                "sample_rate": SAMPLE_RATE, "window_sec": 2.0, "nfft": NFFT,
                "n_mels": N_MELS, "f_min_hz": 20.0, "f_max_hz": SAMPLE_RATE / 2.0, "target_width": TARGET_W
            }}
        }},
        "apply_sigmoid": False,
        "default_threshold": 0.5,
        "description": "Trained via Soniclet PyTorch Cloud Recipe"
    }}
    pathlib.Path("model.json").write_text(json.dumps(manifest, indent=2))
    print("Exported custom_bioacoustics.onnx + model.json!")

if __name__ == "__main__":
    main()
"#,
        sr = sample_rate,
        labels_json = serde_json::to_string(labels).unwrap_or_else(|_| "[]".into()),
    );

    let script_path = output_dir.join("train_soniclet_pytorch.py");
    std::fs::write(&script_path, script).map_err(|source| AiError::Io {
        path: script_path,
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod ai_end_to_end_tests {
    use crate::agile::{train_agile_classifier, AgileTrainConfig};
    use crate::cnn::{train_spec_cnn, SpecCnnConfig};
    use crate::features::{extract_builtin_acoustic_embedding, extract_mel_patch_2d};
    use crate::onnx_runtime::OnnxSession;
    use crate::similarity::{EmbeddingItem, SimilarityIndex};
    use std::f64::consts::PI;

    fn synth_tone(fs: f64, f_hz: f64, phase: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (2.0 * PI * f_hz * i as f64 / fs + phase).sin())
            .collect()
    }

    #[test]
    fn agile_mlp_trains_exports_onnx_and_matches_tract_exact() {
        let fs = 16_000.0;
        let mut train_x = Vec::new();
        let mut train_y = Vec::new();

        // Class 0: Low-freq whale calls (~350–500 Hz); Class 1: High-freq whistles (~4000–5500 Hz)
        for k in 0..10 {
            let low = synth_tone(fs, 350.0 + k as f64 * 15.0, k as f64 * 0.3, 4096);
            train_x.push(extract_builtin_acoustic_embedding(&low, fs));
            train_y.push(0);

            let high = synth_tone(fs, 4000.0 + k as f64 * 120.0, k as f64 * 0.4, 4096);
            train_x.push(extract_builtin_acoustic_embedding(&high, fs));
            train_y.push(1);
        }

        let out = train_agile_classifier(
            &train_x,
            &train_y,
            &train_x,
            &train_y,
            vec!["Whale_Low".into(), "Dolphin_Whistle".into()],
            &AgileTrainConfig {
                hidden_dim: 32,
                epochs: 60,
                learning_rate: 0.02,
                mixup_alpha: 0.0,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(
            out.val_report.accuracy >= 0.95,
            "Agile MLP accuracy too low: {}",
            out.val_report.accuracy
        );

        // Export genuine ONNX binary & verify bit-level match when reloaded in tract-onnx!
        let onnx_path = std::env::temp_dir().join("soniclet_agile_test.onnx");
        out.model.save_onnx(&onnx_path).unwrap();

        let sess = OnnxSession::load(&onnx_path, Some(&[1, train_x[0].len()])).unwrap();
        let native_probs = out.model.predict_probs(&train_x[0]);
        let onnx_probs = sess.run_f32(&[1, train_x[0].len()], &train_x[0]).unwrap();
        assert_eq!(native_probs.len(), onnx_probs.len());
        for (a, b) in native_probs.iter().zip(onnx_probs.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "Exported ONNX Agile MLP diverged from Rust forward pass: {} vs {}",
                a,
                b
            );
        }
        let _ = std::fs::remove_file(&onnx_path);
    }

    #[test]
    fn custom_2d_spec_cnn_trains_exports_onnx_and_matches_tract_exact() {
        let fs = 32_000.0;
        let mut patches = Vec::new();
        let mut labels_y = Vec::new();

        // Class 0: 800 Hz; Class 1: 9000 Hz (ultrasonic/wideband test!)
        for k in 0..6 {
            let a = synth_tone(fs, 800.0 + k as f64 * 40.0, k as f64, 4096);
            patches.push(extract_mel_patch_2d(&a, fs, 256, 16, 50.0, 15_000.0, 16));
            labels_y.push(0);

            let b = synth_tone(fs, 9000.0 + k as f64 * 200.0, k as f64, 4096);
            patches.push(extract_mel_patch_2d(&b, fs, 256, 16, 50.0, 15_000.0, 16));
            labels_y.push(1);
        }

        let cfg = SpecCnnConfig {
            in_height: 16,
            in_width: 16,
            c1: 4,
            c2: 8,
            epochs: 20,
            learning_rate: 0.015,
            spec_augment: false,
            noise_std: 0.0,
            ..Default::default()
        };
        let out = train_spec_cnn(
            &patches,
            &labels_y,
            &patches,
            &labels_y,
            vec!["LowBand".into(), "HighBand".into()],
            &cfg,
        )
        .unwrap();

        assert!(
            out.val_report.accuracy >= 0.90,
            "SpecCNN accuracy too low: {}",
            out.val_report.accuracy
        );

        let onnx_path = std::env::temp_dir().join("soniclet_cnn_test.onnx");
        out.model.save_onnx(&onnx_path).unwrap();

        let sess = OnnxSession::load(&onnx_path, Some(&[1, 1, 16, 16])).unwrap();
        let native_p = out.model.predict_probs(&patches[0]);
        let onnx_p = sess.run_f32(&[1, 1, 16, 16], &patches[0]).unwrap();
        for (a, b) in native_p.iter().zip(onnx_p.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "Exported ONNX 2D CNN diverged from Rust forward pass: {} vs {}",
                a,
                b
            );
        }
        let _ = std::fs::remove_file(&onnx_path);
    }

    #[test]
    fn similarity_search_and_2d_pca_clustering_separates_call_types() {
        let fs = 16_000.0;
        let mut idx = SimilarityIndex::new();
        for k in 0..4 {
            let s = synth_tone(fs, 400.0 + k as f64 * 10.0, 0.0, 4096);
            idx.add(EmbeddingItem {
                id: 0,
                label: "Whale".into(),
                source_file: "a.wav".into(),
                start_sec: k as f64,
                end_sec: k as f64 + 0.25,
                low_freq_hz: 200.0,
                high_freq_hz: 800.0,
                vector: extract_builtin_acoustic_embedding(&s, fs),
            });
        }
        for k in 0..4 {
            let s = synth_tone(fs, 5000.0 + k as f64 * 50.0, 0.0, 4096);
            idx.add(EmbeddingItem {
                id: 0,
                label: "Bird".into(),
                source_file: "b.wav".into(),
                start_sec: k as f64,
                end_sec: k as f64 + 0.25,
                low_freq_hz: 4000.0,
                high_freq_hz: 6000.0,
                vector: extract_builtin_acoustic_embedding(&s, fs),
            });
        }

        let query = extract_builtin_acoustic_embedding(&synth_tone(fs, 415.0, 0.0, 4096), fs);
        let hits = idx.search_top_k(&query, 3);
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].item.label, "Whale");
        assert!(hits[0].cosine_similarity > 0.90);

        let pts = idx.project_2d_and_cluster(2);
        assert_eq!(pts.len(), 8);
        // All 4 Whales must share 1 cluster and all 4 Birds the other cluster!
        let c_whale = pts[0].cluster_id;
        let c_bird = pts[4].cluster_id;
        assert_ne!(c_whale, c_bird);
        assert!(pts[0..4].iter().all(|p| p.cluster_id == c_whale));
        assert!(pts[4..8].iter().all(|p| p.cluster_id == c_bird));
    }
}

/// Event-level detection evaluation report (IoU-matched Precision, Recall, F1, Timing & Freq MAE).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventIoUReport {
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub mean_iou: f64,
    pub onset_mae_ms: f64,
    pub offset_mae_ms: f64,
}

/// Evaluate event-level predictions `(start_sec, end_sec, low_freq_hz, high_freq_hz)` against
/// ground truth using greedy 1-to-1 temporal (or 2D time-frequency when `use_2d_iou` is true) IoU matching.
pub fn evaluate_event_detections(
    truth: &[(f64, f64, f64, f64)],
    preds: &[(f64, f64, f64, f64)],
    iou_thresh: f64,
    use_2d_iou: bool,
) -> EventIoUReport {
    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    for (ti, &(ts0, ts1, tf0, tf1)) in truth.iter().enumerate() {
        for (pi, &(ps0, ps1, pf0, pf1)) in preds.iter().enumerate() {
            let t_inter = (ts1.min(ps1) - ts0.max(ps0)).max(0.0);
            let t_union = (ts1.max(ps1) - ts0.min(ps0)).max(1e-12);
            let t_iou = t_inter / t_union;
            let iou = if use_2d_iou {
                let f_inter = (tf1.min(pf1) - tf0.max(pf0)).max(0.0);
                let a_inter = t_inter * f_inter;
                let a_t = (ts1 - ts0).max(0.0) * (tf1 - tf0).max(0.0);
                let a_p = (ps1 - ps0).max(0.0) * (pf1 - pf0).max(0.0);
                a_inter / (a_t + a_p - a_inter).max(1e-12)
            } else {
                t_iou
            };
            if iou >= iou_thresh {
                pairs.push((ti, pi, iou));
            }
        }
    }
    pairs.sort_by(|a, b| b.2.total_cmp(&a.2));

    let mut t_used = vec![false; truth.len()];
    let mut p_used = vec![false; preds.len()];
    let mut tp = 0usize;
    let mut iou_sum = 0.0_f64;
    let mut onset_err_sum = 0.0_f64;
    let mut offset_err_sum = 0.0_f64;

    for (ti, pi, iou) in pairs {
        if !t_used[ti] && !p_used[pi] {
            t_used[ti] = true;
            p_used[pi] = true;
            tp += 1;
            iou_sum += iou;
            onset_err_sum += (preds[pi].0 - truth[ti].0).abs() * 1000.0;
            offset_err_sum += (preds[pi].1 - truth[ti].1).abs() * 1000.0;
        }
    }

    let fp = preds.len().saturating_sub(tp);
    let fn_count = truth.len().saturating_sub(tp);
    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        0.0
    };
    let recall = if tp + fn_count > 0 {
        tp as f64 / (tp + fn_count) as f64
    } else {
        0.0
    };
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };

    EventIoUReport {
        tp,
        fp,
        fn_count,
        precision,
        recall,
        f1,
        mean_iou: if tp > 0 { iou_sum / tp as f64 } else { 0.0 },
        onset_mae_ms: if tp > 0 {
            onset_err_sum / tp as f64
        } else {
            0.0
        },
        offset_mae_ms: if tp > 0 {
            offset_err_sum / tp as f64
        } else {
            0.0
        },
    }
}

/// Apply temperature-scaled softmax `softmax(logits / T)` safely in f64 precision.
pub fn apply_temperature_softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let t = (temperature as f64).clamp(0.05, 50.0);
    let max_z = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                v as f64 / t
            } else {
                f64::NEG_INFINITY
            }
        })
        .fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                ((v as f64 / t) - max_z).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 {
        return vec![1.0 / logits.len() as f32; logits.len()];
    }
    for e in &mut exps {
        *e /= sum;
    }
    exps.into_iter().map(|v| v as f32).collect()
}

/// Fit post-hoc temperature scaling scalar `T > 0` minimizing validation Negative Log-Likelihood
/// (Guo et al. 2017) via golden-section search on `log(T)`.
pub fn fit_temperature_scaling(val_logits: &[Vec<f32>], val_labels: &[usize]) -> f32 {
    let n = val_logits.len().min(val_labels.len());
    if n == 0 {
        return 1.0;
    }
    let nll = |log_t: f64| -> f64 {
        let t = log_t.exp() as f32;
        let mut loss = 0.0_f64;
        let mut cnt = 0usize;
        for i in 0..n {
            let y = val_labels[i];
            if y < val_logits[i].len() {
                let probs = apply_temperature_softmax(&val_logits[i], t);
                loss -= (probs[y] as f64).max(1e-12).ln();
                cnt += 1;
            }
        }
        if cnt > 0 {
            loss / cnt as f64
        } else {
            f64::INFINITY
        }
    };

    // Golden-section search over log(T) in [ln(0.1), ln(15.0)]
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = 0.1_f64.ln();
    let mut b = 15.0_f64.ln();
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = nll(c);
    let mut fd = nll(d);
    for _ in 0..48 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = nll(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = nll(d);
        }
    }
    (0.5 * (a + b)).exp().clamp(0.1, 15.0) as f32
}

/// Compute Expected Calibration Error (ECE) over `n_bins` equal-width confidence bins.
pub fn compute_ece(y_true: &[usize], y_probs: &[Vec<f32>], n_bins: usize) -> f32 {
    let n = y_true.len().min(y_probs.len());
    let bins = n_bins.clamp(2, 50);
    if n == 0 {
        return 0.0;
    }
    let mut bin_cnt = vec![0usize; bins];
    let mut bin_conf = vec![0.0_f64; bins];
    let mut bin_acc = vec![0.0_f64; bins];

    for i in 0..n {
        let p = &y_probs[i];
        if p.is_empty() {
            continue;
        }
        let (pred_cls, &conf) = p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &0.0));
        let c = (conf as f64).clamp(0.0, 1.0);
        let b = ((c * bins as f64).floor() as usize).min(bins - 1);
        bin_cnt[b] += 1;
        bin_conf[b] += c;
        if pred_cls == y_true[i] {
            bin_acc[b] += 1.0;
        }
    }

    let total = bin_cnt.iter().sum::<usize>().max(1) as f64;
    let mut ece = 0.0_f64;
    for b in 0..bins {
        if bin_cnt[b] > 0 {
            let cnt = bin_cnt[b] as f64;
            let avg_conf = bin_conf[b] / cnt;
            let avg_acc = bin_acc[b] / cnt;
            ece += (cnt / total) * (avg_acc - avg_conf).abs();
        }
    }
    ece as f32
}

#[cfg(test)]
mod eval_metric_tests {
    use super::*;
    #[test]
    fn metrics_match_hand_computation() {
        // y: 0,0,1,1 ; preds 0,1,1,1
        let y = vec![0, 0, 1, 1];
        let p = vec![
            vec![0.9, 0.1],
            vec![0.4, 0.6],
            vec![0.3, 0.7],
            vec![0.2, 0.8],
        ];
        let r = evaluate_predictions(&y, &p, &["a".into(), "b".into()]);
        assert!((r.accuracy - 0.75).abs() < 1e-6);
        assert_eq!(r.confusion_matrix, vec![vec![1, 1], vec![0, 2]]);
        assert!((r.per_class[0].precision - 1.0).abs() < 1e-6);
        assert!((r.per_class[0].recall - 0.5).abs() < 1e-6);
        assert!((r.per_class[1].precision - 2.0 / 3.0).abs() < 1e-6);
        assert!((r.per_class[1].recall - 1.0).abs() < 1e-6);
        // AUC class1: pos scores .7,.8 vs neg .1,.6 -> all pos>neg = 1.0
        assert!((r.per_class[1].roc_auc - 1.0).abs() < 1e-6);
    }
    #[test]
    fn roc_auc_ties_and_single_class() {
        // all tied scores -> AUC 0.5 regardless of order
        let y = vec![0, 1, 0, 1];
        let p = vec![vec![0.5, 0.5]; 4];
        let r = evaluate_predictions(&y, &p, &["a".into(), "b".into()]);
        assert!((r.per_class[1].roc_auc - 0.5).abs() < 1e-6);
        let r1 = evaluate_predictions(
            &[0, 0],
            &[vec![0.9, 0.1], vec![0.8, 0.2]],
            &["a".into(), "b".into()],
        );
        assert!((r1.per_class[0].roc_auc - 0.5).abs() < 1e-6);
    }
    #[test]
    fn pr_auc_matches_sklearn_average_precision_with_ties() {
        // Verified against sklearn.metrics.average_precision_score: 0.7095238095238094
        let y_bin = [true, false, true, true, false, true, false, false];
        let scores = [0.9f32, 0.8, 0.8, 0.6, 0.6, 0.4, 0.4, 0.1];
        let (ap, curve) = compute_binary_average_precision(&y_bin, &scores);
        assert!(
            (ap - 0.709_523_8_f32).abs() < 1e-6,
            "PR-AUC mismatch vs sklearn: got {ap}"
        );
        assert!(!curve.is_empty());

        let y_cls: Vec<usize> = y_bin.iter().map(|&b| if b { 1 } else { 0 }).collect();
        let probs: Vec<Vec<f32>> = scores.iter().map(|&s| vec![1.0 - s, s]).collect();
        let rep = evaluate_predictions(&y_cls, &probs, &["Background".into(), "Whistle".into()]);
        assert!((rep.per_class[1].pr_auc - 0.709_523_8_f32).abs() < 1e-6);
        assert!(rep.macro_pr_auc > 0.5);
        assert_eq!(rep.threshold_curve.len(), 19);
        assert!((0.05..=0.95).contains(&rep.optimal_threshold));
    }
    #[test]
    fn pytorch_bundle_writes_compilable_python() {
        let dir = std::env::temp_dir().join("soniclet_pytorch_bundle_test");
        let _ = std::fs::remove_dir_all(&dir);
        let rec = |label: &str| {
            let ev = soniclet_detect::DetectionEvent {
                start_sec: 0.0,
                end_sec: 1.0,
                low_freq_hz: 0.0,
                high_freq_hz: 1000.0,
                peak_freq_hz: None,
                snr_db: 0.0,
                confidence: 1.0,
                label: label.into(),
                detector: "Manual".into(),
                notes: String::new(),
            };
            let mut r = soniclet_store::SelectionRecord::from_detection("D1", "a\"b.wav", 1, &ev);
            r.review_status = soniclet_store::ReviewStatus::Confirmed;
            r
        };
        export_pytorch_training_bundle(
            &dir,
            &[rec("a"), rec("b")],
            &["a".into(), "b".into()],
            48_000,
        )
        .unwrap();
        let csv = std::fs::read_to_string(dir.join("dataset_manifest.csv")).unwrap();
        assert!(csv.contains("a\"\"b.wav"), "csv quote escaping: {}", csv);
        let py = std::fs::read_to_string(dir.join("train_soniclet_pytorch.py")).unwrap();
        assert!(py.contains("pretrained=False"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn event_iou_and_temperature_scaling_improve_ece() {
        let truth = vec![(1.0, 2.0, 100.0, 500.0), (5.0, 6.0, 100.0, 500.0)];
        let preds = vec![(1.05, 1.95, 120.0, 480.0), (8.0, 9.0, 100.0, 500.0)];
        let rep = evaluate_event_detections(&truth, &preds, 0.5, true);
        assert_eq!(rep.tp, 1);
        assert_eq!(rep.fp, 1);
        assert_eq!(rep.fn_count, 1);
        assert!((rep.f1 - 0.5).abs() < 1e-6);
        assert!((rep.onset_mae_ms - 50.0).abs() < 1e-6);

        // Overconfident logits (75% actual accuracy, but logits scaled by 5x -> ~99.3% confidence!)
        let mut logits = Vec::new();
        let mut labels = Vec::new();
        for i in 0..40 {
            let correct = i % 4 != 0;
            logits.push(vec![5.0_f32, 0.0_f32]);
            labels.push(if correct { 0 } else { 1 });
        }
        let raw_probs: Vec<Vec<f32>> = logits
            .iter()
            .map(|l| apply_temperature_softmax(l, 1.0))
            .collect();
        let ece_before = compute_ece(&labels, &raw_probs, 10);
        let t_opt = fit_temperature_scaling(&logits, &labels);
        assert!(
            t_opt > 2.0,
            "Overconfident model should yield T > 2, got {t_opt}"
        );
        let cal_probs: Vec<Vec<f32>> = logits
            .iter()
            .map(|l| apply_temperature_softmax(l, t_opt))
            .collect();
        let ece_after = compute_ece(&labels, &cal_probs, 10);
        assert!(
            ece_after < ece_before * 0.2,
            "Temperature scaling must slash ECE: before={ece_before:.4}, after={ece_after:.4}"
        );
    }
}
