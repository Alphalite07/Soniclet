//! 2D Spectrogram Segmentation-Mask ONNX Inference & Contour Extraction.
//!
//! Supports dense U-Net / FCN / Conv2D segmentation models producing `[1, 1, H, W]` probability
//! masks over time-frequency patches, extracts 8-connected ridge contours, computes all 50
//! standardized ROCCA features (`soniclet_detect::rocca::extract_rocca_50_features`), and
//! predicts odontocete species with strict anti-hallucination thresholding.

use crate::error::{AiError, AiResult};
use crate::onnx_export::{
    encode_attr_ints, encode_node, encode_tensor_f32, encode_value_info_f32, wrap_model_proto,
};
use crate::onnx_runtime::{sigmoid, OnnxSession};
use serde::{Deserialize, Serialize};
use soniclet_detect::{
    extract_rocca_50_features, predict_whistle, train_rocca_rf, DetectionEvent, RoccaFeatures,
    RoccaRandomForest, RoccaRfConfig, WhistleContour,
};
use std::collections::VecDeque;

/// Extracted whistle contour from a 2D ONNX segmentation mask with full 50-feature ROCCA analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentedWhistleContour {
    pub start_sec: f64,
    pub end_sec: f64,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub peak_freq_hz: f64,
    pub mean_confidence: f32,
    pub pixel_count: usize,
    pub points_time_freq: Vec<(f64, f64)>,
    pub rocca_features: Vec<f64>,
    pub predicted_species: String,
    pub species_confidence: f64,
}

/// Build a valid ONNX IR v7 / Opset 13 pure-Rust protobuf model implementing:
/// `[1, 1, height, width] -> Conv(3x3, pads=[1,1,1,1], strides=[1,1]) -> Sigmoid -> [1, 1, height, width]`.
///
/// Works identically in `tract-onnx` (Desktop + WASM) and external `onnxruntime` (Python/C++).
pub fn encode_conv2d_sigmoid_mask_onnx(
    kernel_3x3: &[f32; 9],
    bias: f32,
    height: usize,
    width: usize,
) -> Vec<u8> {
    let h = height.max(1) as i64;
    let w = width.max(1) as i64;

    let inits = vec![
        encode_tensor_f32("conv_w", &[1, 1, 3, 3], kernel_3x3),
        encode_tensor_f32("conv_b", &[1], &[bias]),
    ];

    let conv_attrs = vec![
        encode_attr_ints("kernel_shape", &[3, 3]),
        encode_attr_ints("pads", &[1, 1, 1, 1]),
        encode_attr_ints("strides", &[1, 1]),
    ];

    let nodes = vec![
        encode_node(
            "seg_conv",
            "Conv",
            &["input", "conv_w", "conv_b"],
            &["logits"],
            &conv_attrs,
        ),
        encode_node("seg_sigmoid", "Sigmoid", &["logits"], &["mask"], &[]),
    ];

    wrap_model_proto(
        "soniclet_seg_mask_2d",
        &nodes,
        &inits,
        &[encode_value_info_f32("input", &[1, 1, h, w])],
        &[encode_value_info_f32("mask", &[1, 1, h, w])],
    )
}

/// Run a 2D segmentation-mask ONNX model on a row-major `[height * width]` spectrogram patch
/// (`[row * width + col]`), returning probability values in `[0.0, 1.0]` of length `height * width`.
pub fn run_segmentation_mask_2d(
    session: &OnnxSession,
    patch: &[f32],
    height: usize,
    width: usize,
    apply_sigmoid: bool,
) -> AiResult<Vec<f32>> {
    if height == 0 || width == 0 {
        return Err(AiError::InvalidInput(
            "Segmentation mask height and width must be positive".into(),
        ));
    }
    let expected = height.saturating_mul(width);
    if patch.len() != expected {
        return Err(AiError::InvalidInput(format!(
            "Segmentation patch length mismatch: expected {expected} ({height}x{width}), got {}",
            patch.len()
        )));
    }
    let mut out = session.run_f32(&[1, 1, height, width], patch)?;
    if out.len() != expected {
        return Err(AiError::Onnx(format!(
            "Segmentation model returned {} elements, expected {expected} ({height}x{width})",
            out.len()
        )));
    }
    if apply_sigmoid {
        for v in &mut out {
            *v = sigmoid(*v, 1.0);
        }
    } else {
        for v in &mut out {
            *v = v.clamp(0.0, 1.0);
        }
    }
    Ok(out)
}

fn build_rocca_reference_rf() -> RoccaRandomForest {
    let classes = vec![
        "Sousa_plumbea".to_string(),
        "Tursiops_aduncus".to_string(),
        "Stenella_longirostris".to_string(),
        "Delphinus_delphis".to_string(),
    ];
    let centroids: [(f64, f64, f64, f64); 4] = [
        (5500.0, 2800.0, 0.45, 400.0),
        (9500.0, 6200.0, 0.65, 1800.0),
        (13500.0, 7500.0, 0.55, 2800.0),
        (11000.0, 8800.0, 0.75, 3500.0),
    ];
    let mut feats = Vec::with_capacity(48);
    let mut ys = Vec::with_capacity(48);
    for (ci, &(f_mean, f_rng, dur, slope)) in centroids.iter().enumerate() {
        for k in 0..12usize {
            let jitter = ((k as f64) - 5.5) * 0.04;
            let mut v = [0.0_f64; 50];
            v[0] = (f_mean - f_rng * 0.3) * (1.0 + jitter);
            v[1] = (f_mean + f_rng * 0.3) * (1.0 + jitter);
            v[2] = (f_mean - f_rng * 0.5).max(500.0) * (1.0 + jitter);
            v[3] = (f_mean + f_rng * 0.5) * (1.0 + jitter);
            v[4] = f_mean * (1.0 + jitter);
            v[5] = f_mean * (1.0 + jitter * 0.8);
            v[11] = f_rng * (1.0 + jitter);
            v[18] = dur * (1.0 + jitter);
            v[20] = slope * (1.0 + jitter);
            feats.push(RoccaFeatures { values: v });
            ys.push(ci);
        }
    }
    train_rocca_rf(
        &feats,
        &ys,
        classes,
        &RoccaRfConfig {
            num_trees: 16,
            max_depth: 5,
            seed: 2027,
            ..RoccaRfConfig::default()
        },
    )
}

/// Extract 8-connected tonal whistle contours from a row-major `[height * width]` probability mask
/// (`row 0 = f_min_hz`, `row height-1 = f_max_hz`), trace the per-column ridge frequency, compute
/// all 50 ROCCA features (`extract_rocca_50_features`), and classify species.
///
/// Strictly anti-hallucination: returns `0` contours when every mask pixel is below `threshold`.
#[allow(clippy::too_many_arguments)]
pub fn extract_contours_from_mask_2d(
    mask: &[f32],
    height: usize,
    width: usize,
    threshold: f32,
    t_start_sec: f64,
    t_end_sec: f64,
    f_min_hz: f64,
    f_max_hz: f64,
) -> Vec<SegmentedWhistleContour> {
    if height == 0
        || width == 0
        || mask.len() < height.saturating_mul(width)
        || !threshold.is_finite()
        || !t_start_sec.is_finite()
        || !t_end_sec.is_finite()
        || t_end_sec <= t_start_sec
        || !f_min_hz.is_finite()
        || !f_max_hz.is_finite()
        || f_max_hz <= f_min_hz
    {
        return Vec::new();
    }

    let thr = threshold.clamp(0.01, 0.999);
    let mut visited = vec![false; height * width];
    let mut raw_components: Vec<Vec<(usize, usize, f32)>> = Vec::new();

    for r in 0..height {
        for c in 0..width {
            let idx = r * width + c;
            let p = mask[idx];
            if visited[idx] || !p.is_finite() || p < thr {
                continue;
            }
            // 8-connected BFS flood fill
            let mut queue = VecDeque::new();
            let mut comp = Vec::new();
            visited[idx] = true;
            queue.push_back((r, c));
            while let Some((cr, cc)) = queue.pop_front() {
                let cp = mask[cr * width + cc];
                comp.push((cr, cc, cp));
                for dr in -1isize..=1 {
                    for dc in -1isize..=1 {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        let nr = cr as isize + dr;
                        let nc = cc as isize + dc;
                        if nr >= 0 && nr < height as isize && nc >= 0 && nc < width as isize {
                            let nru = nr as usize;
                            let ncu = nc as usize;
                            let nidx = nru * width + ncu;
                            let np = mask[nidx];
                            if !visited[nidx] && np.is_finite() && np >= thr {
                                visited[nidx] = true;
                                queue.push_back((nru, ncu));
                            }
                        }
                    }
                }
            }
            if comp.len() >= 3 {
                raw_components.push(comp);
            }
        }
    }

    if raw_components.is_empty() {
        return Vec::new();
    }

    let rf = build_rocca_reference_rf();
    let t_span = t_end_sec - t_start_sec;
    let f_span = f_max_hz - f_min_hz;
    let w_denom = width.saturating_sub(1).max(1) as f64;
    let h_denom = height.saturating_sub(1).max(1) as f64;

    let mut contours = Vec::new();
    for comp in raw_components {
        // Group pixels by time column to extract per-column ridge frequency
        let mut by_col: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
            std::collections::BTreeMap::new();
        let mut conf_sum = 0.0_f64;
        for &(r, c, p) in &comp {
            by_col.entry(c).or_default().push((r, p));
            conf_sum += p as f64;
        }
        // Require at least 2 distinct time columns for a valid tonal contour
        if by_col.len() < 2 {
            continue;
        }

        let mut points_time_freq: Vec<(f64, f64)> = Vec::with_capacity(by_col.len());
        let mut f_lo = f64::INFINITY;
        let mut f_hi = f64::NEG_INFINITY;
        let mut peak_p = -1.0_f32;
        let mut peak_freq_hz = f_min_hz;

        for (c, rows) in &by_col {
            let t_sec = t_start_sec + (*c as f64 / w_denom) * t_span;
            // Probability-weighted frequency centroid along the active ridge in this column
            let mut w_tot = 0.0_f64;
            let mut f_acc = 0.0_f64;
            for &(r, p) in rows {
                let f_hz = f_min_hz + (r as f64 / h_denom) * f_span;
                let w = (p as f64).max(1e-6);
                w_tot += w;
                f_acc += f_hz * w;
                if p > peak_p {
                    peak_p = p;
                    peak_freq_hz = f_hz;
                }
            }
            let ridge_f = f_acc / w_tot.max(1e-9);
            f_lo = f_lo.min(ridge_f);
            f_hi = f_hi.max(ridge_f);
            points_time_freq.push((t_sec, ridge_f));
        }

        let start_sec = points_time_freq.first().map(|p| p.0).unwrap_or(t_start_sec);
        let end_sec = points_time_freq.last().map(|p| p.0).unwrap_or(start_sec);
        let start_freq_hz = points_time_freq.first().map(|p| p.1).unwrap_or(f_lo);
        let end_freq_hz = points_time_freq.last().map(|p| p.1).unwrap_or(f_hi);
        let duration_sec = (end_sec - start_sec).max(1e-4);
        let mean_conf = (conf_sum / comp.len() as f64) as f32;

        let wc = WhistleContour {
            points_time_freq: points_time_freq.clone(),
            start_freq_hz,
            end_freq_hz,
            min_freq_hz: f_lo,
            max_freq_hz: f_hi,
            duration_sec,
            mean_slope_hz_per_sec: (end_freq_hz - start_freq_hz) / duration_sec,
            inflection_points: 0,
            event: DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: f_lo,
                high_freq_hz: f_hi,
                peak_freq_hz: Some(peak_freq_hz),
                snr_db: 0.0,
                confidence: mean_conf as f64,
                label: "Whistle_Mask2D".into(),
                detector: "ONNX_SegMask2D".into(),
                notes: String::new(),
            },
        };
        let rocca = extract_rocca_50_features(&wc);
        let pred = predict_whistle(&rf, &rocca);

        let species_conf = pred
            .probabilities
            .get(pred.class_index)
            .copied()
            .unwrap_or(0.0);

        contours.push(SegmentedWhistleContour {
            start_sec,
            end_sec,
            low_freq_hz: f_lo,
            high_freq_hz: f_hi,
            peak_freq_hz,
            mean_confidence: mean_conf,
            pixel_count: comp.len(),
            points_time_freq,
            rocca_features: rocca.values.to_vec(),
            predicted_species: pred.predicted_class,
            species_confidence: species_conf,
        });
    }

    contours.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    contours
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_conv2d_sigmoid_mask_runs_in_tract_and_matches_exact_conv() {
        let h = 8usize;
        let w = 10usize;
        // Identity-like 3x3 sharpening kernel
        let kernel: [f32; 9] = [
            0.0, 0.25, 0.0, //
            0.25, 2.0, 0.25, //
            0.0, 0.25, 0.0,
        ];
        let bias = -0.5_f32;
        let onnx_bytes = encode_conv2d_sigmoid_mask_onnx(&kernel, bias, h, w);
        let sess = OnnxSession::load_from_bytes(&onnx_bytes, Some(&[1, 1, h, w]))
            .expect("tract-onnx failed to load 2D segmentation mask ONNX");

        let mut patch = vec![0.0_f32; h * w];
        // Draw bright diagonal whistle ridge
        for c in 1..9 {
            let r = (1 + c / 2).min(h - 1);
            patch[r * w + c] = 1.5;
        }

        let mask = run_segmentation_mask_2d(&sess, &patch, h, w, false)
            .expect("segmentation mask forward pass failed");
        assert_eq!(mask.len(), h * w);

        // Compare every pixel against manual 2D Conv(pad=1) + Sigmoid
        for r in 0..h {
            for c in 0..w {
                let mut acc = bias;
                for kr in 0..3 {
                    for kc in 0..3 {
                        let ir = r as isize + kr as isize - 1;
                        let ic = c as isize + kc as isize - 1;
                        if ir >= 0 && ir < h as isize && ic >= 0 && ic < w as isize {
                            acc += kernel[kr * 3 + kc] * patch[ir as usize * w + ic as usize];
                        }
                    }
                }
                let expected = 1.0 / (1.0 + (-acc).exp());
                let got = mask[r * w + c];
                assert!(
                    (got - expected).abs() < 1e-5,
                    "Mismatch at ({r},{c}): got {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn extract_contours_recovers_ridge_rocca_and_rejects_below_threshold() {
        let h = 32usize;
        let w = 32usize;

        // 1. All below threshold -> MUST return 0 contours (anti-hallucination!)
        let empty_mask = vec![0.2_f32; h * w];
        let none = extract_contours_from_mask_2d(
            &empty_mask,
            h,
            w,
            0.5,
            0.0,
            2.0,
            2_000.0,
            20_000.0,
        );
        assert!(none.is_empty(), "Below-threshold mask must yield 0 contours");

        // 2. Clear sweeping contour across columns 4..26
        let mut mask = vec![0.05_f32; h * w];
        for c in 4..26 {
            let r = 6 + (c - 4) / 2;
            mask[r * w + c] = 0.92;
            if r + 1 < h {
                mask[(r + 1) * w + c] = 0.70;
            }
        }
        let contours =
            extract_contours_from_mask_2d(&mask, h, w, 0.5, 1.0, 3.0, 2_000.0, 20_000.0);
        assert_eq!(contours.len(), 1);
        let c0 = &contours[0];
        assert_eq!(c0.rocca_features.len(), 50);
        assert!(!c0.predicted_species.is_empty());
        assert!(c0.species_confidence > 0.0);
        assert!(c0.start_sec >= 1.0 && c0.end_sec <= 3.0 && c0.end_sec > c0.start_sec);
        assert!(c0.high_freq_hz > c0.low_freq_hz);
    }
}
