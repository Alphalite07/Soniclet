use crate::error::{AiError, AiResult};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingItem {
    pub id: usize,
    pub label: String,
    pub source_file: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarityHit {
    pub index: usize,
    pub cosine_similarity: f32,
    pub item: EmbeddingItem,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterPoint2D {
    pub index: usize,
    pub x: f32,
    pub y: f32,
    pub cluster_id: usize,
    pub label: String,
    pub start_sec: f64,
}

/// High-precision 2D Principal Component Analysis result (`sklearn.decomposition.PCA` parity).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pca2dResult {
    /// Sample variance along PC1 and PC2 (`lambda_k = ||X v_k||^2 / max(n - 1, 1)`).
    pub eigenvalues: [f64; 2],
    /// Total sample variance across all dimensions (`trace(C)`).
    pub total_variance: f64,
    /// Fraction of total variance explained by PC1 and PC2 (`eigenvalues[k] / total_variance`).
    pub explained_variance_ratio: [f64; 2],
    /// Unit-norm orthogonal principal component loading vectors `[pc1, pc2]` of length `d`.
    pub components: [Vec<f64>; 2],
    /// Mean-centered 2D projections `[x_i, y_i]` in `f64` for every indexed item.
    pub coords: Vec<[f64; 2]>,
}

/// Raven-Intelligence Similarity Search + Triton `ClusterTool` Unsupervised 2D PCA & K-Means++ Index.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SimilarityIndex {
    pub items: Vec<EmbeddingItem>,
}

impl SimilarityIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, mut item: EmbeddingItem) {
        for v in &mut item.vector {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        normalize_l2(&mut item.vector);
        item.id = self.items.len();
        self.items.push(item);
    }

    /// Parallel cosine-similarity vector search returning top-K closest acoustic events.
    pub fn search_top_k(&self, query: &[f32], top_k: usize) -> Vec<SimilarityHit> {
        if self.items.is_empty() || query.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut q: Vec<f32> = query
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
        normalize_l2(&mut q);
        if q.iter().all(|&v| v == 0.0) {
            return Vec::new();
        }

        #[cfg(not(target_arch = "wasm32"))]
        let item_iter = self.items.par_iter().enumerate();
        #[cfg(target_arch = "wasm32")]
        let item_iter = self.items.iter().enumerate();
        let mut scored: Vec<(usize, f32)> = item_iter
            .map(|(idx, item)| (idx, dot(&q, &item.vector)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        scored
            .into_iter()
            .take(top_k)
            .map(|(idx, sim)| SimilarityHit {
                index: idx,
                cosine_similarity: sim,
                item: self.items[idx].clone(),
            })
            .collect()
    }

    /// Compute exact 2D Principal Component Analysis matching `sklearn.decomposition.PCA`
    /// (`numpy.linalg.svd` on mean-centered matrix `X`, sample variance denominator `max(n - 1, 1)`).
    pub fn compute_pca_2d(&self) -> Pca2dResult {
        let n = self.items.len();
        if n == 0 {
            return Pca2dResult {
                eigenvalues: [0.0, 0.0],
                total_variance: 0.0,
                explained_variance_ratio: [0.0, 0.0],
                components: [Vec::new(), Vec::new()],
                coords: Vec::new(),
            };
        }
        let d = self.items[0].vector.len();
        if d == 0 {
            return Pca2dResult {
                eigenvalues: [0.0, 0.0],
                total_variance: 0.0,
                explained_variance_ratio: [0.0, 0.0],
                components: [Vec::new(), Vec::new()],
                coords: vec![[0.0, 0.0]; n],
            };
        }

        // Mean-center data matrix X [n x d]
        let mut mean = vec![0.0_f64; d];
        for it in &self.items {
            for j in 0..d.min(it.vector.len()) {
                mean[j] += it.vector[j] as f64 / n as f64;
            }
        }
        let centered: Vec<Vec<f64>> = self
            .items
            .iter()
            .map(|it| {
                (0..d)
                    .map(|j| it.vector.get(j).copied().unwrap_or(0.0) as f64 - mean[j])
                    .collect()
            })
            .collect();

        let denom = (n.saturating_sub(1)).max(1) as f64;
        let total_sq: f64 = centered
            .iter()
            .flat_map(|row| row.iter())
            .map(|&v| v * v)
            .sum();
        let total_variance = total_sq / denom;

        // Exact Jacobi eigendecomposition when min(n, d) <= 64 (exact to ~1e-14 even for close eigenvalues!)
        let (pc1, lam1_sq, pc2, lam2_sq) = if d <= 64 && d <= n {
            // Form symmetric d x d scatter matrix S = X^T X
            let mut s = vec![0.0_f64; d * d];
            for row in &centered {
                for i in 0..d {
                    let ri = row[i];
                    let base = i * d;
                    for j in i..d {
                        s[base + j] += ri * row[j];
                    }
                }
            }
            for i in 0..d {
                for j in (i + 1)..d {
                    s[j * d + i] = s[i * d + j];
                }
            }
            let (vals, vecs) = jacobi_symmetric_eigen(&s, d);
            let mut order: Vec<usize> = (0..d).collect();
            order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
            let mut v1 = (0..d).map(|r| vecs[r * d + order[0]]).collect::<Vec<f64>>();
            canonicalize_sign(&mut v1);
            let l1 = vals[order[0]].max(0.0);
            let (v2, l2) = if d >= 2 {
                let mut u = (0..d).map(|r| vecs[r * d + order[1]]).collect::<Vec<f64>>();
                canonicalize_sign(&mut u);
                (u, vals[order[1]].max(0.0))
            } else {
                (vec![0.0; d], 0.0)
            };
            (v1, l1, v2, l2)
        } else if n <= 64 {
            // Form symmetric n x n Gram matrix G = X X^T; right singular vectors v_k = X^T u_k / sqrt(lambda_k)
            let mut g = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in i..n {
                    let dot_ij: f64 = centered[i]
                        .iter()
                        .zip(&centered[j])
                        .map(|(a, b)| a * b)
                        .sum();
                    g[i * n + j] = dot_ij;
                    g[j * n + i] = dot_ij;
                }
            }
            let (vals, vecs) = jacobi_symmetric_eigen(&g, n);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
            let extract_right = |k_idx: usize, orth_to: Option<&[f64]>| -> (Vec<f64>, f64) {
                let lam = vals[k_idx].max(0.0);
                if lam <= 1e-24 {
                    return (vec![0.0; d], 0.0);
                }
                let mut v = vec![0.0_f64; d];
                for i in 0..n {
                    let ui = vecs[i * n + k_idx];
                    for j in 0..d {
                        v[j] += ui * centered[i][j];
                    }
                }
                if let Some(prev) = orth_to {
                    let ov: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
                    for j in 0..d {
                        v[j] -= ov * prev[j];
                    }
                }
                let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm > 1e-15 {
                    for x in &mut v {
                        *x /= norm;
                    }
                    canonicalize_sign(&mut v);
                    (v, lam)
                } else {
                    (vec![0.0; d], 0.0)
                }
            };
            let (v1, l1) = extract_right(order[0], None);
            let (v2, l2) = if n >= 2 {
                extract_right(order[1], Some(&v1))
            } else {
                (vec![0.0; d], 0.0)
            };
            (v1, l1, v2, l2)
        } else {
            // High-precision convergent Power Iteration + Gram-Schmidt re-orthogonalization
            let (mut v1, l1) = power_iteration_pc(&centered, d, None, 2000, 1e-13);
            canonicalize_sign(&mut v1);
            let (mut v2, l2) = if d >= 2 {
                power_iteration_pc(&centered, d, Some(&v1), 2000, 1e-13)
            } else {
                (vec![0.0; d], 0.0)
            };
            canonicalize_sign(&mut v2);
            (v1, l1, v2, l2)
        };

        let ev1 = lam1_sq / denom;
        let ev2 = lam2_sq / denom;
        let evr1 = if total_variance > 1e-24 {
            ev1 / total_variance
        } else {
            0.0
        };
        let evr2 = if total_variance > 1e-24 {
            ev2 / total_variance
        } else {
            0.0
        };

        let coords: Vec<[f64; 2]> = centered
            .iter()
            .map(|row| {
                let x = row.iter().zip(&pc1).map(|(a, b)| a * b).sum::<f64>();
                let y = row.iter().zip(&pc2).map(|(a, b)| a * b).sum::<f64>();
                [x, y]
            })
            .collect();

        Pca2dResult {
            eigenvalues: [ev1, ev2],
            total_variance,
            explained_variance_ratio: [evr1, evr2],
            components: [pc1, pc2],
            coords,
        }
    }

    /// Project all indexed embeddings to 2D via exact PCA + K-Means++ clustering.
    pub fn project_2d_and_cluster(&self, num_clusters: usize) -> Vec<ClusterPoint2D> {
        let n = self.items.len();
        if n == 0 || self.items[0].vector.is_empty() {
            return Vec::new();
        }
        let pca = self.compute_pca_2d();
        let clusters = kmeans_plus_plus(&self.items, num_clusters.clamp(1, n));

        (0..n)
            .map(|i| ClusterPoint2D {
                index: i,
                x: pca.coords[i][0] as f32,
                y: pca.coords[i][1] as f32,
                cluster_id: clusters[i],
                label: self.items[i].label.clone(),
                start_sec: self.items[i].start_sec,
            })
            .collect()
    }

    pub fn save_json(&self, path: &Path) -> AiResult<()> {
        let s = serde_json::to_string(self)?;
        std::fs::write(path, s).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    pub fn load_json(path: &Path) -> AiResult<Self> {
        let s = std::fs::read_to_string(path).map_err(|source| AiError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(serde_json::from_str(&s)?)
    }
}

fn normalize_l2(v: &mut [f32]) {
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Dimension mismatch is not a partial cosine: score 0, never truncate.
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn canonicalize_sign(v: &mut [f64]) {
    if let Some((_, &best)) = v
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
    {
        if best < 0.0 {
            for x in v.iter_mut() {
                *x = -*x;
            }
        }
    }
}

/// Exact cyclic Jacobi eigendecomposition of an `m x m` symmetric matrix `a` (row-major).
/// Returns `(eigenvalues, eigenvectors_row_major)` where column `k` of `vecs` is eigenvector `k`.
fn jacobi_symmetric_eigen(a: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mat = a.to_vec();
    let mut vecs = vec![0.0_f64; m * m];
    for i in 0..m {
        vecs[i * m + i] = 1.0;
    }
    if m <= 1 {
        return (if m == 1 { vec![mat[0]] } else { Vec::new() }, vecs);
    }

    let max_sweeps = 64usize;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = mat[p * m + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-15 {
                    continue;
                }
                let app = mat[p * m + p];
                let aqq = mat[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                mat[p * m + p] = app - t * apq;
                mat[q * m + q] = aqq + t * apq;
                mat[p * m + q] = 0.0;
                mat[q * m + p] = 0.0;

                for r in 0..m {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = mat[r * m + p];
                    let arq = mat[r * m + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    mat[r * m + p] = nrp;
                    mat[p * m + r] = nrp;
                    mat[r * m + q] = nrq;
                    mat[q * m + r] = nrq;
                }
                for r in 0..m {
                    let vrp = vecs[r * m + p];
                    let vrq = vecs[r * m + q];
                    vecs[r * m + p] = c * vrp - s * vrq;
                    vecs[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }

    let vals = (0..m).map(|i| mat[i * m + i]).collect();
    (vals, vecs)
}

fn power_iteration_pc(
    centered: &[Vec<f64>],
    d: usize,
    deflate_vec: Option<&[f64]>,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, f64) {
    let mut v: Vec<f64> = (0..d)
        .map(|i| ((i as f64 * std::f64::consts::GOLDEN_RATIO).sin() + 0.13) / (d as f64).sqrt())
        .collect();
    if let Some(prev) = deflate_vec {
        let ov: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
        for j in 0..d {
            v[j] -= ov * prev[j];
        }
    }
    let init_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if init_norm > 1e-15 {
        for x in &mut v {
            *x /= init_norm;
        }
    }
    let mut last_eig = 0.0_f64;
    for _ in 0..max_iters {
        // Compute w = X^T (X v)
        let mut w = vec![0.0_f64; d];
        for row in centered {
            let proj: f64 = row.iter().zip(&v).map(|(a, b)| a * b).sum();
            for j in 0..d {
                w[j] += proj * row[j];
            }
        }
        if let Some(prev) = deflate_vec {
            let overlap: f64 = w.iter().zip(prev).map(|(a, b)| a * b).sum();
            for j in 0..d {
                w[j] -= overlap * prev[j];
            }
        }
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-15 {
            return (vec![0.0; d], 0.0);
        }
        for x in &mut w {
            *x /= norm;
        }
        if let Some(prev) = deflate_vec {
            let overlap: f64 = w.iter().zip(prev).map(|(a, b)| a * b).sum();
            for j in 0..d {
                w[j] -= overlap * prev[j];
            }
            let n2 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n2 > 1e-15 {
                for x in &mut w {
                    *x /= n2;
                }
            }
        }
        let cos_sim = w.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>().abs();
        v = w;
        last_eig = norm;
        if (1.0 - cos_sim) < tol {
            break;
        }
    }
    // Exact Rayleigh quotient ||X v||^2
    let eig: f64 = centered
        .iter()
        .map(|row| {
            let p: f64 = row.iter().zip(&v).map(|(a, b)| a * b).sum();
            p * p
        })
        .sum();
    (v, if eig.is_finite() { eig } else { last_eig })
}

fn kmeans_plus_plus(items: &[EmbeddingItem], k: usize) -> Vec<usize> {
    let n = items.len();
    if k <= 1 || n <= 1 {
        return vec![0; n];
    }
    let d = items[0].vector.len();
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    centroids.push(items[0].vector.clone());

    // Deterministic farthest-first K-Means++ seeding
    while centroids.len() < k {
        let mut best_i = 0usize;
        let mut best_dist = -1.0f32;
        for (i, it) in items.iter().enumerate() {
            let min_d = centroids
                .iter()
                .map(|c| 1.0 - dot(&it.vector, c))
                .fold(f32::INFINITY, f32::min);
            if min_d > best_dist {
                best_dist = min_d;
                best_i = i;
            }
        }
        centroids.push(items[best_i].vector.clone());
    }

    let mut assign = vec![0usize; n];
    for _ in 0..15 {
        let mut changed = false;
        for (i, it) in items.iter().enumerate() {
            let best_c = centroids
                .iter()
                .enumerate()
                .max_by(|a, b| dot(&it.vector, a.1).total_cmp(&dot(&it.vector, b.1)))
                .map(|(c, _)| c)
                .unwrap_or(0);
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut sums = vec![vec![0.0f32; d]; k];
        let mut counts = vec![0usize; k];
        for (i, &c) in assign.iter().enumerate() {
            counts[c] += 1;
            for j in 0..d.min(items[i].vector.len()) {
                sums[c][j] += items[i].vector[j];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                normalize_l2(&mut sums[c]);
                centroids[c] = sums[c].clone();
            } else {
                // Re-seed an empty cluster at the worst-served point
                // instead of leaving a stale centroid forever.
                let mut worst_i = 0usize;
                let mut worst_sim = f32::INFINITY;
                for (i, it) in items.iter().enumerate() {
                    let s = dot(&it.vector, &centroids[assign[i]]);
                    if s < worst_sim {
                        worst_sim = s;
                        worst_i = i;
                    }
                }
                centroids[c] = items[worst_i].vector.clone();
            }
        }
    }
    assign
}

#[cfg(test)]
mod sim_tests {
    use super::*;
    fn item(label: &str, v: Vec<f32>) -> EmbeddingItem {
        EmbeddingItem {
            id: 0,
            label: label.into(),
            source_file: "a.wav".into(),
            start_sec: 0.0,
            end_sec: 1.0,
            low_freq_hz: 0.0,
            high_freq_hz: 1.0,
            vector: v,
        }
    }
    #[test]
    fn similarity_edge_cases() {
        let mut idx = SimilarityIndex::new();
        assert!(idx.search_top_k(&[1.0, 0.0], 3).is_empty());
        idx.add(item("x", vec![1.0, 0.0]));
        idx.add(item("dup", vec![1.0, 0.0]));
        idx.add(item("nan", vec![f32::NAN, 0.0]));
        let hits = idx.search_top_k(&[1.0, 0.0], 3);
        assert!((hits[0].cosine_similarity - 1.0).abs() < 1e-6);
        assert!(idx.search_top_k(&[0.0, 0.0], 3).is_empty(), "zero query");
        assert!(
            idx.search_top_k(&[1.0, 0.0, 0.0], 3)
                .iter()
                .all(|h| h.cosine_similarity == 0.0),
            "dim mismatch scores 0"
        );
        let pts = idx.project_2d_and_cluster(2);
        assert_eq!(pts.len(), 3);
        assert!(pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
    }

    #[test]
    fn compute_pca_2d_is_orthogonal_and_conserves_variance() {
        let mut idx = SimilarityIndex::new();
        // Create 20 normalized vectors in R^6 with clear rank-2 structure + small noise
        for k in 0..20 {
            let a = ((k as f32) - 9.5) * 0.2;
            let b = (((k * 7) % 11) as f32 - 5.0) * 0.1;
            idx.add(item(
                "c",
                vec![1.0 + a, 0.5 * a + b, -0.3 * b, 0.2 * a, 0.1 * b, 0.05],
            ));
        }
        let pca = idx.compute_pca_2d();
        assert_eq!(pca.coords.len(), 20);
        assert!(pca.eigenvalues[0] >= pca.eigenvalues[1]);
        assert!(pca.eigenvalues[1] >= 0.0);
        assert!(pca.total_variance >= pca.eigenvalues[0] + pca.eigenvalues[1] - 1e-12);
        let dot12: f64 = pca.components[0]
            .iter()
            .zip(&pca.components[1])
            .map(|(a, b)| a * b)
            .sum();
        assert!(dot12.abs() < 1e-12, "PC1·PC2 = {dot12} not orthogonal");
        let n1: f64 = pca.components[0].iter().map(|v| v * v).sum::<f64>().sqrt();
        let n2: f64 = pca.components[1].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((n1 - 1.0).abs() < 1e-12 && (n2 - 1.0).abs() < 1e-12);
        assert!(pca.explained_variance_ratio[0] + pca.explained_variance_ratio[1] <= 1.0 + 1e-12);
    }
}
