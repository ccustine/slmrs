//! Sheaf cohomology for contradiction detection at encoding time.
//!
//! Python source: math/sheaf.py
//!
//! SheafChecker struct -> class SheafConsistencyChecker (math/sheaf.py)
//!
//! Key methods:
//!   check_contradiction() -> check_consistency() - coboundary operator on edge
//!
//! Coboundary formula: delta_0 f(e) = R_b * emb_b - R_a * emb_a
//! Restriction maps are edge-type specific:
//!   - Entity edges: non-trivial (amplify disagreement along max-difference axis)
//!   - Temporal edges: identity (scalar multiples cancel, tolerance for state changes)
//!
//! Constants:
//!   TEMPORAL_TOLERANCE -> TEMPORAL_TOLERANCE in math/sheaf.py (0.15)

use crate::models::EdgeType;

const EPS: f64 = 1e-12;

/// Temporal tolerance: fraction of coboundary norm below which temporal
/// edges are NOT flagged as contradictions (legitimate state changes).
/// SYNC: must match TEMPORAL_TOLERANCE in Python math/sheaf.py
pub const TEMPORAL_TOLERANCE: f64 = 0.15;

// ---------------------------------------------------------------------------
// Result type
// ---------------------------------------------------------------------------

/// Detected contradiction between two facts.
#[derive(Debug, Clone)]
pub struct ContradictionResult {
    pub fact_id_a: String,
    pub fact_id_b: String,
    pub severity: f64,
    pub edge_type: EdgeType,
    pub description: String,
}

// ---------------------------------------------------------------------------
// SheafChecker
// ---------------------------------------------------------------------------

/// Sheaf consistency checker for contradiction detection at encoding time.
pub struct SheafChecker {
    pub threshold: f64,
}

impl SheafChecker {
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold: threshold.clamp(0.0, 2.0),
        }
    }

    /// Check for contradiction between two embeddings connected by an edge.
    pub fn check_contradiction(
        &self,
        emb_a: &[f64],
        emb_b: &[f64],
        edge_type: EdgeType,
    ) -> Option<ContradictionResult> {
        let dim = emb_a.len();
        if dim == 0 || dim != emb_b.len() {
            return None;
        }

        // Compute restriction maps
        let r_a = restriction_map(emb_a, edge_type, emb_b);
        let r_b = restriction_map(emb_b, edge_type, emb_a);

        // Apply restriction maps: R * emb (matrix-vector product)
        let r_a_emb = mat_vec_mul(&r_a, emb_a, dim);
        let r_b_emb = mat_vec_mul(&r_b, emb_b, dim);

        // Coboundary
        let coboundary_vec = coboundary(&r_a_emb, &r_b_emb);

        // Severity
        let sev = severity(&coboundary_vec, &r_a_emb, &r_b_emb);

        if sev > self.threshold {
            Some(ContradictionResult {
                fact_id_a: String::new(),
                fact_id_b: String::new(),
                severity: sev.min(1.0),
                edge_type,
                description: format!(
                    "Sheaf coboundary {:.3} > {:.2} along {} edge",
                    sev,
                    self.threshold,
                    edge_type.as_str()
                ),
            })
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Restriction maps
// ---------------------------------------------------------------------------

/// Edge-type-specific restriction map.
///
/// Entity edges use non-trivial maps that AMPLIFY the disagreement
/// along the axis of maximum difference between embeddings:
///   R = 0.7*I + 0.3 * outer(diff, diff) / ||diff||^2
///
/// All other edge types use the identity restriction.
///
/// Returns a flat Vec representing a dim x dim row-major matrix.
pub fn restriction_map(embedding: &[f64], edge_type: EdgeType, diff_ref: &[f64]) -> Vec<f64> {
    let dim = embedding.len();

    match edge_type {
        EdgeType::Entity => {
            if diff_ref.len() != dim {
                return identity_matrix(dim);
            }

            // diff = embedding - diff_ref
            let mut diff = vec![0.0; dim];
            for i in 0..dim {
                diff[i] = embedding[i] - diff_ref[i];
            }

            let norm_sq = dot(&diff, &diff).max(EPS);

            // R = 0.7*I + 0.3 * outer(diff, diff) / norm_sq
            let mut mat = vec![0.0; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let identity_part = if i == j { 0.7 } else { 0.0 };
                    let outer_part = 0.3 * diff[i] * diff[j] / norm_sq;
                    mat[i * dim + j] = identity_part + outer_part;
                }
            }
            mat
        }
        _ => identity_matrix(dim),
    }
}

/// Coboundary operator: delta_0 f(e) = R_b emb_b - R_a emb_a.
///
/// Takes the already-restricted embeddings (R_a * emb_a, R_b * emb_b).
pub fn coboundary(r_a_emb: &[f64], r_b_emb: &[f64]) -> Vec<f64> {
    debug_assert_eq!(r_a_emb.len(), r_b_emb.len());
    let mut result = vec![0.0; r_a_emb.len()];
    for i in 0..result.len() {
        result[i] = r_b_emb[i] - r_a_emb[i];
    }
    result
}

/// Normalized severity: ||coboundary|| / (||R_a emb_a|| + ||R_b emb_b||).
///
/// Returns a value in [0, ~2]. Near 0 = agree; near 1+ = strong disagreement.
pub fn severity(coboundary_vec: &[f64], r_a_emb: &[f64], r_b_emb: &[f64]) -> f64 {
    let res_norm = norm(coboundary_vec);
    let denom = norm(r_a_emb) + norm(r_b_emb) + EPS;
    res_norm / denom
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn identity_matrix(dim: usize) -> Vec<f64> {
    let mut mat = vec![0.0; dim * dim];
    for i in 0..dim {
        mat[i * dim + i] = 1.0;
    }
    mat
}

/// Row-major matrix * vector multiplication.
fn mat_vec_mul(mat: &[f64], vec_in: &[f64], dim: usize) -> Vec<f64> {
    let mut result = vec![0.0; dim];
    for i in 0..dim {
        let mut sum = 0.0;
        for j in 0..dim {
            sum += mat[i * dim + j] * vec_in[j];
        }
        result[i] = sum;
    }
    result
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identical_embeddings_no_contradiction() {
        let checker = SheafChecker::new(0.7);
        let emb = vec![0.5, 0.3, -0.1, 0.8];
        let result = checker.check_contradiction(&emb, &emb, EdgeType::Semantic);
        assert!(result.is_none(), "identical embeddings should not contradict");
    }

    #[test]
    fn test_opposite_embeddings_contradiction() {
        let checker = SheafChecker::new(0.3);
        let emb_a = vec![1.0, 0.0, 0.0];
        let emb_b = vec![-1.0, 0.0, 0.0];
        let result = checker.check_contradiction(&emb_a, &emb_b, EdgeType::Semantic);
        assert!(result.is_some(), "opposite embeddings should contradict");
    }

    #[test]
    fn test_severity_range() {
        let r_a_emb = vec![1.0, 0.0, 0.0];
        let r_b_emb = vec![-1.0, 0.0, 0.0];
        let cb = coboundary(&r_a_emb, &r_b_emb);
        let s = severity(&cb, &r_a_emb, &r_b_emb);
        // ||[-2,0,0]|| / (1 + 1) = 2/2 = 1.0
        assert!((s - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_entity_restriction_map_amplifies() {
        let emb_a = vec![1.0, 0.0, 0.0];
        let emb_b = vec![0.0, 0.0, 0.0];
        let r = restriction_map(&emb_a, EdgeType::Entity, &emb_b);
        // For entity edge with diff = [1,0,0], outer = [[1,0,0],[0,0,0],[0,0,0]]
        // R = 0.7*I + 0.3 * outer = [[1.0, 0, 0], [0, 0.7, 0], [0, 0, 0.7]]
        assert!((r[0] - 1.0).abs() < 1e-10); // [0,0] = 0.7 + 0.3
        assert!((r[4] - 0.7).abs() < 1e-10); // [1,1] = 0.7
    }
}
