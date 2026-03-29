//! Weighted Reciprocal Rank Fusion (RRF) for multi-channel result merging.
//!
//! Python source: retrieval/fusion.py
//!
//! weighted_rrf() -> weighted_rrf() (retrieval/fusion.py)
//!
//! Single-pass RRF with configurable k (default 60).
//! Fuses ranked lists from semantic, BM25, entity_graph, and temporal channels.
//! Each channel's contribution is scaled by its weight from ChannelWeights config.

use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// FusionResult
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct FusionResult {
    pub fact_id: String,
    pub fused_score: f64,
    pub channel_ranks: HashMap<String, usize>,
    pub channel_scores: HashMap<String, f64>,
}

// ---------------------------------------------------------------------------
// Weighted RRF
// ---------------------------------------------------------------------------

/// Fuse ranked lists via Weighted Reciprocal Rank Fusion.
///
/// `channels`: channel_name -> [(fact_id, score)] sorted desc.
/// `weights`: channel_name -> weight multiplier.
/// `k`: RRF smoothing constant (60 for diverse retrieval).
/// `max_rank_penalty`: Rank assigned to absent documents.
pub fn weighted_rrf(
    channels: &HashMap<String, Vec<(String, f64)>>,
    weights: &HashMap<String, f64>,
    k: usize,
    max_rank_penalty: usize,
) -> Vec<FusionResult> {
    assert!(k > 0, "k must be positive");

    // Build rank and score maps per channel
    let mut rank_maps: HashMap<&str, HashMap<&str, usize>> = HashMap::new();
    let mut score_maps: HashMap<&str, HashMap<&str, f64>> = HashMap::new();

    for (ch, ranked) in channels {
        let mut ranks = HashMap::new();
        let mut scores = HashMap::new();
        for (i, (fid, sc)) in ranked.iter().enumerate() {
            ranks.insert(fid.as_str(), i + 1);
            scores.insert(fid.as_str(), *sc);
        }
        rank_maps.insert(ch.as_str(), ranks);
        score_maps.insert(ch.as_str(), scores);
    }

    // Collect all fact IDs
    let mut all_ids: HashSet<&str> = HashSet::new();
    for ranked in channels.values() {
        for (fid, _) in ranked {
            all_ids.insert(fid.as_str());
        }
    }

    // Compute fused scores
    let mut results: Vec<FusionResult> = Vec::with_capacity(all_ids.len());
    for fid in all_ids {
        let mut fused = 0.0;
        let mut ch_ranks: HashMap<String, usize> = HashMap::new();
        let mut ch_scores: HashMap<String, f64> = HashMap::new();

        for ch in channels.keys() {
            let w = weights.get(ch.as_str()).copied().unwrap_or(1.0);
            let rank = rank_maps
                .get(ch.as_str())
                .and_then(|m| m.get(fid))
                .copied()
                .unwrap_or(max_rank_penalty);
            let score = score_maps
                .get(ch.as_str())
                .and_then(|m| m.get(fid))
                .copied()
                .unwrap_or(0.0);

            ch_ranks.insert(ch.clone(), rank);
            ch_scores.insert(ch.clone(), score);
            fused += w / (k as f64 + rank as f64);
        }

        results.push(FusionResult {
            fact_id: fid.to_string(),
            fused_score: fused,
            channel_ranks: ch_ranks,
            channel_scores: ch_scores,
        });
    }

    results.sort_by(|a, b| b.fused_score.partial_cmp(&a.fused_score).unwrap_or(std::cmp::Ordering::Equal));
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_channel_rrf() {
        let mut channels = HashMap::new();
        channels.insert("semantic".into(), vec![
            ("f1".into(), 0.9),
            ("f2".into(), 0.5),
        ]);
        let weights = HashMap::from([("semantic".into(), 1.0)]);
        let results = weighted_rrf(&channels, &weights, 60, 1000);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].fact_id, "f1");
        assert!(results[0].fused_score > results[1].fused_score);
    }

    #[test]
    fn test_multi_channel_fusion() {
        let mut channels = HashMap::new();
        channels.insert("semantic".into(), vec![
            ("f1".into(), 0.9),
            ("f2".into(), 0.5),
        ]);
        channels.insert("bm25".into(), vec![
            ("f2".into(), 3.0),
            ("f3".into(), 1.0),
        ]);
        let weights = HashMap::from([
            ("semantic".into(), 1.0),
            ("bm25".into(), 1.0),
        ]);
        let results = weighted_rrf(&channels, &weights, 60, 1000);
        assert_eq!(results.len(), 3);
        // f2 should be top since it appears in both channels
        assert_eq!(results[0].fact_id, "f2");
    }
}
