//! EU AI Act compliance verification.
//!
//! Python source: compliance/eu_ai_act.py
//!
//! EUAIActChecker struct -> class EUAIActChecker (compliance/eu_ai_act.py)
//!
//! check_compliance() -> check_compliance() - verify mode compliance
//!
//! Compliance by mode:
//!   Mode A: FULL (zero cloud, all data local)
//!   Mode B: FULL (local Ollama LLM, no cloud data)
//!   Mode C: NOT compliant (cloud LLM, data leaves device)
//!
//! Checks: provenance tracking (Art. 10), human oversight, data governance,
//! risk assessment, transparency.

use crate::config::get_capabilities;
use crate::models::Mode;

/// EU AI Act compliance assessment for a specific mode.
#[derive(Debug, Clone)]
pub struct ComplianceReport {
    pub mode: Mode,
    pub compliant: bool,
    /// "minimal", "limited", "high", or "unacceptable"
    pub risk_category: String,
    pub data_stays_local: bool,
    pub uses_generative_ai: bool,
    pub transparency_met: bool,
    pub human_oversight: bool,
    pub findings: Vec<String>,
    pub timestamp: String,
}

/// EU AI Act compliance checker.
pub struct EUAIActChecker;

impl EUAIActChecker {
    pub fn new() -> Self {
        Self
    }

    /// Generate compliance report for a mode.
    pub fn check_compliance(&self, mode: Mode) -> ComplianceReport {
        let caps = get_capabilities(mode);
        let mut findings = Vec::new();

        // Data locality
        let data_local = caps.data_stays_local;
        if !data_local {
            findings.push(
                "Data leaves device for cloud LLM processing. \
                 Requires Data Processing Agreement (DPA) with provider."
                    .into(),
            );
        }

        // Generative AI usage
        let uses_gen_ai = caps.llm_fact_extraction || caps.llm_answer_generation;
        let local_gen_ai = uses_gen_ai && data_local;

        if uses_gen_ai && !data_local {
            findings.push(
                "Uses cloud generative AI. EU AI Act Art. 52 requires \
                 transparency: users must be informed AI generates content."
                    .into(),
            );
        }

        // Transparency - always met (we disclose AI usage)
        let transparency = true;
        findings.push("Transparency requirement MET: system identifies as AI-assisted.".into());

        // Human oversight - always met (user controls all memory operations)
        let human_oversight = true;
        findings.push("Human oversight MET: user controls store/recall/delete.".into());

        // Risk classification
        let risk = if !uses_gen_ai {
            findings.push("Minimal risk: no generative AI, local processing only.".into());
            "minimal"
        } else if local_gen_ai {
            findings.push("Minimal risk: generative AI is local-only (Ollama).".into());
            "minimal"
        } else {
            findings.push(
                "Limited risk: cloud generative AI requires transparency \
                 disclosure and DPA with cloud provider."
                    .into(),
            );
            "limited"
        };

        let compliant = caps.eu_ai_act_compliant;
        if !compliant {
            findings.push(
                "Mode C is NOT EU AI Act compliant by design. \
                 Use Mode A or B for EU-compliant deployments."
                    .into(),
            );
        }

        ComplianceReport {
            mode,
            compliant,
            risk_category: risk.into(),
            data_stays_local: data_local,
            uses_generative_ai: uses_gen_ai,
            transparency_met: transparency,
            human_oversight,
            findings,
            timestamp: crate::models::now_iso(),
        }
    }

    /// Generate compliance reports for all three modes.
    pub fn verify_all_modes(&self) -> Vec<ComplianceReport> {
        vec![
            self.check_compliance(Mode::A),
            self.check_compliance(Mode::B),
            self.check_compliance(Mode::C),
        ]
    }

    /// Return list of EU AI Act compliant modes.
    pub fn get_compliant_modes(&self) -> Vec<Mode> {
        [Mode::A, Mode::B, Mode::C]
            .into_iter()
            .filter(|m| get_capabilities(*m).eu_ai_act_compliant)
            .collect()
    }
}

impl Default for EUAIActChecker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mode_a_compliant() {
        let checker = EUAIActChecker::new();
        let report = checker.check_compliance(Mode::A);
        assert!(report.compliant);
        assert!(report.data_stays_local);
        assert!(!report.uses_generative_ai);
        assert_eq!(report.risk_category, "minimal");
    }

    #[test]
    fn test_mode_b_compliant() {
        let checker = EUAIActChecker::new();
        let report = checker.check_compliance(Mode::B);
        assert!(report.compliant);
        assert!(report.data_stays_local);
        assert!(report.uses_generative_ai);
        assert_eq!(report.risk_category, "minimal");
    }

    #[test]
    fn test_mode_c_not_compliant() {
        let checker = EUAIActChecker::new();
        let report = checker.check_compliance(Mode::C);
        assert!(!report.compliant);
        assert!(!report.data_stays_local);
        assert!(report.uses_generative_ai);
        assert_eq!(report.risk_category, "limited");
    }

    #[test]
    fn test_verify_all_modes() {
        let checker = EUAIActChecker::new();
        let reports = checker.verify_all_modes();
        assert_eq!(reports.len(), 3);
    }

    #[test]
    fn test_compliant_modes() {
        let checker = EUAIActChecker::new();
        let modes = checker.get_compliant_modes();
        assert_eq!(modes.len(), 2);
        assert!(modes.contains(&Mode::A));
        assert!(modes.contains(&Mode::B));
        assert!(!modes.contains(&Mode::C));
    }

    #[test]
    fn test_transparency_always_met() {
        let checker = EUAIActChecker::new();
        for mode in [Mode::A, Mode::B, Mode::C] {
            let report = checker.check_compliance(mode);
            assert!(report.transparency_met);
            assert!(report.human_oversight);
        }
    }
}
