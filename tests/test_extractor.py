"""Shared evidence checks; standalone rule-based extraction is retired."""

import unittest

import src.extractor as evidence_helpers
from src.extractor import (
    PATTERNS,
    _documented_no_value,
    _find_all_matches,
    _has_uncertainty,
    _issue_priority,
    _make_evidence,
    _negation_evidence,
    _normalize_value,
    _resolve_current_matches,
)
from src.schemas import DocumentationStatus, QAIssue, QAIssueType


class TestEvidenceSupport(unittest.TestCase):
    def test_standalone_rule_models_are_removed(self):
        for name in ("baseline_extract", "evidence_first_extract", "_extract"):
            self.assertFalse(hasattr(evidence_helpers, name))

    def test_evidence_is_an_exact_end_exclusive_slice(self):
        report = "Tumor size: 3.2 cm."
        start = report.index("3.2")
        span = _make_evidence(report, start, start + len("3.2 cm"))
        self.assertEqual(span.text, "3.2 cm")
        self.assertEqual(report[span.start_offset:span.end_offset], span.text)
        for offsets in ((-1, 5), (5, 5), (6, 2), (0, len(report) + 1)):
            self.assertIsNone(_make_evidence(report, *offsets))

    def test_negative_node_counts_do_not_supply_a_pn_category(self):
        report = "Eight nodes are negative for metastasis (0/8)."
        self.assertEqual(_find_all_matches(report, PATTERNS["pathological_n_category"]), [])

    def test_tumor_size_does_not_supply_a_pt_category(self):
        report = "Invasive adenocarcinoma. Tumor size: 2.0 cm."
        self.assertEqual(_find_all_matches(report, PATTERNS["pathological_t_category"]), [])

    def test_invalid_stage_subcategories_do_not_match_valid_prefixes(self):
        for field, text in (
            ("pathological_t_category", "pT2c pT3a pT5 pT1abc"),
            ("pathological_n_category", "pN0a pN1b pN4 pN12"),
        ):
            self.assertEqual(_find_all_matches(text, PATTERNS[field]), [])

    def test_pn0_and_pnx_remain_distinct_explicit_values(self):
        for value in ("pN0", "pNX"):
            matches = _find_all_matches(f"Pathological N category: {value}.", PATTERNS["pathological_n_category"])
            self.assertEqual({_normalize_value("pathological_n_category", match[1]) for match in matches}, {value})

    def test_no_nodes_and_explicitly_not_documented_are_distinct(self):
        cases = (
            ("No regional lymph nodes were submitted for evaluation.", DocumentationStatus.CANNOT_BE_ASSIGNED),
            ("Pathological N category: not documented.", DocumentationStatus.NOT_DOCUMENTED),
        )
        for report, expected in cases:
            status, evidence, _ = _documented_no_value("pathological_n_category", report)
            self.assertEqual(status, expected)
            self.assertIsNotNone(evidence)
            self.assertEqual(report[evidence.start_offset:evidence.end_offset], evidence.text)

    def test_missing_evidence_does_not_manufacture_a_span(self):
        status, evidence, _ = _documented_no_value("pathological_n_category", "No staging information here.")
        self.assertEqual(status, DocumentationStatus.NOT_DOCUMENTED)
        self.assertIsNone(evidence)

    def test_explicit_unassignable_pt_and_negated_measurement_have_evidence(self):
        cases = (
            ("pathological_t_category", "Pathological T category cannot be assigned because no invasive tumor is identified.", DocumentationStatus.CANNOT_BE_ASSIGNED),
            ("tumor_size", "No invasive tumor is identified for measurement.", DocumentationStatus.NEGATED),
        )
        for field, report, expected in cases:
            status, evidence, _ = _documented_no_value(field, report)
            self.assertEqual(status, expected)
            self.assertIsNotNone(evidence)
            self.assertEqual(report[evidence.start_offset:evidence.end_offset], evidence.text)

    def test_revised_final_mentions_supersede_preliminary_matches(self):
        report = (
            "PRELIMINARY DIAGNOSIS:\nTumor size: 2.8 cm. Pathological T category: pT1c.\n"
            "REVISED FINAL DIAGNOSIS:\nTumor size: 4.1 cm. Pathological T category: pT2b."
        )
        for field, current_value, old_value in (
            ("tumor_size", "4.1 cm", "2.8 cm"),
            ("pathological_t_category", "pT2b", "pT1c"),
        ):
            current, superseded = _resolve_current_matches(report, _find_all_matches(report, PATTERNS[field]))
            self.assertEqual({_normalize_value(field, match[1]) for match in current}, {current_value})
            self.assertEqual({_normalize_value(field, match[1]) for match in superseded}, {old_value})

    def test_inline_amended_from_mention_is_historical(self):
        report = "Pathological T category: pT2b (amended from pT1c)."
        current, superseded = _resolve_current_matches(report, _find_all_matches(report, PATTERNS["pathological_t_category"]))
        self.assertEqual({match[1] for match in current}, {"pT2b"})
        self.assertEqual({match[1] for match in superseded}, {"pT1c"})

    def test_unrelated_addendum_does_not_supersede_values(self):
        report = "FINAL DIAGNOSIS:\nTumor size: 2.1 cm.\nADDENDUM:\nA stain confirms the diagnosis."
        current, superseded = _resolve_current_matches(report, _find_all_matches(report, PATTERNS["tumor_size"]))
        self.assertEqual({_normalize_value("tumor_size", match[1]) for match in current}, {"2.1 cm"})
        self.assertEqual(superseded, [])

    def test_unresolved_alternative_measurements_remain_available_for_validation(self):
        report = "Tumor measures 3.2 cm. Tumor measures 4.0 cm."
        current, superseded = _resolve_current_matches(report, _find_all_matches(report, PATTERNS["tumor_size"]))
        self.assertEqual({_normalize_value("tumor_size", match[1]) for match in current}, {"3.2 cm", "4.0 cm"})
        self.assertEqual(superseded, [])
        for _, _, start, end in current:
            self.assertIn(report[start:end], ("Tumor measures 3.2 cm", "Tumor measures 4.0 cm"))

    def test_margin_measurement_cannot_support_tumor_size(self):
        report = "Closest surgical margin measures 0.2 cm."
        self.assertEqual(_find_all_matches(report, PATTERNS["tumor_size"]), [])

    def test_synoptic_wording_can_anchor_a_classifier_predicted_value(self):
        reports = (
            ("histologic_diagnosis", "Histologic type: Squamous cell carcinoma, keratinizing", "Squamous cell carcinoma, keratinizing"),
            ("histologic_diagnosis", "Histologic type: BASALOID SQUAMOUS CELL CARCINOMA", "Basaloid squamous cell carcinoma"),
            ("tumor_size", "Tumor size\nGreatest dimension of tumor: 4.6 cm", "4.6 cm"),
            ("tumor_size", "Tumor Size:\nGreatest diameter:\n3.3cm", "3.3 cm"),
        )
        for field, report, expected in reports:
            normalized = {_normalize_value(field, match[1]) for match in _find_all_matches(report, PATTERNS[field])}
            self.assertIn(expected, normalized)

    def test_multiplication_symbol_retains_the_first_tumour_measurement(self):
        report = (
            "FINAL DIAGNOSIS:\nInvasive adenocarcinoma, acinar pattern.\n"
            "Tumour size: 3.20 × 2.10 × 0.80 cm.\n"
            "Bronchial margin clearance: 1.0 cm."
        )
        field = "tumor_size"
        matches = _find_all_matches(report, PATTERNS[field])
        self.assertEqual({_normalize_value(field, match[1]) for match in matches}, {"3.20 cm"})
        self.assertTrue(all(report[start:end] == evidence for evidence, _, start, end in matches))

    def test_explicit_stage_retains_tnm_suffixes_and_source_casing(self):
        report = (
            "SYNOPTIC REPORT:\nPathological T category: PT1MI.\n"
            "Pathological N category: pnX.\nClinical stage at presentation: cT1 cN0."
        )
        for field, value, documented in (
            ("pathological_t_category", "pT1mi", "PT1MI"),
            ("pathological_n_category", "pNX", "pnX"),
        ):
            with self.subTest(field=field):
                matches = _find_all_matches(report, PATTERNS[field])
                self.assertEqual({_normalize_value(field, match[1]) for match in matches}, {value})
                self.assertTrue(any(report[start:end] == documented for _, _, start, end in matches))

    def test_revised_nodal_stage_retains_the_replaced_category_as_historical(self):
        report = (
            "STAGING:\nPathological N category: pN0.\n"
            "ADDENDUM:\nPathological N category was revised from pN0 to pN1 "
            "after review of the nodal tissue."
        )
        field = "pathological_n_category"
        current, historical = _resolve_current_matches(report, _find_all_matches(report, PATTERNS[field]))
        self.assertEqual({value for _, value, _, _ in current}, {"pN1"})
        self.assertEqual({value for _, value, _, _ in historical}, {"pN0"})

    def test_negation_span_contains_actual_denial(self):
        report = "No evidence of invasive squamous cell carcinoma is identified."
        value = "invasive squamous cell carcinoma"
        start = report.index(value)
        span = _negation_evidence("histologic_diagnosis", value, report, start, start + len(value))
        self.assertIsNotNone(span)
        self.assertTrue(span.text.startswith("No evidence of"))
        self.assertEqual(report[span.start_offset:span.end_offset], span.text)

    def test_uncertainty_requires_explicit_qualifier(self):
        for context in ("Tumor size: approximately 1.8 cm.", "pT1b (provisional)", "Classification remains uncertain."):
            self.assertTrue(_has_uncertainty(context))
        self.assertFalse(_has_uncertainty("Tumor size: 1.8 cm. Pathological T category: pT1b."))

    def test_priority_tracks_conflicting_and_missing_high_impact_fields(self):
        for issue_type, severity in ((QAIssueType.CONFLICTING, "high"), (QAIssueType.MISSING, "high")):
            issue = QAIssue(issue_type=issue_type, variable_name="histologic_diagnosis", description="Review required.", severity=severity)
            priority, reason = _issue_priority([issue])
            self.assertEqual(priority, "high")
            self.assertIn("histologic_diagnosis", reason)


if __name__ == "__main__":
    unittest.main()
