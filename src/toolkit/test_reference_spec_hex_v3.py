"""
test_reference_spec_hex_v3.py
=============================
Contract tests for ReferenceSpec v1 credibility and claim ceilings.
"""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from reference_spec_hex_v3 import (
    ClaimCeiling,
    ConvergenceAxis,
    ConvergenceStudy,
    EvidenceCheck,
    EvidenceStatus,
    ReferenceKind,
    ReferenceSpec,
    RefinementLevel,
    UncertaintyKind,
    UncertaintyStatement,
)


def pass_check(ref: str) -> EvidenceCheck:
    return EvidenceCheck(EvidenceStatus.PASS, evidence_ref=ref)


def na_check(reason: str) -> EvidenceCheck:
    return EvidenceCheck(
        EvidenceStatus.NOT_APPLICABLE,
        rationale=reason,
    )


def three_level_study(axis: ConvergenceAxis) -> ConvergenceStudy:
    return ConvergenceStudy(
        axis=axis,
        quantity_of_interest="drag_coefficient",
        levels=(
            RefinementLevel("fine", 0.25, 0.9710),
            RefinementLevel("medium", 0.5, 0.9670),
            RefinementLevel("coarse", 1.0, 0.9510),
        ),
        evidence_ref=f"results/{axis.value}_convergence.json",
        observed_order=2.0,
        fine_grid_relative_error_estimate=0.0012,
        asymptotic_range_checked=True,
    )


class TestEvidenceCheck(unittest.TestCase):
    def test_pass_requires_evidence_reference(self) -> None:
        with self.assertRaisesRegex(ValueError, "evidence_ref"):
            EvidenceCheck(EvidenceStatus.PASS)

    def test_not_applicable_requires_rationale(self) -> None:
        with self.assertRaisesRegex(ValueError, "rationale"):
            EvidenceCheck(EvidenceStatus.NOT_APPLICABLE)

    def test_fail_requires_rationale(self) -> None:
        with self.assertRaisesRegex(ValueError, "rationale"):
            EvidenceCheck(EvidenceStatus.FAIL)


class TestConvergenceStudy(unittest.TestCase):
    def test_observed_order_requires_three_levels(self) -> None:
        with self.assertRaisesRegex(ValueError, "three"):
            ConvergenceStudy(
                axis=ConvergenceAxis.SPATIAL,
                quantity_of_interest="drag_coefficient",
                levels=(
                    RefinementLevel("fine", 0.5, 1.0),
                    RefinementLevel("coarse", 1.0, 1.1),
                ),
                evidence_ref="results/two_grid.json",
                observed_order=2.0,
            )

    def test_observed_order_is_recomputed_from_levels(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match"):
            ConvergenceStudy(
                axis=ConvergenceAxis.SPATIAL,
                quantity_of_interest="drag_coefficient",
                levels=(
                    RefinementLevel("fine", 0.25, 0.9710),
                    RefinementLevel("medium", 0.5, 0.9670),
                    RefinementLevel("coarse", 1.0, 0.9510),
                ),
                evidence_ref="results/false_order.json",
                observed_order=1.0,
            )

    def test_observed_order_rejects_oscillatory_or_unequal_ratio_levels(self) -> None:
        with self.assertRaisesRegex(ValueError, "monotone"):
            ConvergenceStudy(
                axis=ConvergenceAxis.SPATIAL,
                quantity_of_interest="drag_coefficient",
                levels=(
                    RefinementLevel("fine", 0.25, 1.00),
                    RefinementLevel("medium", 0.5, 1.10),
                    RefinementLevel("coarse", 1.0, 1.05),
                ),
                evidence_ref="results/oscillatory.json",
                observed_order=2.0,
            )
        with self.assertRaisesRegex(ValueError, "equal refinement ratios"):
            ConvergenceStudy(
                axis=ConvergenceAxis.SPATIAL,
                quantity_of_interest="drag_coefficient",
                levels=(
                    RefinementLevel("fine", 0.2, 1.00),
                    RefinementLevel("medium", 0.5, 1.04),
                    RefinementLevel("coarse", 1.0, 1.20),
                ),
                evidence_ref="results/unequal_ratio.json",
                observed_order=2.0,
            )

    def test_asymptotic_claim_requires_three_levels(self) -> None:
        with self.assertRaisesRegex(ValueError, "three"):
            ConvergenceStudy(
                axis=ConvergenceAxis.SPATIAL,
                quantity_of_interest="drag_coefficient",
                levels=(
                    RefinementLevel("fine", 0.5, 1.0),
                    RefinementLevel("coarse", 1.0, 1.1),
                ),
                evidence_ref="results/two_grid.json",
                asymptotic_range_checked=True,
            )

    def test_level_ids_must_be_unique(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            ConvergenceStudy(
                axis=ConvergenceAxis.SPATIAL,
                quantity_of_interest="drag_coefficient",
                levels=(
                    RefinementLevel("same", 0.5, 1.0),
                    RefinementLevel("same", 1.0, 1.1),
                ),
                evidence_ref="results/duplicate_ids.json",
            )

    def test_levels_must_be_finest_to_coarsest(self) -> None:
        with self.assertRaisesRegex(ValueError, "finest-to-coarsest"):
            ConvergenceStudy(
                axis=ConvergenceAxis.SPATIAL,
                quantity_of_interest="drag_coefficient",
                levels=(
                    RefinementLevel("coarse", 1.0, 1.1),
                    RefinementLevel("fine", 0.5, 1.0),
                ),
                evidence_ref="results/reversed.json",
            )


class TestReferenceClaimCeiling(unittest.TestCase):
    def test_numerical_reference_defaults_to_comparison_only(self) -> None:
        reference = ReferenceSpec(
            reference_id="solver/unverified",
            kind=ReferenceKind.NUMERICAL,
            context_of_use="steady external-flow regression",
            quantity_of_interest="drag_coefficient",
        )
        self.assertEqual(
            reference.claim_ceiling(),
            ClaimCeiling.COMPARISON_ONLY,
        )

    def test_verified_numerical_reference_requires_full_evidence(self) -> None:
        reference = ReferenceSpec(
            reference_id="solver/verified",
            kind=ReferenceKind.NUMERICAL,
            context_of_use="steady external-flow regression",
            quantity_of_interest="drag_coefficient",
            code_verification=pass_check("results/code_verification.log"),
            spatial_verification=pass_check(
                "results/spatial_convergence.json"
            ),
            temporal_verification=na_check("steady-state reference"),
            iterative_verification=pass_check(
                "results/iterative_convergence.log"
            ),
            spatial_study=three_level_study(ConvergenceAxis.SPATIAL),
            numerical_uncertainty=UncertaintyStatement(
                UncertaintyKind.ABSOLUTE,
                0.0012,
                "results/numerical_uncertainty.json",
            ),
        )
        self.assertEqual(
            reference.claim_ceiling(),
            ClaimCeiling.VERIFIED_NUMERICAL_REFERENCE,
        )

        payload = reference.to_dict()
        self.assertEqual(
            payload["claim_ceiling"],
            "verified_numerical_reference",
        )
        self.assertEqual(
            len(payload["spatial_study"]["levels"]),
            3,
        )

    def test_all_solution_axes_not_applicable_is_not_promoted(self) -> None:
        reference = ReferenceSpec(
            reference_id="solver/all-na",
            kind=ReferenceKind.NUMERICAL,
            context_of_use="algebraic reference comparison",
            quantity_of_interest="drag_coefficient",
            code_verification=pass_check("results/code.log"),
            spatial_verification=na_check("no spatial discretization"),
            temporal_verification=na_check("steady algebraic problem"),
            iterative_verification=na_check("closed-form linear solve"),
            numerical_uncertainty=UncertaintyStatement(
                UncertaintyKind.ABSOLUTE,
                0.001,
                "results/u.json",
            ),
        )
        self.assertEqual(
            reference.claim_ceiling(),
            ClaimCeiling.COMPARISON_ONLY,
        )

    def test_three_raw_levels_without_convergence_assessment_do_not_promote(self) -> None:
        raw_study = ConvergenceStudy(
            axis=ConvergenceAxis.SPATIAL,
            quantity_of_interest="drag_coefficient",
            levels=(
                RefinementLevel("fine", 0.25, 0.971),
                RefinementLevel("medium", 0.5, 0.969),
                RefinementLevel("coarse", 1.0, 0.963),
            ),
            evidence_ref="results/raw_three_level.json",
        )
        reference = ReferenceSpec(
            reference_id="solver/raw-three-level",
            kind=ReferenceKind.NUMERICAL,
            context_of_use="steady external-flow regression",
            quantity_of_interest="drag_coefficient",
            code_verification=pass_check("results/code.log"),
            spatial_verification=pass_check("results/spatial.log"),
            temporal_verification=na_check("steady"),
            iterative_verification=na_check("direct solve"),
            spatial_study=raw_study,
            numerical_uncertainty=UncertaintyStatement(
                UncertaintyKind.ABSOLUTE,
                0.01,
                "results/u.json",
            ),
        )
        self.assertEqual(
            reference.claim_ceiling(),
            ClaimCeiling.COMPARISON_ONLY,
        )

    def test_passed_spatial_check_without_study_is_not_promoted(self) -> None:
        reference = ReferenceSpec(
            reference_id="solver/no-study",
            kind=ReferenceKind.NUMERICAL,
            context_of_use="steady external-flow regression",
            quantity_of_interest="drag_coefficient",
            code_verification=pass_check("results/code.log"),
            spatial_verification=pass_check("results/spatial.log"),
            temporal_verification=na_check("steady"),
            iterative_verification=na_check("direct linear solve"),
            numerical_uncertainty=UncertaintyStatement(
                UncertaintyKind.ABSOLUTE,
                0.01,
                "results/u.json",
            ),
        )
        self.assertEqual(
            reference.claim_ceiling(),
            ClaimCeiling.COMPARISON_ONLY,
        )

    def test_two_level_study_does_not_support_verified_ceiling(self) -> None:
        two_level = ConvergenceStudy(
            axis=ConvergenceAxis.SPATIAL,
            quantity_of_interest="drag_coefficient",
            levels=(
                RefinementLevel("fine", 0.5, 1.0),
                RefinementLevel("coarse", 1.0, 1.1),
            ),
            evidence_ref="results/two_grid.json",
        )
        reference = ReferenceSpec(
            reference_id="solver/two-level",
            kind=ReferenceKind.NUMERICAL,
            context_of_use="steady external-flow regression",
            quantity_of_interest="drag_coefficient",
            code_verification=pass_check("results/code.log"),
            spatial_verification=pass_check("results/spatial.log"),
            temporal_verification=na_check("steady"),
            iterative_verification=na_check("direct solve"),
            spatial_study=two_level,
            numerical_uncertainty=UncertaintyStatement(
                UncertaintyKind.ABSOLUTE,
                0.02,
                "results/u.json",
            ),
        )
        self.assertEqual(
            reference.claim_ceiling(),
            ClaimCeiling.COMPARISON_ONLY,
        )

    def test_failed_verification_caps_numerical_reference(self) -> None:
        reference = ReferenceSpec(
            reference_id="solver/failed",
            kind=ReferenceKind.NUMERICAL,
            context_of_use="steady external-flow regression",
            quantity_of_interest="drag_coefficient",
            code_verification=EvidenceCheck(
                EvidenceStatus.FAIL,
                rationale="manufactured-solution convergence failed",
            ),
            spatial_verification=pass_check("results/spatial.log"),
            temporal_verification=na_check("steady"),
            iterative_verification=na_check("direct solve"),
            spatial_study=three_level_study(ConvergenceAxis.SPATIAL),
            numerical_uncertainty=UncertaintyStatement(
                UncertaintyKind.ABSOLUTE,
                0.01,
                "results/u.json",
            ),
        )
        self.assertEqual(
            reference.claim_ceiling(),
            ClaimCeiling.COMPARISON_ONLY,
        )

    def test_analytic_oracle_requires_oracle_verification(self) -> None:
        weak = ReferenceSpec(
            reference_id="analytic/unverified",
            kind=ReferenceKind.ANALYTIC,
            context_of_use="linear manufactured benchmark",
            quantity_of_interest="state",
        )
        self.assertEqual(
            weak.claim_ceiling(),
            ClaimCeiling.COMPARISON_ONLY,
        )

        strong = ReferenceSpec(
            reference_id="analytic/verified",
            kind=ReferenceKind.ANALYTIC,
            context_of_use="linear manufactured benchmark",
            quantity_of_interest="state",
            oracle_verification=pass_check(
                "spec/analytic_solution_derivation.md"
            ),
        )
        self.assertEqual(
            strong.claim_ceiling(),
            ClaimCeiling.MATHEMATICAL_ORACLE,
        )

    def test_experimental_data_requires_measurement_uncertainty(self) -> None:
        weak = ReferenceSpec(
            reference_id="experiment/no-u",
            kind=ReferenceKind.EXPERIMENTAL,
            context_of_use="wind-tunnel validation point",
            quantity_of_interest="drag_coefficient",
        )
        self.assertEqual(
            weak.claim_ceiling(),
            ClaimCeiling.COMPARISON_ONLY,
        )

        strong = ReferenceSpec(
            reference_id="experiment/with-u",
            kind=ReferenceKind.EXPERIMENTAL,
            context_of_use="wind-tunnel validation point",
            quantity_of_interest="drag_coefficient",
            measurement_uncertainty=UncertaintyStatement(
                UncertaintyKind.ABSOLUTE,
                0.003,
                "results/measurement_uncertainty.json",
            ),
        )
        self.assertEqual(
            strong.claim_ceiling(),
            ClaimCeiling.VALIDATION_DATA_WITH_UNCERTAINTY,
        )

    def test_wrong_study_axis_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "spatial axis"):
            ReferenceSpec(
                reference_id="solver/wrong-axis",
                kind=ReferenceKind.NUMERICAL,
                context_of_use="transient benchmark",
                quantity_of_interest="drag_coefficient",
                spatial_study=three_level_study(
                    ConvergenceAxis.TEMPORAL
                ),
            )

    def test_study_quantity_must_match_reference(self) -> None:
        study = ConvergenceStudy(
            axis=ConvergenceAxis.SPATIAL,
            quantity_of_interest="lift_coefficient",
            levels=(
                RefinementLevel("fine", 0.25, 0.8),
                RefinementLevel("medium", 0.5, 0.79),
                RefinementLevel("coarse", 1.0, 0.76),
            ),
            evidence_ref="results/lift_grid.json",
        )
        with self.assertRaisesRegex(ValueError, "quantity_of_interest"):
            ReferenceSpec(
                reference_id="solver/mismatch",
                kind=ReferenceKind.NUMERICAL,
                context_of_use="steady external-flow regression",
                quantity_of_interest="drag_coefficient",
                spatial_study=study,
            )


def verified_kwargs(**changes: object) -> dict:
    """A transient numerical reference with complete evidence; each test removes one part."""
    kwargs = dict(
        reference_id="solver/transient",
        kind=ReferenceKind.NUMERICAL,
        context_of_use="transient external-flow regression",
        quantity_of_interest="drag_coefficient",
        code_verification=pass_check("results/code.log"),
        spatial_verification=pass_check("results/space.json"),
        temporal_verification=pass_check("results/time.json"),
        iterative_verification=pass_check("results/iter.log"),
        spatial_study=three_level_study(ConvergenceAxis.SPATIAL),
        temporal_study=three_level_study(ConvergenceAxis.TEMPORAL),
        numerical_uncertainty=UncertaintyStatement(UncertaintyKind.ABSOLUTE, 0.0012, "results/u.json"),
    )
    kwargs.update(changes)
    return kwargs


class TestClaimCeilingOneMissingPiece(unittest.TestCase):
    """Gaps found by scripts/operator_mutants.py on 2026-12-23: 70 of 206 mutants survived here.

    The gravest one promoted a reference whose spatial check had FAILED, because every
    older negative case lacked more than one piece of evidence at once.
    """

    def test_complete_evidence_is_the_positive_control(self) -> None:
        self.assertIs(ReferenceSpec(**verified_kwargs()).claim_ceiling(), ClaimCeiling.VERIFIED_NUMERICAL_REFERENCE)

    def test_each_single_missing_piece_caps_the_ceiling(self) -> None:
        failed = EvidenceCheck(EvidenceStatus.FAIL, rationale="order not reached")
        cases = [(name, bad)
                 for name in ("code_verification", "spatial_verification", "temporal_verification",
                              "iterative_verification")
                 for bad in (failed, EvidenceCheck())]
        cases += [("spatial_study", None), ("temporal_study", None), ("numerical_uncertainty", None)]
        for name, bad in cases:
            with self.subTest(field=name, value=getattr(bad, "status", None)):
                spec = ReferenceSpec(**verified_kwargs(**{name: bad}))
                self.assertIs(spec.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)
                self.assertEqual(spec.to_dict()["claim_ceiling"], "comparison_only")

    def test_not_applicable_axis_with_a_study_is_contradictory(self) -> None:
        spec = ReferenceSpec(**verified_kwargs(temporal_verification=na_check("steady")))
        self.assertIs(spec.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)

    def test_unknown_kind_never_exceeds_comparison(self) -> None:
        # __post_init__ refuses it; the last line of claim_ceiling is the second barrier.
        spec = ReferenceSpec(**verified_kwargs())
        object.__setattr__(spec, "kind", "something_new")
        self.assertIs(spec.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)


class TestFieldContracts(unittest.TestCase):
    def test_wrong_types_are_refused_by_name(self) -> None:
        level = RefinementLevel("fine", 0.25, 1.0)
        other = RefinementLevel("medium", 0.5, 2.0)
        study = dict(axis=ConvergenceAxis.SPATIAL, quantity_of_interest="q", levels=(level, other), evidence_ref="r")
        cases = (
            (lambda: EvidenceCheck("pass", evidence_ref="r"), TypeError, "status must be"),
            (lambda: EvidenceCheck(EvidenceStatus.PASS, evidence_ref=3), ValueError, "evidence_ref must be"),
            (lambda: EvidenceCheck(EvidenceStatus.PASS, evidence_ref="  "), ValueError, "evidence_ref must be"),
            (lambda: EvidenceCheck(EvidenceStatus.FAIL, rationale=""), ValueError, "rationale must be"),
            (lambda: RefinementLevel(" ", 1.0, 1.0), ValueError, "level_id must be"),
            (lambda: RefinementLevel("a", True, 1.0), TypeError, "characteristic_size must be a real"),
            (lambda: RefinementLevel("a", "1", 1.0), TypeError, "characteristic_size must be a real"),
            (lambda: RefinementLevel("a", 0.0, 1.0), ValueError, "characteristic_size must be > 0"),
            (lambda: RefinementLevel("a", -1.0, 1.0), ValueError, "characteristic_size must be > 0"),
            (lambda: RefinementLevel("a", 1.0, float("nan")), ValueError, "quantity_value must be finite"),
            (lambda: ConvergenceStudy(**{**study, "axis": "spatial"}), TypeError, "axis must be"),
            (lambda: ConvergenceStudy(**{**study, "quantity_of_interest": ""}), ValueError, "quantity_of_interest"),
            (lambda: ConvergenceStudy(**{**study, "evidence_ref": ""}), ValueError, "evidence_ref"),
            (lambda: ConvergenceStudy(**{**study, "levels": [level, other]}), TypeError, "levels must be a tuple"),
            (lambda: ConvergenceStudy(**{**study, "levels": (level,)}), ValueError, "at least two levels"),
            (lambda: ConvergenceStudy(**{**study, "levels": (level, "medium")}), TypeError, "only RefinementLevel"),
            (lambda: ConvergenceStudy(**{**study, "observed_order": 0.0}), ValueError, "observed_order must be > 0"),
            (lambda: ConvergenceStudy(**{**study, "fine_grid_relative_error_estimate": -0.1}), ValueError, ">= 0"),
            (lambda: ConvergenceStudy(**{**study, "asymptotic_range_checked": 1}), TypeError, "must be bool"),
            (lambda: UncertaintyStatement("absolute", 1.0, "r"), TypeError, "kind must be"),
            (lambda: UncertaintyStatement(UncertaintyKind.ABSOLUTE, -1.0, "r"), ValueError, "uncertainty value"),
            (lambda: UncertaintyStatement(UncertaintyKind.ABSOLUTE, 1.0, ""), ValueError, "evidence_ref"),
        )
        for i, (build, exc, text) in enumerate(cases):
            with self.subTest(case=i, text=text), self.assertRaisesRegex(exc, text):
                build()

    def test_reference_spec_fields_are_refused_by_name(self) -> None:
        temporal, spatial = three_level_study(ConvergenceAxis.TEMPORAL), three_level_study(ConvergenceAxis.SPATIAL)
        lift = ConvergenceStudy(ConvergenceAxis.TEMPORAL, "lift", temporal.levels, "r")
        for name, bad, exc, text in (
            ("reference_id", " ", ValueError, "reference_id"),
            ("kind", "numerical", TypeError, "kind must be"),
            ("context_of_use", "", ValueError, "context_of_use"),
            ("quantity_of_interest", "", ValueError, "quantity_of_interest must be"),
            ("iterative_verification", "pass", TypeError, "must be EvidenceCheck"),
            ("spatial_study", "study", TypeError, "spatial_study must be"),
            ("temporal_study", "study", TypeError, "temporal_study must be"),
            ("temporal_study", spatial, ValueError, "temporal axis"),
            ("temporal_study", lift, ValueError, "temporal_study quantity_of_interest"),
            ("numerical_uncertainty", 0.1, TypeError, "numerical_uncertainty must be"),
            ("measurement_uncertainty", 0.1, TypeError, "measurement_uncertainty must be"),
        ):
            with self.subTest(field=name, text=text), self.assertRaisesRegex(exc, text):
                ReferenceSpec(**verified_kwargs(**{name: bad}))

    def test_equal_sizes_are_not_a_refinement(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly"):
            ConvergenceStudy(ConvergenceAxis.SPATIAL, "q",
                             (RefinementLevel("a", 0.5, 1.0), RefinementLevel("b", 0.5, 2.0)), "r")

    def test_zero_is_a_valid_error_estimate_and_uncertainty(self) -> None:
        self.assertEqual(UncertaintyStatement(UncertaintyKind.ABSOLUTE, 0, "r").value, 0.0)

    def test_values_are_normalised(self) -> None:
        check = EvidenceCheck(EvidenceStatus.PASS, evidence_ref=" r ", rationale=" why ")
        self.assertEqual((check.evidence_ref, check.rationale), ("r", "why"))
        level = RefinementLevel(" fine ", 1, 2)
        self.assertEqual((level.level_id, level.characteristic_size, level.quantity_value), ("fine", 1.0, 2.0))
        self.assertIs(type(level.characteristic_size), float)
        self.assertIs(type(level.quantity_value), float)
        study = ConvergenceStudy(ConvergenceAxis.SPATIAL, " q ", (
            RefinementLevel("f", 1, 0), RefinementLevel("m", 2, 1), RefinementLevel("c", 4, 3)), " r ",
            observed_order=1, fine_grid_relative_error_estimate=0)
        self.assertEqual((study.quantity_of_interest, study.evidence_ref), ("q", "r"))
        self.assertIs(type(study.observed_order), float)
        self.assertIs(type(study.fine_grid_relative_error_estimate), float)
        stated = UncertaintyStatement(UncertaintyKind.ABSOLUTE, 1, " r ")
        self.assertEqual(stated.evidence_ref, "r")
        self.assertIs(type(stated.value), float)
        spec = ReferenceSpec(**verified_kwargs(reference_id=" id ", context_of_use=" c ",
                                               quantity_of_interest=" drag_coefficient "))
        self.assertEqual((spec.reference_id, spec.context_of_use, spec.quantity_of_interest),
                         ("id", "c", "drag_coefficient"))

    def test_records_are_frozen(self) -> None:
        spec = ReferenceSpec(**verified_kwargs())
        for obj, name in ((spec, "kind"), (spec.code_verification, "status"), (spec.spatial_study, "observed_order"),
                          (spec.spatial_study.levels[0], "quantity_value"), (spec.numerical_uncertainty, "value")):
            with self.subTest(type=type(obj).__name__), self.assertRaises(FrozenInstanceError):
                setattr(obj, name, getattr(obj, name))

    def test_to_dict_carries_the_evidence(self) -> None:
        got = ReferenceSpec(**verified_kwargs(
            iterative_verification=EvidenceCheck(EvidenceStatus.PASS, "results/iter.log", "tol 1e-12"))).to_dict()
        self.assertEqual(got["iterative_verification"],
                         {"status": "pass", "evidence_ref": "results/iter.log", "rationale": "tol 1e-12"})
        self.assertEqual(got["oracle_verification"],
                         {"status": "not_assessed", "evidence_ref": None, "rationale": None})
        self.assertEqual(got["numerical_uncertainty"],
                         {"kind": "absolute", "value": 0.0012, "evidence_ref": "results/u.json"})
        self.assertIsNone(got["measurement_uncertainty"])
        self.assertEqual(got["temporal_study"]["axis"], "temporal")
        self.assertEqual(got["temporal_study"]["levels"][0],
                         {"level_id": "fine", "characteristic_size": 0.25, "quantity_value": 0.9710})


class TestObservedOrder(unittest.TestCase):
    @staticmethod
    def study(values: tuple, order: float, sizes: tuple = (1.0, 2.0, 4.0, 8.0)) -> ConvergenceStudy:
        levels = tuple(RefinementLevel(str(i), h, v) for i, (h, v) in enumerate(zip(sizes, values)))
        return ConvergenceStudy(ConvergenceAxis.SPATIAL, "q", levels, "r", observed_order=order)

    def test_only_the_three_finest_levels_count(self) -> None:
        # Differences 1, 2 -> p = 1 on the finest three; the fourth level alone would say otherwise.
        self.assertEqual(self.study((0.0, 1.0, 3.0, 100.0), 1.0).observed_order, 1.0)

    def test_falling_values_converge_as_well(self) -> None:
        self.assertEqual(self.study((9.0, 8.0, 4.0), 2.0).observed_order, 2.0)

    def test_small_differences_are_monotone_too(self) -> None:
        # Both signs of d below 1.0: a sign test against 1.0 instead of 0.0 would misjudge them.
        self.assertEqual(self.study((0.0, 0.25, 1.25), 2.0).observed_order, 2.0)
        for values in ((0.0, 0.5, -1.5), (0.0, -0.5, 1.5), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, -1.0, -1.0)):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "monotone, non-degenerate"):
                self.study(values, 2.0)

    def test_nonpositive_or_infinite_recomputed_order_is_refused(self) -> None:
        for values in ((0.0, 1.0, 2.0), (0.0, 2.0, 3.0), (0.0, 1e-320, 1e300)):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "recomputed observed_order"):
                self.study(values, 1.0)

    def test_order_below_one_is_valid(self) -> None:
        self.assertEqual(self.study((0.0, 1.0, 3.0), 0.5, sizes=(1.0, 4.0, 16.0)).observed_order, 0.5)

    def test_tolerances_are_the_documented_ones(self) -> None:
        self.study((0.0, 1.0, 5.0), 2.0 * (1 + 0.9e-9))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.study((0.0, 1.0, 5.0), 2.0 * (1 + 1.5e-9))
        self.study((0.0, 1.0, 5.0), 2.0, sizes=(1.0, 2.0, 4.0 * (1 + 0.5e-10)))
        with self.assertRaisesRegex(ValueError, "equal refinement ratios"):
            self.study((0.0, 1.0, 5.0), 2.0, sizes=(1.0, 2.0, 4.0 * (1 + 1.5e-10)))


if __name__ == "__main__":
    unittest.main()
