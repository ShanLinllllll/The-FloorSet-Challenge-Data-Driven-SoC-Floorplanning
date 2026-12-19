from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "FloorSet" / "iccad2026contest"))
import numpy as np
import torch
from scipy.optimize import OptimizeResult
from baseline_optimizer import (
    MyOptimizer,
    _anchor_axes,
    _outline_trials,
    _prefer_distinct_trial,
    _retry_loose_layout,
    _select_outline,
)
from baseline_solver.core import (
    Problem,
    _best_cavity,
    _cavity_wire,
    _outline_bounds,
    _reserve_perimeter,
    anchor_trial,
    bbox,
    cut_free_rectangles,
    feasible,
    incident_wire,
    legalize,
    metrics,
    pack_outline,
    place_block,
    soft_counts,
)
from baseline_solver.search import (
    BaselineConfig,
    Rows,
    _anchor_side,
    _edge_exchange,
    _extend_wire,
    _forecast_switch,
    _separate_edges,
    _shape_rows,
    _slot_permutation,
    _swap_deltas,
    _wire_exchanges,
    _wire_gradient,
    anneal,
    compact,
    compact_axis,
    compact_joint,
    forecast_area_ratio,
    group_contacts,
    improves_compaction,
    refine_wire,
    screening_score,
)
import iccad2026_evaluate as official


def inputs(areas, constraints=None, targets=None, edges=None, pins=None, external=None):
    n = len(areas)
    return dict(
        block_count=n,
        area_targets=torch.tensor(areas, dtype=torch.float64),
        b2b_connectivity=torch.tensor(edges or [], dtype=torch.float64).reshape(-1, 3),
        p2b_connectivity=torch.tensor(external or [], dtype=torch.float64).reshape(-1, 3),
        pins_pos=torch.tensor(pins or [], dtype=torch.float64).reshape(-1, 2),
        constraints=torch.tensor(constraints if constraints is not None else [[0] * 5] * n),
        target_positions=torch.tensor(
            targets if targets is not None else [[-1.0] * 4] * n, dtype=torch.float64
        ),
    )


class CompactionGuardTests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem.from_inputs(**inputs([1, 1]))

    @staticmethod
    def layout(ratio):
        # Unit squares, with the gap chosen to give the requested area ratio.
        return np.array([[0.0, 0.0, 1.0, 1.0], [2 * ratio - 1, 0.0, 1.0, 1.0]])

    def test_forecast_extrapolates_only_removable_whitespace(self):
        self.assertAlmostEqual(forecast_area_ratio(1.22, 1.12), 1.02 + 0.1 / 16)
        self.assertAlmostEqual(forecast_area_ratio(1.30, 1.20, 1.10), 1.10 + 0.1 / 16)
        for initial, preview in [(1.02, 1.01), (1.0, 1.0), (1.08, 1.08), (1.08, 1.15)]:
            self.assertEqual(forecast_area_ratio(initial, preview), preview)

    def test_forecast_limits_and_reversed_ranking(self):
        seeds = [metrics(self.problem, self.layout(r)) for r in (1.20, 1.32)]
        previews = [metrics(self.problem, self.layout(r)) for r in (1.17, 1.185)]
        for v in previews:
            v["hpwl"] = 100.0
        log = {}
        self.assertTrue(_forecast_switch(self.problem, seeds, previews, 0, log))
        self.assertTrue(_forecast_switch(self.problem, seeds[::-1], previews[::-1], 1, log))
        self.assertEqual(log["previous_winner"], 1)
        for change, reason in (
            (dict(hpwl=102.1), "wire_limit"),
            (dict(soft_counts=dict(boundary=0, grouping=1, mib=0)), "soft_limit"),
            (dict(objective=previews[0]["objective"] * 1.03), "objective_limit"),
        ):
            trial = [previews[0], dict(previews[1], **change)]
            self.assertFalse(_forecast_switch(self.problem, seeds, trial, 0, log))
            self.assertEqual(log["decision"], reason)
        self.assertFalse(_forecast_switch(self.problem, seeds, previews, 1, log))
        self.assertEqual(log["decision"], "low_gain")

    def test_inherited_head_start_cannot_pay_for_more_wire(self):
        seeds = [metrics(self.problem, self.layout(r)) for r in (1.15, 1.13)]
        previews = [metrics(self.problem, self.layout(r)) for r in (1.13, 1.107)]
        previews[0]["hpwl"], previews[1]["hpwl"] = 100.0, 100.5
        log = {}
        self.assertFalse(_forecast_switch(self.problem, seeds, previews, 0, log))
        self.assertEqual(log["decision"], "wire_limit")
        self.assertAlmostEqual(log["extra_shrinkage"], 0.003)
        self.assertAlmostEqual(log["wire_allowance"], 0.003)
        previews[1]["hpwl"] = 100.2
        self.assertTrue(_forecast_switch(self.problem, seeds, previews, 0, log))

    def test_measured_guard_checks_wire_area_objective_and_each_contact_type(self):
        current = metrics(self.problem, self.layout(1.15))
        current.update(hpwl=100.0, soft_counts=dict(boundary=1, grouping=0, mib=0))
        good = metrics(self.problem, self.layout(1.10))
        good["hpwl"] = 102.0
        self.assertTrue(improves_compaction(current, good))
        for change in [
            dict(bbox_area=current["bbox_area"]),
            dict(objective=current["objective"]),
            dict(hpwl=102.001),
            dict(soft_counts=dict(boundary=0, grouping=1, mib=0)),
        ]:
            self.assertFalse(improves_compaction(current, dict(good, **change)))

    def run_trial(self, follow, enabled=True, remaining=None, polished=None):
        log = {}
        clock = [0.0]
        calls = []
        steps = iter([(1.17, 0), (1.185, 2), *follow])

        def refine(problem, layout, deadline, step):
            calls.append((step, layout))
            ratio, moved = next(steps)
            if remaining is not None and len(calls) == 3:
                clock[0] = deadline - remaining
            return self.layout(ratio), "accepted", moved

        def polish(problem, layout, deadline, **kwargs):
            if kwargs.get("polish") and polished is not None:
                return self.layout(polished), "accepted"
            return layout, "no_improvement"

        with (
            patch.object(BaselineConfig, "use_refinement", return_value=True),
            patch("baseline_solver.search.time.perf_counter", side_effect=lambda: clock[0]),
            patch("baseline_solver.search._refined_step", side_effect=refine),
            patch("baseline_solver.search.compact_joint", side_effect=polish),
        ):
            result, statuses = compact(
                self.problem,
                self.layout(1.20),
                BaselineConfig(lp_passes=5, guard_compaction=enabled),
                1.0,
                alternative=self.layout(1.32),
                refinement=log,
            )
        return result, statuses, log, calls

    def test_faster_shrinking_candidate_must_confirm_gain(self):
        result, _, log, calls = self.run_trial([(1.14, 2), (1.11, 0)])
        self.assertEqual(log["forecast"]["decision"], "switch")
        self.assertTrue(log["alternative_selected"])
        np.testing.assert_array_equal(calls[2][1], self.layout(1.185))
        np.testing.assert_array_equal(result, self.layout(1.11))

    def test_late_area_regression_keeps_last_confirmed_pass(self):
        result, statuses, log, _ = self.run_trial([(1.14, 2), (1.11, 0)], polished=1.18)
        self.assertEqual(log["forecast"]["discarded_passes"], 1)
        self.assertIsNone(log["polish"])
        self.assertEqual(statuses, ["accepted"] * 3 + ["no_improvement"])
        np.testing.assert_array_equal(result, self.layout(1.11))

    def test_unconfirmed_switch_resumes_first_preview_without_extending_pass_cap(self):
        result, statuses, log, calls = self.run_trial([(1.18, 2), (1.175, 0), (1.10, 0), (1.05, 0)])
        self.assertEqual(log["forecast"]["decision"], "rollback")
        self.assertEqual(log["forecast"]["discarded_passes"], 3)
        self.assertFalse(log["alternative_selected"])
        self.assertEqual(log["reassigned"], [0, 0, 0])
        self.assertEqual([i for i, _ in calls], [0, 0, 1, 2, 1, 2])
        np.testing.assert_array_equal(calls[4][1], self.layout(1.17))
        self.assertEqual(statuses, ["accepted"] * 3)
        np.testing.assert_array_equal(result, self.layout(1.05))

    def test_expiry_during_switch_returns_last_safe_preview(self):
        result, statuses, log, _ = self.run_trial([(1.18, 2)], remaining=0)
        self.assertEqual(statuses, ["accepted"])
        self.assertEqual(log["forecast"]["decision"], "rollback")
        self.assertFalse(log["alternative_selected"])
        np.testing.assert_array_equal(result, self.layout(1.17))

    def test_confirmed_switch_skips_unaffordable_last_pass(self):
        result, statuses, log, calls = self.run_trial([(1.14, 2)], remaining=0.045)
        self.assertEqual(len(calls), 3)
        self.assertTrue(log["alternative_selected"])
        self.assertEqual(statuses, ["accepted", "accepted"])
        np.testing.assert_array_equal(result, self.layout(1.14))

    def test_disabled_guard_keeps_original_screening_choice(self):
        _, _, log, calls = self.run_trial([(1.14, 0), (1.11, 0)], enabled=False)
        self.assertNotIn("forecast", log)
        self.assertFalse(log["alternative_selected"])
        np.testing.assert_array_equal(calls[2][1], self.layout(1.17))

    def test_retry_requires_time_space_and_a_spare_packing_attempt(self):
        with patch("baseline_optimizer.pack_outline") as pack:
            for attempts, deadline, area in [(10, np.inf, 1.2), (9, 0, 1.2), (8, np.inf, 1.09)]:
                stats = dict(attempted=attempts, completed=5, selected={})
                self.assertIsNone(
                    _retry_loose_layout(
                        self.problem,
                        None,
                        None,
                        BaselineConfig(),
                        deadline,
                        stats,
                        {},
                        self.layout(area),
                    )
                )
                self.assertEqual(stats["attempted"], attempts)
            pack.assert_not_called()

    def test_retry_keeps_finished_incumbent_unless_measured_gain_is_real(self):
        for ratio, accepted in [(1.18, False), (1.06, True)]:
            outline = dict(attempted=9, completed=4, selected={"area_factor": 1.185})
            log = {}
            seed = self.layout(1.25)
            with (
                patch("baseline_optimizer.pack_outline", return_value=seed),
                patch(
                    "baseline_optimizer.compact", return_value=(self.layout(ratio), ["accepted"])
                ) as lp,
            ):
                result = _retry_loose_layout(
                    self.problem,
                    None,
                    None,
                    BaselineConfig(),
                    np.inf,
                    outline,
                    log,
                    self.layout(1.15),
                )
            self.assertEqual(lp.call_args.args[2].lp_passes, 6)
            self.assertEqual(outline["attempted"], 10)
            self.assertEqual(outline["completed"], 5)
            self.assertEqual(log["retry"]["accepted"], accepted)
            self.assertEqual(result is not None, accepted)
            self.assertEqual(outline["selected"]["area_factor"], 1.25 if accepted else 1.185)
            if accepted:
                self.assertIs(result[0], seed)
                np.testing.assert_array_equal(result[1], self.layout(ratio))

    def test_failed_retry_leaves_original_outline_and_lp_history_intact(self):
        stats = dict(attempted=8, completed=5, selected={"area_factor": 1.185})
        log = {"alternative_selected": True, "reassigned": [3], "polish": "accepted"}
        with patch("baseline_optimizer.pack_outline", return_value=None):
            fallback = _retry_loose_layout(
                self.problem, None, None, BaselineConfig(), np.inf, stats, log, self.layout(1.20)
            )
        self.assertIsNone(fallback)
        self.assertFalse(log["retry"]["accepted"])
        self.assertTrue(log["alternative_selected"])
        self.assertEqual(log["reassigned"], [3])
        self.assertEqual(log["polish"], "accepted")
        self.assertEqual(stats, dict(attempted=9, completed=5, selected={"area_factor": 1.185}))

    def test_batched_separations_preserve_sparse_row_order(self):
        batch, scalar = Rows(), Rows()
        for rows in (batch, scalar):
            rows.add([(0, -1)], 2)
        batch.separate(np.array([3, 1, 6]), np.array([2, 4, 0]))
        for a, b in [(3, 2), (1, 4), (6, 0)]:
            scalar.add([(a, 1), (b, -1)], 0)
        self.assertEqual(vars(batch), vars(scalar))


class SparseLPTests(unittest.TestCase):
    def test_direct_csr_preserves_duplicate_terms_and_empty_rows(self):
        rows = Rows()
        self.assertEqual(rows.matrix(4), (None, None))
        rows.add([(2, 4), (0, 3), (2, -1)], 7)
        rows.add([], 2)
        rows.separate(np.array([1, 3]), np.array([0, 1]))
        matrix, rhs = rows.matrix(4)
        self.assertTrue(matrix.has_canonical_format)
        np.testing.assert_array_equal(
            matrix.toarray(), [[3, 0, 3, 0], [0, 0, 0, 0], [-1, 1, 0, 0], [0, -1, 0, 1]]
        )
        np.testing.assert_array_equal(rhs, [7, 2, 0, 0])

    def test_transitive_separations_still_protect_every_nearby_pair(self):
        # Staggered rows include corner ties, large gaps and long chains.
        edges = np.array([[x, y, x + 1, y + 1] for y in (0, 1, 4) for x in (0, 1, 2, 3, 6)], float)
        n = len(edges)
        dx = edges[None, :, 0] - edges[:, None, 2]
        dy = edges[None, :, 1] - edges[:, None, 3]
        for radius in (0.0, 1.0, 10.0):
            rows = Rows()
            exposed = _separate_edges(edges, radius, rows)
            columns = np.asarray(rows.c).reshape(-1, 2)
            for axis, gap, preference in (
                (0, dx, dx >= np.maximum(dy, dy.T)),
                (1, dy, dy > np.maximum(dx, dx.T)),
            ):
                order = preference & (gap >= 0)
                np.testing.assert_array_equal(exposed[:, axis], ~order.any(axis=0))
                np.testing.assert_array_equal(exposed[:, axis + 2], ~order.any(axis=1))
                pairs = columns[columns[:, 0] % 4 == axis + 2]
                self.assertTrue((pairs[:, 1] % 4 == axis).all())
                reach = np.zeros_like(order)
                reach[pairs[:, 0] // 4, pairs[:, 1] // 4] = True
                needed = order & (gap <= 2 * radius)
                self.assertFalse((reach & ~needed).any())
                if radius == 10 and axis == 0:
                    self.assertLess(reach.sum(), needed.sum())
                for j in range(n):
                    reach |= reach[:, j, None] & reach[None, j, :]
                self.assertFalse((needed & ~reach).any())

    def test_group_pair_cache_uses_current_rectangles_and_ignores_corner_contacts(self):
        p = Problem.from_inputs(**inputs([1] * 4, [[0, 0, 0, 1, 0]] * 3 + [[0] * 5]))
        x = np.array([[1, 0, 1, 1], [0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]], float)
        self.assertEqual(group_contacts(p, x), [(0, 1, 0, 1.0), (1, 1, 2, 1.0)])
        x[2, 1] += 1
        self.assertEqual(group_contacts(p, x), [(0, 1, 0, 1.0)])
        self.assertEqual(soft_counts(p, x)["grouping"], 1)


class AnchorTrialTests(unittest.TestCase):
    @staticmethod
    def sample(code=2, fixed=0, mib=0):
        x = np.array([[0, 0, 1, 1], [1, 0, 1, 1], [3, 0, 1, 1]], float)
        p = Problem.from_inputs(
            **inputs(
                [1] * 3,
                [[0, 1, 0, 1, 0], [fixed, 0, mib, 1, code], [0] * 5],
                [x[0].tolist(), [-1, -1, 1, 1], [-1] * 4],
            )
        )
        return p, x, x[:, 2:].copy(), x[:, :2] + x[:, 2:] / 2

    def test_anchor_bridge_spans_the_gap_and_preserves_target_area(self):
        p, x, dims, centers = self.sample()
        selected = dict(area_factor=1.25, group_priority=True)
        size, points, info, detail = anchor_trial(p, dims, centers, x, selected)
        self.assertEqual(detail, {"bridge": [1, 0]})
        self.assertEqual(selected, info)
        self.assertIsNot(selected, info)
        self.assertGreater(size[1, 0], 3.0)
        np.testing.assert_allclose(size.prod(axis=1), p.areas)
        np.testing.assert_array_equal(points, centers)
        np.testing.assert_array_equal(dims, np.ones_like(dims))

    def test_anchor_bridge_excludes_corners_fixed_blocks_and_mib(self):
        for args in ((6, 0, 0), (2, 1, 0), (2, 0, 1), (8, 0, 0)):
            p, x, dims, centers = self.sample(*args)
            self.assertIsNone(anchor_trial(p, dims, centers, x, {}))

    def test_open_path_and_corner_only_contact_are_left_to_lp_on_every_side(self):
        for code, axis in [(1, 0), (2, 0), (4, 1), (8, 1)]:
            for offset, blocked in ((0.5, True), (1.0, False), (1.5, False)):
                x = np.ones((3, 4))
                x[:, axis] = [0, 1, 3] if code in (2, 4) else [3, 2, 0]
                x[:, 1 - axis] = [0, 0, offset]
                p = Problem.from_inputs(
                    **inputs(
                        [1] * 3,
                        [[0, 1, 0, 1, 0], [0, 0, 0, 1, code], [0] * 5],
                        [x[0].tolist(), [-1] * 4, [-1] * 4],
                    )
                )
                self.assertTrue(feasible(p, x))
                proposal = anchor_trial(p, x[:, 2:], x[:, :2] + 0.5, x, {})
                self.assertEqual(proposal is not None, blocked)

    def test_corner_is_counted_once_and_anchor_positions_are_not_scaled(self):
        x = np.array([[3, 3, 1, 1], [3, 0, 1, 1], [0, 1, 6, 2]], float)
        p = Problem.from_inputs(
            **inputs(
                [1, 1, 12],
                [[0, 1, 0, 0, 6], [0, 1, 0, 0, 10], [0] * 5],
                [x[0].tolist(), x[1].tolist(), [-1] * 4],
                pins=[[0, 0], [10, 10]],
            )
        )
        centers = x[:, :2] + x[:, 2:] / 2
        sizes, points, info, detail = anchor_trial(p, x[:, 2:], centers, x, {})
        self.assertEqual(info["anchor_axis"], 0)
        self.assertEqual(detail, {"projected_axis": 0})
        np.testing.assert_array_equal(points[:2], centers[:2])
        np.testing.assert_allclose(sizes.prod(axis=1), p.areas)
        self.assertLess(points[2, 0], centers[2, 0])
        p.pins[:, 0] = 0
        self.assertIsNone(anchor_trial(p, x[:, 2:], centers, x, {}))

    def test_failed_refit_does_not_enter_preview_or_exceed_attempt_cap(self):
        p, x, dims, centers = self.sample()
        for used, deadline, expected in ((8, np.inf, 1), (9, np.inf, 0), (8, 0.01, 0)):
            stats = dict(attempted=used, completed=0)
            shortlist = []
            with (
                patch("baseline_optimizer._outline_trials", return_value=[(1.25, True, x)]),
                patch("baseline_optimizer.time.perf_counter", return_value=0),
                patch("baseline_optimizer.pack_outline", return_value=x.copy()) as pack,
            ):
                best = _select_outline(
                    p, dims, centers, deadline, stats, shortlist=shortlist, refit_anchors=True
                )
            self.assertEqual(pack.call_count, expected)
            self.assertIs(best, x)
            self.assertEqual(len(shortlist), 1)
            self.assertLessEqual(stats["attempted"], 10)

    def test_better_refit_retains_original_for_comparison_and_can_be_disabled(self):
        p, x, dims, centers = self.sample()
        repaired = x.copy()
        repaired[2, :2] = [1, 1]
        for enabled in (False, True):
            stats = dict(attempted=8, completed=0)
            shortlist = []
            with (
                patch("baseline_optimizer._outline_trials", return_value=[(1.25, True, x)]),
                patch("baseline_optimizer.pack_outline", return_value=repaired) as pack,
            ):
                picked = _select_outline(
                    p, dims, centers, np.inf, stats, shortlist=shortlist, refit_anchors=enabled
                )
            self.assertEqual(pack.called, enabled)
            self.assertIs(picked, repaired if enabled else x)
            self.assertEqual(bool(stats["selected"].get("refit")), enabled)
            self.assertIs(shortlist[-1][1], x)
            self.assertEqual(stats["attempted"], 9 + int(enabled))

    def test_refit_preserves_group_connectivity_when_a_side_can_be_fixed(self):
        p, x, dims, centers = self.sample()
        detached = x.copy()
        detached[1, 0] = 2
        detached[2, 0] = 1
        self.assertEqual(soft_counts(p, detached), dict(boundary=0, grouping=1, mib=0))
        stats = dict(attempted=8, completed=0)
        shortlist = []
        with (
            patch("baseline_optimizer._outline_trials", return_value=[(1.25, True, x)]),
            patch("baseline_optimizer.pack_outline", return_value=detached),
        ):
            picked = _select_outline(
                p, dims, centers, np.inf, stats, shortlist=shortlist, refit_anchors=True
            )
        self.assertIs(picked, x)
        self.assertEqual(len(shortlist), 1)


class WireRefinementTests(unittest.TestCase):
    @staticmethod
    def row(n):
        return np.array([[float(i), 0.0, 1.0, 1.0] for i in range(n)])

    def test_swap_deltas_match_direct_hpwl_with_self_edges_parallel_nets_and_pins(self):
        p = Problem.from_inputs(
            **inputs(
                [1, 2, 3, 4],
                edges=[[0, 0, 31], [0, 1, 3], [1, 0, 7], [1, 2, 1.5], [2, 3, 0.5]],
                pins=[[2, 8], [10, 3]],
                external=[[0, 1, 2.5], [1, 3, 4], [0, 3, 0.5]],
            )
        )
        x = self.row(4)
        x[:, 3] = [1, 2, 3, 4]
        before = metrics(p, x)["hpwl"]
        deltas = _swap_deltas(p, x)
        for i, j in np.ndindex(deltas.shape):
            candidate = x.copy()
            candidate[[i, j]] = candidate[[j, i]]
            self.assertAlmostEqual(deltas[i, j], metrics(p, candidate)["hpwl"] - before)

    def test_wire_swap_bridges_split_group_and_keeps_immutable_anchor(self):
        x = self.row(4)
        p = Problem.from_inputs(
            **inputs(
                [1] * 4,
                [[0, 1, 0, 1, 1], [0] * 5, [0, 0, 0, 1, 0], [0, 0, 0, 1, 0]],
                [x[0].tolist()] + [[-1] * 4] * 3,
                pins=[[1.5, 0.5]],
                external=[[0, 3, 1]],
            )
        )
        self.assertEqual(soft_counts(p, x)["grouping"], 1)
        log = {}
        y = refine_wire(p, x, np.inf, log)
        self.assertEqual(log["wire"]["steps"][0]["pairs"], [(1, 3)])
        self.assertTrue(feasible(p, y))
        self.assertEqual(sum(soft_counts(p, y).values()), 0)
        np.testing.assert_array_equal(y[0], x[0])
        np.testing.assert_array_equal(x, self.row(4))
        self.assertLess(metrics(p, y)["hpwl"], metrics(p, x)["hpwl"])
        self.assertLessEqual(metrics(p, y)["bbox_area"], metrics(p, x)["bbox_area"])

    def test_missing_boundary_can_use_free_slot_without_wire_gain(self):
        p = Problem.from_inputs(**inputs([1, 1], [[0, 0, 0, 0, 2], [0] * 5]))
        x = self.row(2)
        y = refine_wire(p, x, np.inf, {})
        self.assertTrue(feasible(p, y))
        self.assertEqual(soft_counts(p, y)["boundary"], 0)
        self.assertEqual(metrics(p, y)["hpwl"], 0)

    def test_swap_excludes_fixed_mib_required_side_and_dissimilar_area(self):
        for code, area in [
            ([1, 0, 0, 0, 0], 1),
            ([0, 0, 1, 0, 0], 1),
            ([0, 0, 0, 0, 1], 1),
            ([0] * 5, 2),
        ]:
            p = Problem.from_inputs(
                **inputs(
                    [area, 1],
                    [code, [0] * 5],
                    [[-1, -1, 1, area], [-1] * 4],
                    pins=[[1.5, 0.5]],
                    external=[[0, 0, 1]],
                )
            )
            x = self.row(2)
            x[0, 3] = area
            self.assertLess(_swap_deltas(p, x)[0, 1], 0)
            self.assertFalse(_wire_exchanges(p, x, metrics(p, x), 3))

    def test_wire_gain_does_not_split_existing_group(self):
        p = Problem.from_inputs(
            **inputs(
                [1] * 4,
                [[0, 0, 0, 1, 0], [0, 0, 0, 1, 0], [1, 0, 0, 0, 0], [0] * 5],
                [[-1] * 4, [-1] * 4, [-1, -1, 1, 1], [-1] * 4],
                pins=[[3.5, 0.5]],
                external=[[0, 0, 1]],
            )
        )
        x = self.row(4)
        self.assertLess(_swap_deltas(p, x)[0, 3], 0)
        self.assertNotIn((0, 3), _wire_exchanges(p, x, metrics(p, x), 3))

    def test_exact_checks_reject_better_objective_if_frame_or_wire_regresses(self):
        x = self.row(2)
        x[1, 0] = 3
        for pin, weights, position in [
            (3.5, [[0, 1, 1], [1, 0, 100]], 1.0),
            (5.5, [[0, 1, 1]], 4.0),
        ]:
            p = Problem.from_inputs(
                **inputs([1, 1], pins=[[pin, 0.5], [0.5, 0.5]], external=weights)
            )
            proposed = x.copy()
            proposed[1, 0] = position
            self.assertLess(metrics(p, proposed)["objective"], metrics(p, x)["objective"])
            edges = np.column_stack((proposed[:, :2], proposed[:, :2] + proposed[:, 2:]))
            result = OptimizeResult(success=True, x=np.r_[edges.ravel(), 0, 0, position + 1, 1])
            with patch("baseline_solver.search._solve_lp", return_value=result):
                y, status = compact_joint(p, x, np.inf, adaptive=True, wire_only=True)
            self.assertEqual(status, "no_improvement")
            self.assertIs(y, x)

    def test_exchange_failure_retries_without_permutation_and_never_exposes_proposal(self):
        p = Problem.from_inputs(**inputs([1, 1], pins=[[1.5, 0.5]], external=[[0, 0, 1]]))
        x = self.row(2)
        log = {}
        with patch(
            "baseline_solver.search.compact_joint", return_value=(x, "solver_status_2")
        ) as lp:
            y = refine_wire(p, x, np.inf, log)
        self.assertIs(y, x)
        self.assertEqual(lp.call_count, 2)
        self.assertEqual([v["pairs"] for v in log["wire"]["steps"]], [[(0, 1)], []])
        np.testing.assert_array_equal(lp.call_args.kwargs["permutation"], np.arange(2))

    def test_expired_wire_budget_skips_ranking_and_lp(self):
        p = Problem.from_inputs(**inputs([1, 1]))
        x = self.row(2)
        with (
            patch("baseline_solver.search.time.perf_counter", return_value=1.0),
            patch("baseline_solver.search._wire_exchanges") as rank,
            patch("baseline_solver.search.compact_joint") as lp,
        ):
            self.assertIs(refine_wire(p, x, 1.079, {}), x)
            rank.assert_not_called()
            lp.assert_not_called()

    def test_optional_wire_stage_respects_size_config_and_selected_lp_budget(self):
        for n, active, passes, expected in [
            (80, True, 12, False),
            (81, False, 12, False),
            (81, True, 0, False),
            (81, True, 12, True),
        ]:
            cfg = BaselineConfig(second_initialization=False, refine_wire=active, lp_passes=passes)
            solver = MyOptimizer(config=cfg)
            x = self.row(n)
            with (
                patch("baseline_optimizer.legalize", return_value=x),
                patch("baseline_optimizer.compact", return_value=(x, [])) as main,
                patch("baseline_optimizer.refine_wire", return_value=x) as local,
            ):
                solver.solve(**inputs([1] * n))
            self.assertEqual(local.called, expected)
            if expected:
                self.assertEqual(local.call_args.args[2], main.call_args.args[3])


class WireAndFrameTests(unittest.TestCase):
    def test_sparse_successes_prioritize_wide_anchor_trial_on_small_designs(self):
        seed = np.array([[0, 1, 2, 1], [2, 0, 1, 1]], dtype=float)
        p = Problem.from_inputs(**inputs([2, 1], [[0, 1, 0, 0, 6], [0] * 5], seed.tolist()))
        trials = [(1.25, False, seed)] + [(1.12, True, None)] * 4
        for shortlist, first in ((None, "wide"), ([], "compact")):
            stats = dict(attempted=0, completed=0)
            with (
                patch("baseline_optimizer._outline_trials", return_value=trials),
                patch("baseline_optimizer.pack_outline", return_value=None) as pack,
            ):
                _select_outline(
                    p, None, None, np.inf, stats, shortlist=shortlist, reserve_perimeter=True
                )
            methods = [
                c.kwargs["perimeter"] for c in pack.call_args_list if c.kwargs.get("perimeter")
            ]
            self.assertEqual(methods[0], first)
            self.assertEqual(methods.count("wide"), int(shortlist is None))
            self.assertLessEqual(stats["attempted"], 10)

    def test_unsorted_cavities_resolve_all_ties_like_the_sorted_layout(self):
        rng = np.random.default_rng(42)
        for n in (1, 2, 13, 80):
            spaces = rng.integers(0, 10, size=(n, 4))
            order = np.lexsort(spaces.T[::-1])
            for high in (1, 8, 5000):
                rank = rng.integers(0, high, size=(n, 3, 3))
                k, index = divmod(int(rank[order].argmin()), 9)
                self.assertEqual(_best_cavity(rank, spaces), (order[k], index))

    def test_unordered_fragments_match_sorted_maximal_spaces_after_each_cut(self):
        rng = np.random.default_rng(47)
        spaces = unsorted = np.array([[0, 0, 12, 12]], dtype=float)
        for i in rng.permutation(144):
            block = np.array([i // 12, i % 12, 1, 1], dtype=float)
            spaces = cut_free_rectangles(spaces, block)
            unsorted = cut_free_rectangles(unsorted, block, ordered=False)
            np.testing.assert_array_equal(unsorted[np.lexsort(unsorted.T[::-1])], spaces)
        self.assertEqual(len(spaces), 0)

    @staticmethod
    def crossed_pins():
        x = np.array([[1, 2, 1.2, 1.2], [5, 2, 1, 1], [0, 6, 10, 10]], dtype=float)
        p = Problem.from_inputs(
            **inputs(
                [1.44, 1, 100],
                [[0] * 5, [0] * 5, [0, 1, 0, 0, 0]],
                [[-1] * 4, [-1] * 4, x[2].tolist()],
                pins=[[5.5, 2.5], [1.6, 2.6]],
                external=[[0, 0, 1], [1, 1, 1]],
            )
        )
        return p, x

    def test_larger_exchange_is_projected_to_original_areas(self):
        p, x = self.crossed_pins()
        initial = metrics(p, x)
        self.assertFalse(_wire_exchanges(p, x, initial, 3))
        log = {}
        y = _extend_wire(p, x, np.inf, log)
        self.assertEqual(log["extended_wire"]["steps"][0]["pairs"], [(0, 1)])
        self.assertTrue(feasible(p, y))
        np.testing.assert_array_equal(y[2], x[2])
        self.assertLess(metrics(p, y)["hpwl"], initial["hpwl"])
        self.assertEqual(soft_counts(p, y), initial["soft_counts"])
        self.assertTrue(np.all(bbox(y)[0] >= bbox(x)[0]))
        self.assertTrue(np.all(bbox(y)[1] <= bbox(x)[1]))

    def test_wide_shape_band_contains_only_legal_areas_across_all_segments(self):
        # Fit an area of 6 to a slot with a different area and aspect ratio.
        p = Problem.from_inputs(**inputs([6]))
        slot = np.array([[0.0, 0.0, 4.0, 1.0]])
        ub, eq = Rows(), Rows()
        _shape_rows(p, slot, ub, eq, adaptive=True, wire_only=True, wide=True)
        matrix, rhs = ub.matrix(4)
        w, h = matrix.toarray()[:, 2:].T
        x = np.sqrt(24) * np.linspace(0.86, 1.14, 281)
        residual = rhs[:, None] - w[:, None] * x
        low = (residual[h < 0] / h[h < 0, None]).max(axis=0)
        high = (residual[h > 0] / h[h > 0, None]).min(axis=0)
        usable = low <= high
        self.assertGreater(usable.sum(), 250)
        self.assertGreater((low[usable] * x[usable]).min(), 0.99 * 6)
        self.assertLess((high[usable] * x[usable]).max(), 1.01 * 6)

    def test_frame_pass_rejects_wire_gain_on_an_unchanged_target_side(self):
        p, x = self.crossed_pins()
        candidate = x.copy()
        candidate[0, 0] += 0.2
        self.assertLess(metrics(p, candidate)["hpwl"], metrics(p, x)["hpwl"])
        edges = np.column_stack((candidate[:, :2], candidate[:, :2] + candidate[:, 2:]))
        proposal = OptimizeResult(success=True, x=np.r_[edges.ravel(), *bbox(candidate)])
        with patch("baseline_solver.search._solve_lp", return_value=proposal):
            y, status = compact_joint(
                p, x, np.inf, adaptive=True, wire_only=True, wide=True, pull_side=2
            )
        self.assertIs(y, x)
        self.assertEqual(status, "no_improvement")

    def test_failed_exchange_is_skipped_and_deadline_prevents_retries(self):
        p, x = self.crossed_pins()
        log = {}
        with patch(
            "baseline_solver.search.compact_joint", return_value=(x, "solver_status_2")
        ) as lp:
            self.assertIs(_extend_wire(p, x, np.inf, log), x)
            self.assertEqual([s["pairs"] for s in log["extended_wire"]["steps"]], [[(0, 1)], []])
            self.assertEqual(lp.call_count, 2)
            with patch("baseline_solver.search.time.perf_counter", return_value=1.0):
                self.assertIs(_extend_wire(p, x, 1.079, {}), x)
                self.assertEqual(lp.call_count, 2)

    def test_rejected_swap_avoids_even_larger_replacements_in_the_same_slot(self):
        p = Problem.from_inputs(**inputs([1.6, 1, 1.4, 1.2]))
        x = np.array([[2 * i, 0, 1, a] for i, a in enumerate(p.areas)])
        value = dict(metrics(p, x), hpwl=1)
        delta = np.zeros((4, 4))
        delta[0, 1], delta[1, 2], delta[1, 3] = -0.3, -0.4, -0.2
        with patch("baseline_solver.search._swap_deltas", return_value=delta):
            self.assertEqual(_wire_exchanges(p, x, value, 1, wide=True), [(1, 2)])
            retry = _wire_exchanges(p, x, value, 1, wide=True, skip=[(1, 2)])
            self.assertEqual(retry, [(1, 3)])

    def test_two_infeasible_assignments_can_retry_the_original_topology_once(self):
        p, x = self.crossed_pins()
        with (
            patch("baseline_solver.search._wire_exchanges", return_value=[(0, 1)]),
            patch(
                "baseline_solver.search.compact_joint", return_value=(x, "solver_status_2")
            ) as lp,
        ):
            log = {}
            self.assertIs(_extend_wire(p, x, np.inf, log), x)
            self.assertEqual(lp.call_count, 3)
            self.assertEqual(log["extended_wire"]["steps"][-1]["pairs"], [])
            np.testing.assert_array_equal(lp.call_args.kwargs["permutation"], np.arange(p.n))
            self.assertTrue(lp.call_args.kwargs["wide"])

    def test_corner_requires_two_reachable_sides_and_enough_total_area(self):
        x = np.array([[0, 1, 2, 1], [1.02, 0, 1, 1]], dtype=float)
        p = Problem.from_inputs(**inputs([2, 1], [[0, 1, 0, 0, 6], [1, 0, 0, 0, 2]], x.tolist()))
        self.assertEqual(_anchor_side(p, x), 2)
        y, status = compact_joint(p, x, np.inf, adaptive=True, wire_only=True, pull_side=2)
        self.assertEqual(status, "accepted")
        self.assertTrue(feasible(p, y))
        self.assertEqual(bbox(y)[1][0], 2)
        self.assertEqual(soft_counts(p, y)["boundary"], 0)
        self.assertIsNone(_anchor_side(p, y))
        blocked = Problem.from_inputs(
            **inputs([2, 1], [[0, 1, 0, 0, 6], [0, 1, 0, 0, 0]], x.tolist())
        )
        self.assertIsNone(_anchor_side(blocked, x))
        packed = np.array([[0, 0, 2, 1], [2, 0, 1, 1]], dtype=float)
        tight = Problem.from_inputs(**inputs([2, 1], [[0, 1, 0, 0, 6], [0] * 5], packed.tolist()))
        self.assertIsNone(_anchor_side(tight, packed))

    def test_edge_exchange_needs_adjacent_slots_and_enough_wire_gain(self):
        p = Problem.from_inputs(**inputs([4, 3], [[0, 0, 0, 0, 2]] * 2))
        x = np.array([[0, 0, 4, 1], [2, 1, 2, 1.5]], dtype=float)
        delta = np.array([[0, 0.01], [0.01, 0]])

        def pairs(gain):
            return _edge_exchange(p, x, 2, np.arange(2), delta, gain, soft_counts(p, x))

        self.assertEqual(pairs(0.03), [(0, 1)])
        self.assertFalse(pairs(0.01))
        x[1, 1] += 1
        self.assertFalse(pairs(0.03))


class BaselineTests(unittest.TestCase):
    def test_time_tiers_and_configured_ceiling(self):
        config = BaselineConfig()
        self.assertEqual(config.max_seconds, 2.0)
        for start, end, seconds in (
            (21, 40, 0.25),
            (41, 60, 0.45),
            (61, 80, 0.65),
            (81, 100, 0.95),
            (101, 110, 1.10),
            (111, 120, 1.25),
        ):
            self.assertEqual(config.target_seconds(start), seconds)
            self.assertEqual(config.target_seconds(end), seconds)
        self.assertEqual(config.target_seconds(200), 1.25)
        self.assertEqual(BaselineConfig(max_seconds=0.1).target_seconds(120), 0.1)
        self.assertEqual(BaselineConfig(dynamic_budget=False).target_seconds(21), 2.0)

    def test_default_result_is_lp_and_skips_annealing(self):
        solver = MyOptimizer()
        with patch("baseline_optimizer.anneal") as anneal_call:
            result = solver.solve(**inputs([1, 2, 3]))
        anneal_call.assert_not_called()
        last = solver.last_run
        self.assertEqual(last["sa"]["stop_reason"], "disabled")
        self.assertEqual(last["sa"]["proposals"], 0)
        self.assertEqual(last["stage_seconds"]["sa"], 0.0)
        self.assertEqual(last["stage_metrics"]["lp"], last["stage_metrics"]["sa"])
        np.testing.assert_array_equal(last["layouts"]["lp"], result)
        np.testing.assert_array_equal(last["layouts"]["sa"], result)

    def test_inference_uses_target_but_greedy_can_borrow_from_limit(self):
        data = inputs([1, 2, 3])
        solver = MyOptimizer()
        with (
            patch("baseline_optimizer.time.perf_counter", return_value=10.4),
            patch("baseline_optimizer.pack_outline") as pack,
            patch("baseline_solver.search.compact_joint") as joint,
            patch("baseline_solver.core.place_block", wraps=place_block) as place,
        ):
            result = solver.solve_with_initial_guess(**data, started_at=10.0)
        pack.assert_not_called()
        joint.assert_not_called()
        self.assertEqual(place.call_count, 3)
        self.assertTrue(feasible(Problem.from_inputs(**data), np.asarray(result)))
        budget = solver.last_run["budget"]
        self.assertTrue(budget["legalization_exceeded_target"])
        self.assertEqual(budget["postprocessing_target_seconds"], 0)
        self.assertAlmostEqual(solver.last_run["stage_seconds"]["total"], 0.4)

    def test_exhausted_limit_finishes_beside_anchors(self):
        data = inputs(
            [2, 3, 4, 5],
            [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0] * 5, [0] * 5],
            [[4, 0, 2, 1], [-1, -1, 1, 3], [-1] * 4, [-1] * 4],
        )
        solver = MyOptimizer(config=BaselineConfig(max_seconds=0))
        with patch("baseline_solver.core.place_block") as place:
            result = np.asarray(solver.solve(**data))
        place.assert_not_called()
        self.assertTrue(feasible(Problem.from_inputs(**data), result))
        self.assertTrue((result[1:, 0] >= 6).all())

    def test_cavity_wire_matches_all_nine_explicit_candidates(self):
        rng = np.random.default_rng(42)
        choices = rng.uniform(0, 100, size=(7, 3, 2))
        expanded = np.array(
            [[c[i, 0], c[j, 1]] for c in choices for i in range(3) for j in range(3)]
        )
        for size in (0, 5, 150):
            neighbors = rng.uniform(0, 100, size=(size, 2))
            weights = rng.integers(0, 4, size=size).astype(float)
            expected = incident_wire(expanded, neighbors, weights).reshape(-1, 3, 3)
            np.testing.assert_allclose(
                _cavity_wire(choices, neighbors, weights), expected, rtol=1e-12
            )

    def test_weight_aggregation_preserves_parallel_edges_and_pins(self):
        data = inputs(
            [1, 2],
            edges=[[0, 1, 4], [0, 1, 2], [1, 0, 3], [1, 1, 2]],
            pins=[[0, 0]],
            external=[[0, 1, 4], [0, 1, 5]],
        )
        problem = Problem.from_inputs(**data)
        np.testing.assert_array_equal(problem.weights, [[0, 9], [9, 4]])
        np.testing.assert_array_equal(problem.pin_weights, [[0], [9]])

    def solve(self, data, guess=None):
        solver = MyOptimizer(config=BaselineConfig(max_seconds=10, sa_steps=25, seed=7))
        result = solver.solve_with_initial_guess(**data, initial_guess=guess)
        problem = Problem.from_inputs(**data)
        self.assertTrue(feasible(problem, np.asarray(result)))
        self.assertTrue(all(isinstance(row, tuple) and len(row) == 4 for row in result))
        return solver, result

    def test_fixed_shape_and_preplaced_are_immutable(self):
        data = inputs(
            [999, 888, 100, 200],
            [[1, 0, 0, 1, 1], [0, 1, 0, 1, 0], [0] * 5, [0] * 5],
            [[-1, -1, 10, 4], [12, 6, 6, 3], [-1] * 4, [-1] * 4],
            edges=[[0, 2, 1], [1, 3, 2]],
            pins=[[0, 0]],
            external=[[0, 2, 1]],
        )
        solver, result = self.solve(data)
        self.assertEqual(result[0][2:], (10.0, 4.0))
        self.assertEqual(result[1], (12.0, 6.0, 6.0, 3.0))
        self.assertGreater(solver.last_run["sa"]["proposals"], 0)
        self.assertLessEqual(
            solver.last_run["stage_metrics"]["sa"]["objective"],
            solver.last_run["stage_metrics"]["lp"]["objective"],
        )

    def test_all_preplaced_and_disconnected_inputs(self):
        data = inputs([1, 1], [[0, 1, 0, 0, 0]] * 2, [[-3, 0, 2, 2], [5, 4, 3, 1]])
        _, result = self.solve(data)
        self.assertEqual(result, [(-3.0, 0.0, 2.0, 2.0), (5.0, 4.0, 3.0, 1.0)])
        self.solve(inputs([1, 5, 17, 2]))

    def test_compatible_mib_and_conflicting_mib(self):
        data = inputs([100, 100, 100], [[0, 0, 1, 0, 0]] * 3)
        _, result = self.solve(data)
        self.assertEqual(len({row[2:] for row in result}), 1)
        # Different immutable area requirements must not be overwritten for MIB.
        data = inputs([25, 400], [[0, 0, 1, 0, 0]] * 2)
        _, result = self.solve(data)
        self.assertEqual(soft_counts(Problem.from_inputs(**data), np.asarray(result))["mib"], 1)

    def test_prediction_interface_projects_hard_geometry(self):
        data = inputs(
            [100, 200, 300],
            [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0] * 5],
            [[-1, -1, 2, 4], [10, 10, 3, 4], [-1] * 4],
        )
        _, result = self.solve(data, np.array([[1, 1, 9, 9], [1, 1, 9, 9], [1, 1, 9, 9]]))
        self.assertEqual(result[0][2:], (2.0, 4.0))
        self.assertEqual(result[1], (10.0, 10.0, 3.0, 4.0))

    def test_inconsistent_preplaced_input_is_reported(self):
        data = inputs([4, 4], [[0, 1, 0, 0, 0]] * 2, [[0, 0, 2, 2], [1, 1, 2, 2]])
        with self.assertRaisesRegex(ValueError, "Preplaced blocks overlap"):
            self.solve(data)

    def test_outline_keeps_common_edges_and_preplaced_obstacle(self):
        data = inputs(
            [1] * 5,
            [[0, 1, 0, 0, 0], [1, 0, 0, 0, 9], [0, 0, 1, 0, 5], [0, 0, 1, 0, 6], [0, 0, 0, 0, 10]],
            [[1.5, 1.5, 1, 1], [-1, -1, 1, 1]] + [[-1] * 4] * 3,
            pins=[[0, 0], [4, 4]],
        )
        problem = Problem.from_inputs(**data)
        layout = pack_outline(problem, np.ones((5, 2)), np.full((5, 2), 2.0), 3.2, np.inf)
        self.assertIsNotNone(layout)
        self.assertTrue(feasible(problem, layout))
        self.assertEqual(soft_counts(problem, layout), {"boundary": 0, "grouping": 0, "mib": 0})

    def test_successful_outline_skips_greedy_legalization(self):
        data = inputs([1])
        solver = MyOptimizer(config=BaselineConfig(lp_passes=0, sa_steps=0))
        with patch("baseline_optimizer.legalize", wraps=legalize) as greedy:
            result = solver.solve(**data)
        greedy.assert_not_called()
        self.assertIsNotNone(solver.last_run["outline"]["selected"])
        self.assertEqual(solver.last_run["greedy_legalization_seconds"], 0.0)
        self.assertTrue(feasible(Problem.from_inputs(**data), np.asarray(result)))

    def test_exhausted_outlines_use_greedy_legalization(self):
        data = inputs([9, 9], [[1, 0, 0, 0, 0]] * 2, [[-1, -1, 3, 3]] * 2)
        problem = Problem.from_inputs(**data)
        dims = np.full((2, 2), 3.0)
        centers = np.full((2, 2), 1.5)
        self.assertIsNone(pack_outline(problem, dims, centers, 1.50, np.inf))
        solver = MyOptimizer(config=BaselineConfig(max_seconds=2, lp_passes=0, sa_steps=0))
        with patch("baseline_optimizer.legalize", wraps=legalize) as greedy:
            result = solver.solve_with_initial_guess(
                **data, initial_guess=np.column_stack((centers - dims / 2, dims))
            )
        greedy.assert_called_once()
        self.assertGreater(solver.last_run["outline"]["attempted"], 0)
        self.assertEqual(solver.last_run["outline"]["completed"], 0)
        self.assertIsNone(solver.last_run["outline"]["selected"])
        self.assertTrue(feasible(problem, np.asarray(result)))

    def test_group_priority_places_a_mate_before_the_last_shared_edge_is_blocked(self):
        data = inputs(
            [1, 1, 1],
            [[0, 1, 0, 1, 0], [1, 0, 0, 0, 0], [1, 0, 0, 1, 0]],
            [[0, 0, 1, 1], [-1, -1, 1, 1], [-1, -1, 1, 1]],
            pins=[[0, 0], [3, 1]],
        )
        problem = Problem.from_inputs(**data)
        dims = np.ones((3, 2))
        centers = np.array([[0.5, 0.5], [1.5, 0.5], [2.5, 0.5]])
        plain = pack_outline(problem, dims, centers, 1.0, np.inf)
        grouped = pack_outline(problem, dims, centers, 1.0, np.inf, group_priority=True)
        self.assertTrue(feasible(problem, plain))
        self.assertTrue(feasible(problem, grouped))
        self.assertEqual(soft_counts(problem, plain)["grouping"], 1)
        self.assertEqual(soft_counts(problem, grouped)["grouping"], 0)

    def test_outline_reserves_a_nearby_slot_for_a_heavily_connected_block(self):
        data = inputs(
            [1, 1, 1],
            [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]],
            [[0, 0, 1, 1], [-1, -1, 1, 1], [-1, -1, 1, 1]],
            pins=[[0, 0], [3, 1]],
            edges=[[0, 2, 10]],
        )
        problem = Problem.from_inputs(**data)
        dims = np.ones((3, 2))
        centers = np.array([[0.5, 0.5], [1.5, 0.5], [1.5, 0.5]])
        plain = pack_outline(problem, dims, centers, 1.0, np.inf)
        weighted = pack_outline(problem, dims, centers, 1.0, np.inf, group_priority=True)
        self.assertTrue(feasible(problem, weighted))
        self.assertEqual(metrics(problem, weighted)["hpwl"], 10)
        self.assertGreater(metrics(problem, plain)["hpwl"], 10)

    def test_incremental_free_rectangles_match_exhaustive_empty_regions(self):
        # Enumerate the maximal empty rectangles independently on a small grid.
        spaces = np.array([[0, 0, 6, 5]], dtype=float)
        occupied = np.zeros((6, 5), dtype=bool)
        for block in [(2, 1, 2, 2), (0, 2, 1, 2), (3, 3, 2, 2), (1, 0, 4, 1), (5, 1, 1, 4)]:
            x, y, w, h = block
            occupied[x : x + w, y : y + h] = True
            spaces = cut_free_rectangles(spaces, np.array(block))
            empty = [
                (a, b, c, d)
                for a in range(6)
                for b in range(5)
                for c in range(a + 1, 7)
                for d in range(b + 1, 6)
                if not occupied[a:c, b:d].any()
            ]
            expected = [
                (a, b, c, d)
                for a, b, c, d in empty
                if not any(
                    left <= a
                    and right >= c
                    and low <= b
                    and high >= d
                    and (a, b, c, d) != (left, low, right, high)
                    for left, low, right, high in empty
                )
            ]
            np.testing.assert_array_equal(spaces, expected)
        np.testing.assert_equal(cut_free_rectangles(spaces, np.array([0, 0, 6, 5])).shape, (0, 4))

    def test_outline_schedule_uses_first_fit_and_stops_at_deadline(self):
        for first_fit, second in ((np.ones((1, 4)), 1.12), (None, 1.50)):
            with (
                self.subTest(second=second),
                patch("baseline_optimizer.pack_outline", return_value=first_fit),
            ):
                attempts = list(_outline_trials(None, None, None, np.inf))
                midpoint = (1.25 + second) / 2
                fourth = (midpoint + second) / 2
                self.assertEqual(
                    [(f, grouped) for f, grouped, _ in attempts],
                    [
                        (1.25, False),
                        (second, False),
                        (midpoint, True),
                        (midpoint, False),
                        (1.25, True),
                        (second, True),
                        (fourth, True),
                        (fourth, False),
                    ],
                )
        for allowed in (1, 6):
            with (
                self.subTest(allowed=allowed),
                patch("baseline_optimizer.time.perf_counter", side_effect=[0.0] * allowed + [1.0]),
                patch("baseline_optimizer.pack_outline", return_value=None) as pack,
            ):
                self.assertEqual(len(list(_outline_trials(None, None, None, 1.0))), allowed)
                self.assertEqual(pack.call_count, allowed)

    def test_fourth_outline_uses_either_midpoint_placement_order(self):
        fit = np.ones((1, 4))
        for grouped, plain, neighbor in ((fit, None, 1.25), (None, fit, 1.25), (None, None, 1.50)):
            with (
                self.subTest(grouped=grouped is not None, plain=plain is not None),
                patch(
                    "baseline_optimizer.pack_outline",
                    side_effect=[None, fit, grouped, plain, None, fit, fit, fit],
                ),
            ):
                attempts = list(_outline_trials(None, None, None, np.inf))
                fourth = ((1.25 + 1.50) / 2 + neighbor) / 2
                self.assertEqual(
                    [(factor, order) for factor, order, _ in attempts[6:]],
                    [(fourth, True), (fourth, False)],
                )

    def test_group_retry_stops_after_restoring_contact(self):
        problem = Problem.from_inputs(**inputs([1, 1], [[0, 0, 0, 1, 0]] * 2))
        separated = np.array([[0.0, 0.0, 1.0, 1.0], [2.0, 0.0, 1.0, 1.0]])
        joined = separated.copy()
        joined[1, 0] = 1.0
        stats = {"attempted": 0, "completed": 0, "selected": None}
        with (
            patch("baseline_optimizer._outline_trials", return_value=[(1.25, False, separated)]),
            patch("baseline_optimizer.pack_outline", return_value=joined) as retry,
        ):
            best = _select_outline(problem, None, None, np.inf, stats)
        retry.assert_called_once_with(problem, None, None, 1.25, np.inf, follow_groups=True)
        np.testing.assert_array_equal(best, joined)
        self.assertTrue(stats["selected"]["follow_groups"])
        self.assertEqual(stats["attempted"], 2)

    def test_boundary_retry_respects_deadline_and_keeps_better_layout(self):
        problem = Problem.from_inputs(**inputs([1, 1], [[0, 0, 0, 0, 2], [0, 0, 0, 0, 1]]))
        seed = np.array([[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]])
        worse = seed.copy()
        worse[1, 0] += 1.0
        for deadline, expected_calls in ((0.0, 0), (np.inf, 2)):
            stats = {"attempted": 0, "completed": 0, "selected": None}
            with (
                self.subTest(deadline=deadline),
                patch("baseline_optimizer._outline_trials", return_value=[(1.25, False, seed)]),
                patch("baseline_optimizer.pack_outline", side_effect=[worse, None]) as retry,
            ):
                best = _select_outline(problem, None, None, deadline, stats)
                self.assertEqual(retry.call_count, expected_calls)
                self.assertFalse(stats["selected"]["follow_groups"])
                np.testing.assert_array_equal(best, seed)

    def test_fast_lp_can_use_last_18ms_but_stops_when_time_is_too_short(self):
        problem = Problem.from_inputs(**inputs([1, 1]))
        layout = np.array([[0.0, 0.0, 1.0, 1.0], [2.0, 0.0, 1.0, 1.0]])
        clock = [0.0]

        def step(*args):
            clock[0] += 0.011
            return layout, "accepted"

        with (
            patch("baseline_solver.search.time.perf_counter", side_effect=lambda: clock[0]),
            patch("baseline_solver.search.compact_joint", side_effect=step),
        ):
            _, statuses = compact(problem, layout, BaselineConfig(), 0.029)
        self.assertEqual(statuses, ["accepted", "accepted"])

    def test_joint_lp_falls_back_to_axis_passes_only_on_first_failure(self):
        problem = Problem.from_inputs(**inputs([1, 1]))
        seed = np.array([[0.0, 0.0, 1.0, 1.0], [2.0, 0.0, 1.0, 1.0]])
        improved = seed.copy()
        improved[1, 0] = 1.0
        config = BaselineConfig(lp_passes=2)
        with (
            patch("baseline_solver.search.compact_joint", return_value=(seed, "solver_status_2")),
            patch(
                "baseline_solver.search.compact_axis", return_value=(seed, "no_improvement")
            ) as axis,
        ):
            _, statuses = compact(problem, seed, config, np.inf)
            self.assertEqual([call.args[2] for call in axis.call_args_list], [0, 1])
            self.assertEqual(statuses, ["solver_status_2", "no_improvement", "no_improvement"])
        with (
            patch(
                "baseline_solver.search.compact_joint",
                side_effect=[(improved, "accepted"), (improved, "no_improvement")],
            ),
            patch("baseline_solver.search.compact_axis") as axis,
        ):
            result, _ = compact(problem, seed, config, np.inf)
            axis.assert_not_called()
            np.testing.assert_array_equal(result, improved)

    def test_outline_reshapes_soft_block_to_fill_narrow_cavity(self):
        data = inputs(
            [8, 8],
            [[0, 1, 0, 0, 1], [0, 0, 0, 0, 2]],
            [[0, 0, 2, 4], [-1] * 4],
            pins=[[0, 0], [4, 4]],
        )
        problem = Problem.from_inputs(**data)
        dims = np.array([[2.0, 4.0], [4.0, 2.0]])
        centers = np.array([[1.0, 2.0], [3.0, 2.0]])
        layout = pack_outline(problem, dims, centers, 1.0, np.inf)
        self.assertIsNotNone(layout)
        self.assertTrue(feasible(problem, layout))
        np.testing.assert_array_equal(layout[1], [2.0, 0.0, 2.0, 4.0])

    def test_lp_reduces_spacing_and_keeps_anchor(self):
        data = inputs(
            [100, 100], [[0, 1, 0, 0, 0], [0] * 5], [[0, 0, 10, 10], [-1] * 4], edges=[[0, 1, 1]]
        )
        problem = Problem.from_inputs(**data)
        layout = np.array([[0.0, 0.0, 10.0, 10.0], [30.0, 0.0, 10.0, 10.0]])
        result, status = compact_axis(problem, layout, 0, 1)
        self.assertEqual(status, "accepted")
        self.assertTrue(feasible(problem, result))
        self.assertLess(metrics(problem, result)["bbox_area"], 400)
        np.testing.assert_array_equal(result[0], layout[0])

    def test_large_refinement_requires_scale_and_lp(self):
        self.assertFalse(BaselineConfig().use_refinement(80))
        self.assertTrue(BaselineConfig().use_refinement(81))
        self.assertFalse(BaselineConfig(refine_large=False).use_refinement(120))
        self.assertFalse(BaselineConfig(lp_passes=0).use_refinement(120))

    def test_perimeter_reservation_preserves_area_and_protected_shapes(self):
        p = Problem.from_inputs(
            **inputs(
                [4] * 7,
                [
                    [0, 0, 0, 0, 1],
                    [0, 0, 0, 0, 4],
                    [0, 0, 0, 0, 9],
                    [1, 0, 0, 0, 1],
                    [0, 1, 0, 0, 4],
                    [0, 0, 1, 0, 4],
                    [0] * 5,
                ],
                [[-1] * 4] * 3 + [[-1, -1, 2, 2], [0, 4, 2, 2]] + [[-1] * 4] * 2,
            )
        )
        dims = np.full((7, 2), 2.0)
        reserved = _reserve_perimeter(p, dims, np.array([6.0, 6.0]), 0.82)
        np.testing.assert_equal(dims, 2.0)
        np.testing.assert_allclose(reserved.prod(axis=1), p.areas)
        self.assertLess(reserved[0, 1], 2)
        self.assertLess(reserved[1, 0], 2)
        np.testing.assert_equal(reserved[2:], dims[2:])
        tight = _reserve_perimeter(p, dims, np.ones(2), 0.65)
        np.testing.assert_allclose(tight.prod(axis=1), p.areas)
        self.assertTrue((tight > 0).all())

    def test_anchors_only_vote_for_reachable_sides(self):
        p = Problem.from_inputs(
            **inputs(
                [1] * 3,
                [[0, 1, 0, 0, 6], [0, 1, 0, 0, 2], [0, 1, 0, 0, 4]],
                [[3, 3, 1, 1], [3, 1, 1, 1], [0, 2, 1, 1]],
            )
        )
        self.assertEqual(_anchor_axes(p), (1, 0))
        p.constraints[:2, 4] = 0
        self.assertEqual(_anchor_axes(p), (None, None))
        self.assertEqual(_anchor_axes(Problem.from_inputs(**inputs([1]))), (None, None))

    def test_perimeter_trials_share_attempt_limit_and_deadline(self):
        for anchored in (False, True):
            p = Problem.from_inputs(
                **inputs(
                    [1, 1],
                    [[0, int(anchored), 0, 1, 4], [0, 0, 0, 1, 1]],
                    [[0, 0, 1, 1], [-1] * 4],
                )
            )
            split = np.array([[0.0, 0.0, 1.0, 1.0], [3.0, 0.0, 1.0, 1.0]])
            for deadline, attempts in ((0.0, 0), (np.inf, 10)):
                stats = {"attempted": 0, "completed": 0}
                with patch("baseline_optimizer.pack_outline", return_value=split) as pack:
                    _select_outline(
                        p, None, None, deadline, stats, shortlist=[], reserve_perimeter=True
                    )
                self.assertEqual(stats["attempted"], attempts)
                self.assertEqual(pack.call_count, attempts)
                if attempts:
                    self.assertTrue(any(c.kwargs.get("perimeter") for c in pack.call_args_list))

    def test_preview_diversifies_only_close_perimeter_candidates(self):
        for score, expected in ((1.029, "other"), (1.031, "wide")):
            shortlist = [
                (1.0, "first", {"perimeter": "compact"}),
                (1.01, "wide", {"perimeter": "wide"}),
                (score, "other", {"follow_groups": True}),
            ]
            _prefer_distinct_trial(shortlist)
            self.assertEqual(shortlist[0][1], "first")
            self.assertEqual(shortlist[1][1], expected)

    def test_mib_members_reshape_together_and_keep_original_target(self):
        p = Problem.from_inputs(
            **inputs(
                [4] * 3,
                [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]],
                [[0, 0, 2, 2], [-1] * 4, [-1] * 4],
            )
        )
        original = np.array([[0.0, 0.0, 2.0, 2.0], [2.0, 0.0, 4.0, 1.0], [6.0, 0.0, 4.0, 1.0]])
        x = original
        for _ in range(4):
            x, status = compact_joint(p, x, np.inf, adaptive=True)
            self.assertEqual(status, "accepted")
            self.assertTrue(feasible(p, x))
            self.assertEqual(soft_counts(p, x)["mib"], 0)
            np.testing.assert_allclose(x[1, 2:], x[2, 2:], atol=2**-22)
            self.assertLess(np.max(np.abs(x[:, 2:].prod(axis=1) / p.areas - 1)), 0.0081)
            np.testing.assert_array_equal(x[0], original[0])
        self.assertLess(metrics(p, x)["bbox_area"], metrics(p, original)["bbox_area"])

    def test_adaptive_lp_keeps_fixed_or_incompatible_mib_dimensions(self):
        seed = np.array([[0.0, 0.0, 2.0, 2.0], [3.0, 0.0, 2.0, 2.0]])
        for fixed, target in ((True, 4.0), (False, 4.01)):
            p = Problem.from_inputs(
                **inputs(
                    [4, target],
                    [[int(fixed), 0, 1, 0, 0], [0, 0, 1, 0, 0]],
                    [[-1, -1, 2, 2], [-1] * 4],
                )
            )
            x, status = compact_joint(p, seed, np.inf, adaptive=True)
            self.assertEqual(status, "accepted")
            np.testing.assert_array_equal(x[:, 2:], seed[:, 2:])

    def test_adaptive_shape_band_keeps_the_incumbent_on_failure(self):
        p = Problem.from_inputs(**inputs([1, 1]))
        seed = np.array([[0.0, 0.0, 1.0, 1.0], [3.0, 0.0, 1.0, 1.0]])
        with patch("baseline_solver.search._solve_lp", return_value=None):
            layout, status = compact_joint(p, seed, np.inf, adaptive=True)
        self.assertEqual(status, "budget_exhausted")
        np.testing.assert_array_equal(layout, seed)

    def test_anchored_outline_adjusts_other_span_and_keeps_all_anchors(self):
        data = inputs(
            [1, 1, 20],
            [[0, 1, 0, 0, 4], [0, 1, 0, 0, 0], [0] * 5],
            [[0, 2, 1, 1], [1, 3, 1, 1], [-1] * 4],
            pins=[[0, 0], [5, 10]],
        )
        p = Problem.from_inputs(**data)
        dims = np.array([[1.0, 1.0], [1.0, 1.0], [5.0, 4.0]])
        centers = np.array([[0.5, 2.5], [1.5, 3.5], [4.0, 2.0]])
        lo, hi = _outline_bounds(p, dims, centers, 1.25, anchor_axis=1)
        self.assertEqual(hi[1], 4.0)
        self.assertAlmostEqual(np.prod(hi - lo), 1.25 * p.area_scale)
        self.assertTrue((p.targets[:2, :2] >= lo).all())
        self.assertTrue((p.targets[:2, :2] + p.targets[:2, 2:] <= hi).all())

    def test_anchored_trials_use_two_of_the_eight_slots(self):
        p = Problem.from_inputs(
            **inputs([1, 1], [[0, 1, 0, 0, 6], [0] * 5], [[0, 0, 1, 1], [-1] * 4])
        )
        outline = dict(attempted=0, completed=0)
        with patch("baseline_optimizer.pack_outline", return_value=None) as pack:
            _select_outline(p, None, None, np.inf, outline, shortlist=[])
        self.assertEqual(outline["attempted"], 8)
        self.assertEqual(
            [c.kwargs["anchor_axis"] for c in pack.call_args_list if "anchor_axis" in c.kwargs],
            [1, 1],
        )

    def test_screen_prefers_short_wire_when_vacancy_can_be_compacted(self):
        p = Problem.from_inputs(**inputs([1, 1], edges=[[0, 1, 1]]))

        def value(wire, area):
            return dict(
                hpwl=wire * p.wire_scale, bbox_area=area * p.area_scale, violations_relative=0
            )

        self.assertLess(screening_score(p, value(1, 1.2)), screening_score(p, value(1.1, 1)))

    def test_assignment_reduces_pin_wire_and_preserves_the_seed_on_lp_failure(self):
        p = Problem.from_inputs(
            **inputs([1, 1.1], pins=[[0.5, 0.5], [8.5, 0.5]], external=[[0, 1, 1], [1, 0, 1]])
        )
        layout = np.array([[0.0, 0.0, 1.0, 1.0], [8.0, 0.0, 1.0, 1.1]])
        permutation = _slot_permutation(p, layout, 0.45, 4)
        np.testing.assert_array_equal(permutation, [1, 0])
        self.assertFalse(feasible(p, layout[permutation]))
        with patch("baseline_solver.search._solve_lp", return_value=None):
            result, status = compact_joint(p, layout, np.inf, permutation=permutation)
        self.assertEqual(status, "budget_exhausted")
        np.testing.assert_array_equal(result, layout)
        result, status = compact_joint(p, layout, np.inf, permutation=permutation)
        self.assertEqual(status, "accepted")
        self.assertTrue(feasible(p, result))
        self.assertLess(metrics(p, result)["hpwl"], metrics(p, layout)["hpwl"])

    def test_assignment_respects_fixed_mib_group_contacts_and_satisfied_side(self):
        constraints = [
            [0, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 2, 0],
            [0, 0, 0, 2, 0],
            [0] * 5,
            [0, 0, 0, 0, 2],
        ]
        p = Problem.from_inputs(
            **inputs(
                [1] * 8,
                constraints,
                [[0, 0, 1, 1], [-1, -1, 1, 1]] + [[-1] * 4] * 6,
                pins=[[0.5, 0.5], [7.5, 0.5]],
                external=[[0, 7, 4], [1, 6, 4]],
            )
        )
        layout = np.array([[i, 0.0, 1.0, 1.0] for i in range(8)])
        np.testing.assert_array_equal(_slot_permutation(p, layout, 0.45, 4), np.arange(8))

    def test_disconnected_group_member_can_rejoin_through_assignment(self):
        p = Problem.from_inputs(**inputs([1] * 4, [[0, 0, 0, 1, 0]] * 3 + [[0] * 5]))
        layout = np.array(
            [[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], [5.0, 0.0, 1.0, 1.0], [2.0, 0.0, 1.0, 1.0]]
        )
        order = _slot_permutation(p, layout, 0.45, 4)
        np.testing.assert_array_equal(order, [0, 1, 3, 2])
        self.assertEqual(soft_counts(p, layout[order])["grouping"], 0)

    def test_tied_candidates_compete_after_lp_and_expired_preview_is_skipped(self):
        p = Problem.from_inputs(**inputs([1, 1]))
        primary = np.array([[0.0, 0.0, 1.0, 1.0], [5.0, 0.0, 1.0, 1.0]])
        other = primary.copy()
        other[1, 0] = 4.0
        first, second = primary.copy(), primary.copy()
        first[1, 0], second[1, 0] = 3.0, 2.0
        for budget, expected, calls in ((0.08, first, 1), (1.0, second, 2)):
            log = {}
            with (
                patch.object(BaselineConfig, "use_refinement", return_value=True),
                patch("baseline_solver.search.time.perf_counter", return_value=0.0),
                patch(
                    "baseline_solver.search._refined_step",
                    side_effect=[(first, "accepted", 0), (second, "accepted", 2)],
                ) as step,
            ):
                result, status = compact(
                    p,
                    primary,
                    BaselineConfig(lp_passes=1),
                    budget,
                    alternative=other,
                    refinement=log,
                )
            self.assertEqual(step.call_count, calls)
            self.assertEqual(status, ["accepted"])
            self.assertEqual(log.get("alternative_selected", False), calls == 2)
            np.testing.assert_array_equal(result, expected)

    def test_local_wire_polish_respects_the_original_area_bound(self):
        p = Problem.from_inputs(
            **inputs(
                [4, 4], [[0, 1, 0, 0, 0], [0] * 5], [[0, 0, 2, 2], [-1] * 4], edges=[[0, 1, 2]]
            )
        )
        x = np.array([[0.0, 0.0, 2.0, 2.0], [5.0, 0.0, 2.0, 2.0]])
        for _ in range(3):
            y, status = compact_joint(p, x, np.inf, polish=True)
            self.assertEqual(status, "accepted")
            self.assertTrue(feasible(p, y))
            self.assertLess(metrics(p, y)["hpwl"], metrics(p, x)["hpwl"])
            self.assertLess(abs(np.prod(y[1, 2:]) / 4 - 1), 0.0081)
            x = y

    def test_wire_gradient_matches_local_hpwl_changes(self):
        problem = Problem.from_inputs(
            **inputs(
                [1, 1, 1],
                edges=[[0, 1, 2], [1, 0, 3], [2, 1, 4], [1, 1, 7]],
                pins=[[2, 9], [6, 0]],
                external=[[0, 1, 4], [1, 2, 1]],
            )
        )
        layout = np.array([[0.0, 0.0, 1.0, 1.0], [3.0, 1.0, 1.0, 1.0], [7.0, 5.0, 1.0, 1.0]])
        grad = _wire_gradient(problem, layout[:, :2] + 0.5)
        before = metrics(problem, layout)["hpwl"]
        for i in range(problem.n):
            for axis in (0, 1):
                moved = layout.copy()
                moved[i, axis] += 0.125
                delta = metrics(problem, moved)["hpwl"] - before
                self.assertAlmostEqual(delta, grad[i, axis] * 0.125)

    def test_joint_lp_compresses_both_axes_and_preserves_contacts(self):
        data = inputs(
            [4, 4, 9],
            [[0, 1, 0, 1, 9], [1, 0, 0, 1, 8], [0, 0, 0, 0, 6]],
            [[0, 0, 2, 2], [-1, -1, 2, 2], [-1] * 4],
            edges=[[0, 2, 1], [1, 2, 1]],
        )
        problem = Problem.from_inputs(**data)
        original = np.array([[0.0, 0.0, 2.0, 2.0], [2.0, 0.0, 2.0, 2.0], [8.0, 5.0, 3.0, 3.0]])
        result, status = compact_joint(problem, original, np.inf)
        self.assertEqual(status, "accepted")
        self.assertTrue(feasible(problem, result))
        np.testing.assert_array_equal(result[:2], original[:2])
        self.assertTrue((result[2, :2] < original[2, :2]).all())
        self.assertEqual(soft_counts(problem, result), {"boundary": 0, "grouping": 0, "mib": 0})
        self.assertLess(metrics(problem, result)["hpwl"], metrics(problem, original)["hpwl"])

    def test_joint_lp_reshaping_uses_original_area_across_passes(self):
        problem = Problem.from_inputs(
            **inputs([4, 4], [[0, 1, 0, 0, 0], [0] * 5], [[0, 0, 2, 2], [-1] * 4])
        )
        layout = np.array([[0.0, 0.0, 2.0, 2.0], [2.0, 0.0, 4.0, 1.0]])
        for _ in range(6):
            result, status = compact_joint(problem, layout, np.inf)
            self.assertEqual(status, "accepted")
            self.assertTrue(feasible(problem, result))
            self.assertLess(result[1, 2], layout[1, 2])
            self.assertGreater(result[1, 3], layout[1, 3])
            self.assertLess(abs(np.prod(result[1, 2:]) / 4 - 1), 0.0082)
            layout = result

    def test_joint_lp_returns_legal_seed_on_timeout_or_invalid_solution(self):
        problem = Problem.from_inputs(**inputs([1, 1]))
        original = np.array([[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]])
        with patch("baseline_solver.search.linprog") as lp:
            self.assertEqual(compact_joint(problem, original, 0)[1], "budget_exhausted")
            self.assertEqual(compact(problem, original, BaselineConfig(lp_passes=0), np.inf)[1], [])
            lp.assert_not_called()
            lp.return_value = OptimizeResult(success=False, status=1)
            result, status = compact_joint(problem, original, np.inf)
            self.assertEqual(status, "solver_status_1")
            np.testing.assert_array_equal(result, original)
            lp.return_value = OptimizeResult(success=True, x=np.tile([0.0, 0.0, 1.0, 1.0], 3))
            result, status = compact_joint(problem, original, np.inf)
            self.assertEqual(status, "hard_check_failed")
            np.testing.assert_array_equal(result, original)

    def test_lp_failure_retains_legal_layout(self):
        data = inputs([4, 4])
        problem = Problem.from_inputs(**data)
        layout = np.array([[0.0, 0.0, 2.0, 2.0], [4.0, 0.0, 2.0, 2.0]])
        with patch(
            "baseline_solver.search.linprog", return_value=OptimizeResult(success=False, status=1)
        ):
            result, status = compact_axis(problem, layout, 0, 0.01)
        np.testing.assert_array_equal(result, layout)
        self.assertEqual(status, "solver_status_1")

    def test_lp_can_align_blocks_in_disjoint_rows(self):
        data = inputs(
            [4, 4], [[0, 1, 0, 0, 0], [0] * 5], [[0, 0, 2, 2], [-1] * 4], edges=[[0, 1, 1]]
        )
        problem = Problem.from_inputs(**data)
        layout = np.array([[0.0, 0.0, 2.0, 2.0], [3.0, 5.0, 2.0, 2.0]])
        result, status = compact_axis(problem, layout, 0, 1)
        self.assertEqual(status, "accepted")
        self.assertTrue(feasible(problem, result))
        self.assertAlmostEqual(result[1, 0], result[0, 0])

    def test_internal_soft_metrics_match_official(self):
        data = inputs(
            [4, 4, 4],
            [[0, 0, 1, 1, 9], [0, 0, 1, 1, 0], [0, 0, 1, 1, 6]],
            edges=[[0, 1, 1]],
            pins=[[0, 0]],
            external=[[0, 1, 2]],
        )
        problem = Problem.from_inputs(**data)
        for layout in [
            np.array([[0.0, 0.0, 2.0, 2.0], [2.0, 0.0, 2.0, 2.0], [4.0, 2.0, 2.0, 2.0]]),
            np.array([[0.0, 0.0, 2.0, 2.0], [2.1, 0.0, 2.0, 2.0], [4.1, 2.0, 2.0, 2.0]]),
        ]:
            internal = metrics(problem, layout)
            result = official.evaluate_solution(
                {"positions": layout.tolist(), "runtime": 1},
                {"hpwl_baseline": 1.0, "area_baseline": 1.0},
                data["constraints"],
                data["b2b_connectivity"],
                data["p2b_connectivity"],
                data["pins_pos"],
                data["area_targets"],
                layout.tolist(),
            )
            self.assertEqual(
                internal["soft_counts"],
                {k: getattr(result, k + "_violations") for k in ["boundary", "grouping", "mib"]},
            )
            self.assertAlmostEqual(internal["hpwl"], result.hpwl_total)

    def test_fixed_step_seed_reproducibility(self):
        data = inputs([10, 20, 30, 40], edges=[[0, 1, 1], [1, 3, 2]])
        _, first = self.solve(data)
        _, second = self.solve(data)
        np.testing.assert_allclose(first, second, rtol=0, atol=1e-9)

    def test_solver_applies_grid_size_only_to_the_greedy_grid(self):
        data = inputs([4, 4, 4], edges=[[0, 1, 1], [1, 2, 1]])
        solver = MyOptimizer(
            config=BaselineConfig(
                legalization_grid_size=10, second_initialization=False, lp_passes=0, sa_steps=0
            )
        )
        with patch("baseline_solver.core.place_block", wraps=place_block) as place:
            layout = solver.solve(**data)
        self.assertTrue(feasible(Problem.from_inputs(**data), np.asarray(layout)))
        self.assertEqual(len(place.call_args_list), 3)
        for call in place.call_args_list:
            self.assertEqual(call.kwargs["grid_size"], 10)
            self.assertTrue(call.kwargs["scan_all_frontiers"])

    def test_initial_probability_calibrates_uphill_moves(self):
        data = inputs([1], pins=[[0, 0]], external=[[0, 0, 1]])
        problem = Problem.from_inputs(**data)
        start = np.array([[0.0, 0.0, 1.0, 1.0]])
        worse = np.array([[2.0, 0.0, 1.0, 1.0]])
        for probability, accepted in ((0.25, 0), (0.85, 1)):
            with (
                self.subTest(p=probability),
                patch("baseline_solver.search.np.random.default_rng") as make_rng,
                patch("baseline_solver.search.relocate", return_value=worse),
            ):
                rng = make_rng.return_value
                rng.random.side_effect = [0.9, 0.5]
                rng.choice.return_value = 0
                rng.normal.return_value = np.zeros(2)
                config = BaselineConfig(sa_steps=1, sa_initial_uphill_probability=probability)
                best, stats = anneal(problem, start, [], config, np.inf)
                self.assertEqual(stats["uphill_proposals"], 1)
                self.assertEqual(stats["uphill_accepted"], accepted)
                np.testing.assert_array_equal(best, start)

    def test_invalid_search_parameters(self):
        for size in (0, -3, 1.5, True):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "legalization_grid_size"),
            ):
                BaselineConfig(legalization_grid_size=size)
        for probability in (0.0, 1.0, float("nan")):
            with (
                self.subTest(p=probability),
                self.assertRaisesRegex(ValueError, "sa_initial_uphill_probability"),
            ):
                BaselineConfig(sa_initial_uphill_probability=probability)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
