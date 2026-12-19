"""Official solve() adapter for initialization, legalization, LP and optional SA."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "FloorSet" / "iccad2026contest"))
from iccad2026_evaluate import FloorplanOptimizer

from baseline_solver.core import (
    Problem,
    anchor_trial,
    feasible,
    initial_geometry,
    legalize,
    metrics,
    pack_outline,
)
from baseline_solver.search import (
    BaselineConfig,
    anneal,
    compact,
    empty_sa_stats,
    improves_compaction,
    refine_wire,
    screening_score,
)

CONTACT_PREVIEW_RATIO = 1.03


def _outline_trials(problem, dims, centers, deadline, *, anchored=False, reserve_perimeter=False):
    if time.perf_counter() >= deadline:
        return
    first_factor = 1.25
    first = pack_outline(problem, dims, centers, first_factor, deadline)
    yield first_factor, False, first
    # Tighten a successful frame or widen a failed one. Try the shared midpoint
    # with both placement orders before spending time on either extreme again.
    second = 1.12 if first is not None else 1.50
    midpoint = (first_factor + second) / 2
    midpoint_fits = False
    for factor, group_priority in (
        (second, False),
        (midpoint, True),
        (midpoint, False),
        (first_factor, True),
        (second, True),
    ):
        if (anchored or reserve_perimeter) and not group_priority:
            # Save attempts for anchored and perimeter-aware trials.
            continue
        if time.perf_counter() >= deadline:
            return
        alternative = pack_outline(
            problem, dims, centers, factor, deadline, group_priority=group_priority
        )
        if factor == midpoint and alternative is not None:
            midpoint_fits = True
        yield factor, group_priority, alternative

    # Try a tighter intermediate frame if the midpoint fit, or a wider one otherwise.
    neighbor = min(first_factor, second) if midpoint_fits else max(first_factor, second)
    fourth = (midpoint + neighbor) / 2
    for group_priority in (True,) if reserve_perimeter else (True, False):
        if time.perf_counter() >= deadline:
            return
        yield (
            fourth,
            group_priority,
            pack_outline(problem, dims, centers, fourth, deadline, group_priority=group_priority),
        )


def _anchor_axes(problem):
    """Return axes for the regular and tight frames, counting only reachable edges."""
    anchors = problem.targets[problem.preplaced]
    if not len(anchors):
        return None, None
    codes = problem.constraints[problem.preplaced, 4]
    high = anchors[:, :2] + anchors[:, 2:]
    reachable = high.max(axis=0) - high < 1e-6
    right, top = ((codes[:, None] & np.array([2, 4]) != 0) & reachable).sum(axis=0)
    if not right and not top:
        return None, None
    # Keep the top-aligned frame when possible. On the tighter frame give
    # preference to the side that can satisfy more preplaced blocks.
    return int(top > 0), int(top >= right)


def _prefer_distinct_trial(shortlist):
    """Use the single LP preview for a different packing order on a close tie."""
    if len(shortlist) < 3:
        return
    score, _, info = shortlist[0]
    if not info.get("perimeter") or not shortlist[1][2].get("perimeter"):
        return
    for i in range(2, len(shortlist)):
        if shortlist[i][0] > CONTACT_PREVIEW_RATIO * score:
            break
        if not shortlist[i][2].get("perimeter"):
            shortlist.insert(1, shortlist.pop(i))
            return


def _select_outline(
    problem,
    dims,
    centers,
    deadline,
    outline,
    *,
    shortlist=None,
    reserve_perimeter=False,
    refit_anchors=False,
):
    best = None
    best_metrics = None
    best_score = float("inf")
    regular_axis = axis = None
    if reserve_perimeter:
        regular_axis, axis = _anchor_axes(problem)
    elif shortlist is not None:
        sides = problem.constraints[problem.preplaced, 4]
        if (sides & 4).any():
            regular_axis = axis = 1
        elif (sides & 2).any():
            regular_axis = axis = 0

    def consider(candidate, factor, grouped, follow_groups=False, anchor_axis=None, perimeter=None):
        nonlocal best, best_metrics, best_score
        outline["attempted"] += 1
        if candidate is None:
            return
        outline["completed"] += 1
        value = metrics(problem, candidate)
        info = {"area_factor": factor, "group_priority": grouped, "follow_groups": follow_groups}
        if perimeter is not None:
            info["perimeter"] = perimeter
        if anchor_axis is not None or shortlist is not None:
            info["anchor_axis"] = anchor_axis
        score = value["objective"]
        if shortlist is not None:
            score = screening_score(problem, value)
            shortlist.append((score, candidate, info))
        if score < best_score:
            best, best_metrics, best_score = candidate, value, score
            outline["selected"] = info

    def try_grouped(factor, trial_axis, perimeter=None):
        if time.perf_counter() >= deadline:
            return
        candidate = pack_outline(
            problem,
            dims,
            centers,
            factor,
            deadline,
            group_priority=True,
            anchor_axis=trial_axis,
            perimeter=perimeter,
        )
        consider(candidate, factor, True, anchor_axis=trial_axis, perimeter=perimeter)

    for factor, grouped, candidate in _outline_trials(
        problem,
        dims,
        centers,
        deadline,
        anchored=axis is not None,
        reserve_perimeter=reserve_perimeter,
    ):
        consider(candidate, factor, grouped)

    if axis is not None:
        try_grouped(1.185, regular_axis)
        try_grouped(1.12 if reserve_perimeter else 1.25, axis)

    if reserve_perimeter:
        # Replace area-first trials, keeping the eight regular attempts. An
        # anchored layout can use the first group retry for a wider outline.
        needs_retry = best_metrics is None or any(best_metrics["soft_counts"].values())
        # When most packings failed, a short budget may only fit one more
        # complete outline. Try the wider anchored perimeter first. Keep the
        # original order for the two-candidate LP preview.
        wide_first = (
            axis is not None
            and shortlist is None
            and needs_retry
            and 2 * outline["completed"] < outline["attempted"]
        )
        if wide_first:
            try_grouped(1.25, axis, "wide")
        try_grouped(1.185, axis, "compact")
        if axis is None:
            try_grouped(1.12, None, "compact")
            try_grouped(1.25, None, "wide")
        elif needs_retry and not wide_first:
            try_grouped(1.25, axis, "compact" if shortlist is not None else "wide")

    if (
        refit_anchors
        and shortlist
        and outline["attempted"] < 10
        and best_metrics["soft_counts"]["boundary"]
        and not best_metrics["soft_counts"]["grouping"]
        and deadline - time.perf_counter() >= 0.04
    ):
        plan = anchor_trial(problem, dims, centers, best, outline["selected"])
        if plan is not None:
            sizes, points, info, detail = plan
            outline["attempted"] += 1
            outline["refit"] = detail
            candidate = pack_outline(problem, sizes, points, deadline=deadline, **info)
            if candidate is not None:
                outline["completed"] += 1
                value = metrics(problem, candidate)
                score = screening_score(problem, value)
                old, new = best_metrics["soft_counts"], value["soft_counts"]
                if (
                    new["boundary"] < old["boundary"]
                    and not new["grouping"]
                    and new["mib"] <= old["mib"]
                    and value["objective"] < best_metrics["objective"]
                    and score < best_score
                ):
                    info["refit"] = True
                    shortlist.append((score, candidate, info))
                    best, best_metrics, best_score = candidate, value, score
                    outline["selected"] = info

    # All retries share the ten-attempt limit.
    for factor in (1.25, 1.12):
        if outline["attempted"] >= 10:
            break
        if best_metrics is None or time.perf_counter() >= deadline:
            break
        counts = best_metrics["soft_counts"]
        if not counts["grouping"] and counts["boundary"] < 2:
            break
        if reserve_perimeter and factor == 1.25:
            if axis is not None and counts["boundary"]:
                continue
            if axis is not None or outline["completed"] < 4:
                try_grouped(factor, axis, "compact" if axis is None else None)
                continue
        candidate = pack_outline(problem, dims, centers, factor, deadline, follow_groups=True)
        consider(candidate, factor, True, follow_groups=True)
    if shortlist is not None:
        shortlist.sort(key=lambda trial: trial[0])
        if reserve_perimeter:
            _prefer_distinct_trial(shortlist)
    return best


def _retry_loose_layout(problem, dims, centers, config, deadline, outline, refinement, layout):
    """Spend one unused packing attempt only on a persistently loose result."""
    if outline["attempted"] >= 10 or deadline - time.perf_counter() < 0.14:
        return None
    current = metrics(problem, layout)
    if current["bbox_area"] <= 1.10 * problem.area_scale:
        return None
    # An unanchored frame can free a long pinned edge. With all sides met,
    # change the packing order to keep connected groups close instead.
    info = dict(group_priority=True, anchor_axis=None)
    if current["soft_counts"]["boundary"]:
        info.update(area_factor=1.185, perimeter="wide", follow_groups=False)
    else:
        info.update(area_factor=1.25, follow_groups=True)
    if info == outline["selected"]:
        return None
    retry = {"trial": info, "accepted": False, "lp_statuses": []}
    refinement["retry"] = retry
    outline["attempted"] += 1
    seed = pack_outline(problem, dims, centers, deadline=deadline, **info)
    if seed is None:
        return None
    outline["completed"] += 1
    trial = {"reassigned": [], "polish": None}
    candidate, statuses = compact(
        problem,
        seed,
        replace(config, lp_passes=min(6, config.lp_passes)),
        deadline,
        refinement=trial,
        adaptive_after=3,
    )
    retry["lp_statuses"] = statuses
    if not statuses or statuses[0] != "accepted":
        return None
    value = metrics(problem, candidate)
    retry.update(original=current, candidate=value)
    if not improves_compaction(current, value):
        return None
    retry.update(accepted=True, original_outline=outline["selected"])
    refinement.update(trial)
    refinement["alternative_selected"] = False
    outline["selected"] = info
    return seed, candidate, statuses


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose=False, config: BaselineConfig | None = None):
        super().__init__(verbose)
        self.config = config or BaselineConfig()
        self.last_run = {}

    def solve(
        self,
        block_count,
        area_targets,
        b2b_connectivity,
        p2b_connectivity,
        pins_pos,
        constraints,
        target_positions=None,
    ):
        return self.solve_with_initial_guess(
            block_count,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            constraints,
            target_positions,
        )

    def solve_with_initial_guess(
        self,
        block_count,
        area_targets,
        b2b_connectivity,
        p2b_connectivity,
        pins_pos,
        constraints,
        target_positions=None,
        initial_guess=None,
        *,
        started_at=None,
    ):
        """Accept optional N x 4 xywh predictions and project the hard geometry."""
        started = time.perf_counter()
        # The GNN adapter starts this same clock before encoding the input.
        origin = started if started_at is None else started_at
        limit = max(self.config.max_seconds, 0.0)
        target = self.config.target_seconds(block_count)
        deadline = origin + target
        reserve = min(0.012, target * 0.05)
        search_deadline = deadline - reserve
        problem = Problem.from_inputs(
            block_count,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            constraints,
            target_positions,
        )
        dims, centers, units = initial_geometry(problem, initial_guess)
        after_initialization = time.perf_counter()
        layout = None
        greedy_seconds = 0.0
        outline = {"attempted": 0, "completed": 0, "selected": None}
        refine = self.config.use_refinement(problem.n)
        shortlist = [] if refine else None
        refinement = {
            "enabled": refine,
            "compared": False,
            "alternative_selected": False,
            "reassigned": [],
            "polish": None,
        }
        if self.config.second_initialization and len(problem.movable):
            # Keep time for joint LP even when all ten outlines are attempted.
            packing_deadline = started + max(0.0, search_deadline - started) * 0.60
            layout = _select_outline(
                problem,
                dims,
                centers,
                packing_deadline,
                outline,
                shortlist=shortlist,
                reserve_perimeter=self.config.optimize_contacts
                and ((problem.constraints[:, 4] > 0).any() or bool(problem.groups)),
                refit_anchors=refine
                and self.config.optimize_contacts
                and self.config.refit_anchors,
            )
        if layout is None:
            # An expired packing budget or an outline that cannot fit still needs a legal seed.
            greedy_start = time.perf_counter()
            layout = legalize(
                problem,
                dims,
                centers,
                grid_size=self.config.legalization_grid_size,
                deadline=origin + limit - reserve,
            )
            greedy_seconds = time.perf_counter() - greedy_start
        legal_layout = layout.copy()
        after_legalization = time.perf_counter()
        # Only mandatory legalization can borrow from the fallback budget.
        remaining = max(0.0, search_deadline - after_legalization)
        lp_deadline = search_deadline
        if self.config.sa_steps > 0:
            lp_deadline = after_legalization + min(0.60, remaining * 0.70)
        alternative = None
        threshold = CONTACT_PREVIEW_RATIO if self.config.optimize_contacts else 1.02
        if shortlist and len(shortlist) > 1 and shortlist[1][0] <= threshold * shortlist[0][0]:
            alternative = shortlist[1][1]
        layout, lp_statuses = compact(
            problem,
            layout,
            self.config,
            lp_deadline,
            alternative=alternative,
            refinement=refinement,
        )
        if refinement["alternative_selected"]:
            legal_layout = alternative.copy()
            outline["selected"] = shortlist[1][2]
        if (
            shortlist
            and self.config.guard_compaction
            and self.config.optimize_contacts
            and self.config.lp_passes >= 5
        ):
            recovered = _retry_loose_layout(
                problem, dims, centers, self.config, lp_deadline, outline, refinement, layout
            )
            if recovered is not None:
                refinement["retry"]["original_lp_statuses"] = lp_statuses
                legal_layout, layout, lp_statuses = recovered
        if refine and self.config.refine_wire and self.config.lp_passes >= 5:
            layout = refine_wire(
                problem, layout, lp_deadline, refinement, extend=self.config.extend_wire
            )
        lp_layout = layout.copy()
        after_lp = time.perf_counter()
        if self.config.sa_steps > 0:
            sa_deadline = deadline - min(0.045, target * 0.05)
            layout, sa_stats = anneal(problem, layout, units, self.config, sa_deadline)
            sa_seconds = time.perf_counter() - after_lp
        else:
            sa_stats = empty_sa_stats("disabled")
            sa_seconds = 0.0
        if not feasible(problem, layout):
            raise RuntimeError("Final hard-constraint check failed")
        lp_metrics = metrics(problem, lp_layout)
        self.last_run = {
            "config": asdict(self.config),
            "budget": {
                "target_seconds": target,
                "limit_seconds": limit,
                "postprocessing_target_seconds": max(0.0, deadline - started),
                "legalization_exceeded_target": after_legalization > deadline,
            },
            "initial_guess_supplied": initial_guess is not None,
            "greedy_legalization_seconds": greedy_seconds,
            "stage_seconds": {
                "initialization": after_initialization - started,
                "legalization": after_legalization - after_initialization,
                "lp": after_lp - after_legalization,
                "sa": sa_seconds,
            },
            "lp_statuses": lp_statuses,
            "outline": outline,
            "refinement": refinement,
            "sa": sa_stats,
            "stage_metrics": {
                "legalization": metrics(problem, legal_layout),
                "lp": lp_metrics,
                "sa": metrics(problem, layout) if self.config.sa_steps > 0 else lp_metrics.copy(),
            },
            "layouts": {"legalization": legal_layout, "lp": lp_layout, "sa": layout.copy()},
        }
        solution = [tuple(float(v) for v in row) for row in layout]
        self.last_run["stage_seconds"]["total"] = time.perf_counter() - origin
        return solution
