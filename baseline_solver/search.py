from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
import time
import warnings
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog, OptimizeWarning
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix

from .core import (
    Problem,
    _missing_sides,
    bbox,
    feasible,
    metrics,
    overlap_pairs,
    place_block,
    repair,
    soft_counts,
)


# End-to-end targets, including any GNN inference. The last tier also covers
# out-of-range designs larger than those in the public validation set.
TIME_TARGETS = ((40, 0.25), (60, 0.45), (80, 0.65), (100, 0.95), (110, 1.10), (120, 1.25))


@dataclass
class BaselineConfig:
    max_seconds: float = 2.0
    seed: int = 42
    lp_passes: int = 12
    sa_steps: int = 0
    stagnation_steps: int = 40
    second_initialization: bool = True
    legalization_grid_size: int = 18
    sa_initial_uphill_probability: float = 0.25
    dynamic_budget: bool = True
    refine_large: bool = True
    optimize_contacts: bool = True
    guard_compaction: bool = True
    refine_wire: bool = True
    refit_anchors: bool = True
    extend_wire: bool = True

    def use_refinement(self, block_count: int) -> bool:
        return self.refine_large and block_count >= 81 and self.lp_passes > 0

    def target_seconds(self, block_count: int) -> float:
        limit = max(0.0, self.max_seconds)
        if not self.dynamic_budget:
            return limit
        target = next((s for n, s in TIME_TARGETS if block_count <= n), TIME_TARGETS[-1][1])
        return min(target, limit)

    def __post_init__(self):
        size = self.legalization_grid_size
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
            raise ValueError("legalization_grid_size must be a positive integer")
        if not 0 < self.sa_initial_uphill_probability < 1:
            raise ValueError("sa_initial_uphill_probability must be between 0 and 1 (exclusive)")


def axis_separations(layout: np.ndarray, axis: int) -> np.ndarray:
    """Only pairs with overlapping projections on the stationary axis can collide."""
    order = np.argsort(layout[:, axis], kind="stable")
    other = 1 - axis
    start = layout[order, other]
    end = start + layout[order, other + 2]
    intersects = (start[:, None] < end) & (end[:, None] > start)
    i, j = np.nonzero(np.triu(intersects, 1))
    return np.column_stack((order[i], order[j]))


class Rows:
    def __init__(self):
        self.indptr, self.c, self.v, self.b = [0], [], [], []

    def add(self, terms, rhs):
        for col, value in terms:
            self.c.append(col)
            self.v.append(value)
        self.indptr.append(len(self.c))
        self.b.append(rhs)

    def separate(self, left, right):
        """Append left - right <= 0 in the same row order as individual add() calls."""
        n = len(left)
        offset = len(self.c)
        self.indptr.extend(range(offset + 2, offset + 2 * n + 1, 2))
        self.c.extend(np.column_stack((left, right)).ravel().tolist())
        self.v.extend([1, -1] * n)
        self.b.extend([0] * n)

    def matrix(self, n):
        if not self.b:
            return None, None
        matrix = csr_matrix(
            (
                np.asarray(self.v, dtype=float),
                np.asarray(self.c, dtype=np.int32),
                np.asarray(self.indptr, dtype=np.int32),
            ),
            shape=(len(self.b), n),
        )
        matrix.sum_duplicates()
        return matrix, np.asarray(self.b)


def group_contacts(problem: Problem, layout: np.ndarray):
    i, j = problem.group_pairs
    if not len(i):
        return []
    start = layout[:, :2]
    end = start + layout[:, 2:]
    depth = np.minimum(end[i], end[j]) - np.maximum(start[i], start[j])
    rows, axes = np.nonzero((depth == 0) & (depth[:, ::-1] > 0))
    a, b = i[rows], j[rows]
    forward = end[a, axes] == start[b, axes]
    first, second = np.where(forward, a, b), np.where(forward, b, a)
    return list(zip(axes.tolist(), first.tolist(), second.tolist(), depth[rows, 1 - axes].tolist()))


def _solve_lp(cost, bounds, ub, eq, time_limit, deadline):
    a_ub, b_ub = ub.matrix(len(cost))
    a_eq, b_eq = eq.matrix(len(cost))
    if deadline is not None:
        remaining = deadline - time.perf_counter()
        if remaining <= 0.005:
            return None
        time_limit = min(time_limit, remaining)
    with warnings.catch_warnings():
        # SciPy forwards this documented HiGHS option to its native solver.
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected:.*threads", category=OptimizeWarning
        )
        return linprog(
            cost,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={
                "time_limit": max(time_limit, 0.005),
                "threads": 1,
                "simplex_dual_edge_weight_strategy": "devex",
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )


def compact_axis(problem: Problem, layout: np.ndarray, axis: int, time_limit: float, deadline=None):
    n = problem.n
    lo, hi = bbox(layout)
    wire_edges = [(int(i), int(j), float(w)) for i, j, w in problem.b2b if w > 0]
    pin_edges = [(int(p), int(i), float(w)) for p, i, w in problem.p2b if w > 0]
    variable_count = n + 2 + len(wire_edges) + len(pin_edges)
    c = np.zeros(variable_count)
    c[n] = -0.5 * (hi[1 - axis] - lo[1 - axis]) / problem.area_scale
    c[n + 1] = -c[n]
    bounds = (
        [(0.0, None)] * n + [(None, None), (None, None)] + [(0.0, None)] * (variable_count - n - 2)
    )
    for i in np.flatnonzero(problem.preplaced):
        coordinate = float(problem.targets[i, axis])
        bounds[i] = (coordinate, coordinate)
    ub, eq = Rows(), Rows()
    for i in range(n):
        ub.add([(n, 1.0), (i, -1.0)], 0.0)
        ub.add([(i, 1.0), (n + 1, -1.0)], -layout[i, axis + 2])
    for first, second in axis_separations(layout, axis):
        ub.add([(first, 1.0), (second, -1.0)], -layout[first, axis + 2])
    contacts = group_contacts(problem, layout)
    for contact_axis, first, second, depth in contacts:
        if contact_axis == axis:
            eq.add([(second, 1.0), (first, -1.0)], layout[first, axis + 2])
        else:
            # Preserve a positive-length intersection along the shared edge.
            margin = min(depth * 0.25, problem.length_scale * 1e-5)
            ub.add([(first, 1.0), (second, -1.0)], layout[second, axis + 2] - margin)
            ub.add([(second, 1.0), (first, -1.0)], layout[first, axis + 2] - margin)
    low_bit, high_bit = (1, 2) if axis == 0 else (8, 4)
    for i, code in enumerate(problem.constraints[:, 4]):
        if code & low_bit and abs(layout[i, axis] - lo[axis]) < 1e-6:
            eq.add([(i, 1.0), (n, -1.0)], 0.0)
        if code & high_bit and abs(layout[i, axis] + layout[i, axis + 2] - hi[axis]) < 1e-6:
            eq.add([(i, 1.0), (n + 1, -1.0)], -layout[i, axis + 2])
    variable = n + 2
    for i, j, weight in wire_edges:
        offset = (layout[i, axis + 2] - layout[j, axis + 2]) / 2
        ub.add([(i, 1.0), (j, -1.0), (variable, -1.0)], -offset)
        ub.add([(i, -1.0), (j, 1.0), (variable, -1.0)], offset)
        c[variable] = 0.5 * weight / problem.wire_scale
        variable += 1
    for pin, i, weight in pin_edges:
        offset = problem.pins[pin, axis] - layout[i, axis + 2] / 2
        ub.add([(i, 1.0), (variable, -1.0)], offset)
        ub.add([(i, -1.0), (variable, -1.0)], -offset)
        c[variable] = 0.5 * weight / problem.wire_scale
        variable += 1
    result = _solve_lp(c, bounds, ub, eq, time_limit, deadline)
    if result is None:
        return layout, "budget_exhausted"
    if not result.success:
        return layout, f"solver_status_{result.status}"
    candidate = layout.copy()
    candidate[:, axis] = result.x[:n]
    candidate[problem.preplaced] = problem.targets[problem.preplaced]
    # Restore exact floating-point edge contacts when the LP equality drifted.
    for contact_axis, first, second, _ in contacts:
        if contact_axis != axis:
            continue
        if not problem.preplaced[second]:
            candidate[second, axis] = candidate[first, axis] + candidate[first, axis + 2]
        elif not problem.preplaced[first]:
            candidate[first, axis] = candidate[second, axis] - candidate[first, axis + 2]
    try:
        if len(overlap_pairs(candidate)):
            candidate = repair(problem, candidate)
    except (ValueError, RuntimeError):
        return layout, "numerical_repair_failed"
    if not feasible(problem, candidate):
        return layout, "hard_check_failed"
    if metrics(problem, candidate)["objective"] < metrics(problem, layout)["objective"] - 1e-10:
        return candidate, "accepted"
    return layout, "no_improvement"


def _wire_gradient(problem: Problem, centers: np.ndarray, smoothing=0.0) -> np.ndarray:
    """Damp sign changes near aligned centers in the final LP rounds."""

    def slope(delta):
        return np.clip(delta / smoothing, -1, 1) if smoothing else np.sign(delta)

    gradient = np.zeros_like(centers)
    for axis in (0, 1):
        xy = centers[:, axis]
        gradient[:, axis] = (slope(xy[:, None] - xy) * problem.weights).sum(axis=1) + (
            slope(xy[:, None] - problem.pins[:, axis]) * problem.pin_weights
        ).sum(axis=1)
    return gradient


def _separate_edges(edges: np.ndarray, radius: float, ub: Rows):
    """Keep a separating axis for each pair and identify exposed outline edges."""
    # A directed gap is positive when the column block follows the row block.
    dx = edges[None, :, 0] - edges[:, None, 2]
    dy = edges[None, :, 1] - edges[:, None, 3]
    exposed = np.empty(edges.shape, dtype=bool)
    for axis, gap, preferred in (
        (0, dx, dx >= np.maximum(dy, dy.T)),
        (1, dy, dy > np.maximum(dx, dx.T)),
    ):
        ordered = preferred & (gap >= 0)
        exposed[:, axis] = ~ordered.any(axis=0)
        exposed[:, axis + 2] = ~ordered.any(axis=1)
        # Gaps above twice the movement limit cannot close. An intervening
        # positive-width block implies the same separation via two shorter
        # gaps. Such chains also put all interior blocks inside the frame.
        graph = ordered & (gap <= 2 * radius)
        first, second = np.nonzero(graph)
        if len(first):
            implied = (graph[first] & graph.T[second]).any(axis=1)
            ub.separate(4 * first[~implied] + axis + 2, 4 * second[~implied] + axis)
    return exposed


def _shape_rows(
    problem: Problem,
    layout: np.ndarray,
    ub: Rows,
    eq: Rows,
    *,
    polish=False,
    adaptive=False,
    compress=False,
    wire_only=False,
    wide=False,
):
    masters = {}
    if adaptive:
        for group in problem.mib:
            if not problem.fixed[group].any() and np.ptp(problem.areas[group]) == 0:
                masters.update(dict.fromkeys(group, int(group[0])))
    for i in problem.movable:
        left = 4 * int(i)
        bottom, right, top = left + 1, left + 2, left + 3
        w, h = layout[i, 2:]
        if i in masters and i != masters[i]:
            # One tangent for the master. All copies share both dimensions.
            for edge in (left, bottom):
                other = 4 * masters[i] + edge - left
                eq.add([(edge + 2, 1), (edge, -1), (other + 2, -1), (other, 1)], 0)
            continue
        if problem.fixed[i] or (problem.constraints[i, 2] > 0 and i not in masters):
            eq.add([(right, 1), (left, -1)], w)
            eq.add([(top, 1), (bottom, -1)], h)
            continue
        # Tangent at (w, A/w): w' = w(1+t), h' = (A/w)(1-t).
        # |t| <= 0.09 keeps area A(1-t²) within 0.81% of the ORIGINAL target.
        area = problem.areas[i]
        if wire_only:
            # Recenter both dimensions around the slot's aspect ratio. A
            # provisional exchange can have a different area from its slot.
            w *= math.sqrt(area / (w * h))
        h = area / w
        tangent = [(right, h), (left, -h), (top, w), (bottom, -w)]
        if wide:
            # For normalized width x and height y, each chord of y=.9901/x
            # over [l,r] gives lr*y + .9901*x >= .9901*(l+r). Convexity
            # keeps xy >= .9901 throughout. The upper sum caps xy at 1.00953.
            low, high = 0.86, 1.14
            ub.add(tangent, 2.0095 * area)
            for a, b in ((low, 0.93), (0.93, 1.0), (1.0, 1.07), (1.07, high)):
                dx, dy = 0.9901 * h, a * b * w
                ub.add(
                    [(right, -dx), (left, dx), (top, -dy), (bottom, dy)],
                    -0.9901 * area * (a + b),
                )
        elif compress or wire_only:
            # For x=w'/w and z=x/f, each lower tangent implies
            # area/A >= 1-(z-1)^2-(2-bottom_line)*z. The tightest tangent
            # has |z-1| <= .032 for wire, <= .041 for compression.
            # Both bands keep the area within 1% of the original target.
            if wire_only:
                low, high = 0.91, 1.09
                factors, bottom_line, top_line = (0.94, 1.0, 1.06), 1.9915, 2.008
            else:
                low, high = 0.89, 1.11
                factors, bottom_line, top_line = (0.925, 1.0, 1.075), 1.9941, 2.006
            ub.add(tangent, top_line * area)
            for f in factors:
                ub.add(
                    [(right, -h / f), (left, h / f), (top, -w * f), (bottom, w * f)],
                    -bottom_line * area,
                )
        elif polish:
            # h' = A/w * (1-t-d), -0.004 <= d <= 0.0065, |t| <= 0.035.
            # Area shortfall t² + d(1+t) <= 0.0079525, still below 0.81%.
            # A small surplus (at most 0.4004%) lets neighbors close gaps.
            ub.add(tangent, (2.004 if adaptive else 2) * area)
            ub.add([(col, -v) for col, v in tangent], -(2 - 0.0065) * area)
            low, high = 0.965, 1.035
        else:
            eq.add(tangent, 2 * area)
            low, high = 0.91, 1.09
        ub.add([(right, 1), (left, -1)], high * w)
        ub.add([(left, 1), (right, -1)], -low * w)


def compact_joint(
    problem: Problem,
    layout: np.ndarray,
    deadline: float,
    *,
    permutation=None,
    polish=False,
    adaptive=False,
    wire_only=False,
    wide=False,
    pull_side=None,
):
    """One successive LP step on all rectangle edges and the four bounding edges."""
    if time.perf_counter() >= deadline:
        return layout, "budget_exhausted"
    # A provisional slot can have the wrong area. Compare only to the last
    # feasible incumbent and return it on every unsuccessful path.
    incumbent = layout
    if permutation is not None:
        layout = layout[permutation]
    n = problem.n
    lo, hi = bbox(layout)
    compress = adaptive and not polish and np.prod(hi - lo) > 1.05 * problem.area_scale
    edges = np.empty((n + 1, 4))
    edges[:n, :2] = layout[:, :2]
    edges[:n, 2:] = layout[:, :2] + layout[:, 2:]
    edges[n, :2], edges[n, 2:] = lo, hi
    if wire_only:
        radius, smoothing, wire_weight = 0.025, 0.007, 1.0
    elif polish:
        radius, smoothing, wire_weight = (0.012, 0.008, 0.8) if adaptive else (0.012, 0.0, 1.0)
    elif adaptive:
        radius, smoothing, wire_weight = 0.045, 0.02, 0.24 if compress else 0.48
    else:
        radius, smoothing, wire_weight = 0.045, 0.0, 0.5
    radius *= problem.length_scale
    lower, upper = edges - radius, edges + radius
    lower[:n] = np.maximum(lower[:n], 0)
    if wire_only:
        lower[n, :2], upper[n, 2:] = lo, hi
    anchors = np.flatnonzero(problem.preplaced)
    lower[anchors] = upper[anchors] = edges[anchors]

    # Linearize wire length and box area locally, then check the exact objective.
    # Center coordinates are averages of opposite edges.
    cost = np.empty_like(edges)
    gradient = _wire_gradient(
        problem, layout[:, :2] + layout[:, 2:] / 2, smoothing * problem.length_scale
    )
    cost[:n, :2] = cost[:n, 2:] = gradient * (wire_weight / problem.wire_scale)
    cost[n, :2] = -(hi - lo)[::-1] / problem.area_scale
    cost[n, 2:] = -cost[n, :2]
    if wire_only:
        # Focus the area derivative on the unmet edge. All four sides stay
        # inside the old frame, even when an entire row could slide.
        weight = np.full(4, 0.04)
        if pull_side is not None:
            weight[pull_side] = 6.0
        cost[n] *= weight
    ub, eq = Rows(), Rows()
    exposed = _separate_edges(edges[:n], radius, ub)
    _shape_rows(
        problem,
        layout,
        ub,
        eq,
        polish=polish,
        adaptive=adaptive,
        compress=compress,
        wire_only=wire_only,
        wide=wide,
    )
    for axis, i, j, depth in group_contacts(problem, layout):
        eq.add([(4 * i + axis + 2, 1), (4 * j + axis, -1)], 0)
        # A shared corner alone does not connect the two group members.
        margin = min(depth * 0.5, 0.02)
        ub.add([(4 * i + 1 - axis, 1), (4 * j + 3 - axis, -1)], -margin)
        ub.add([(4 * j + 1 - axis, 1), (4 * i + 3 - axis, -1)], -margin)
    gaps = np.abs(edges[:n] - edges[n])
    required = (problem.constraints[:, 4, None] & [1, 8, 2, 4]) != 0
    attached = required & (gaps < 1e-6)
    for rows, mask in ((eq, attached), (ub, exposed & ~attached & (gaps <= 2 * radius))):
        i, side = np.nonzero(mask)
        block, frame = 4 * i + side, 4 * n + side
        rows.separate(np.where(side < 2, frame, block), np.where(side < 2, block, frame))
    if not wire_only:
        for i, side in zip(*np.nonzero(required & ~attached)):
            pull = (5 if side >= 2 else -5) / (problem.n_soft * problem.length_scale)
            cost[i, side] -= pull
            cost[n, side] += pull

    bounds = np.column_stack((lower.ravel(), upper.ravel()))
    result = _solve_lp(cost.ravel() * problem.length_scale, bounds, ub, eq, 0.15, deadline)
    if result is None:
        return incumbent, "budget_exhausted"
    if not result.success:
        return incumbent, f"solver_status_{result.status}"
    # Round both sides of each contact on the same binary grid before subtracting.
    # A one-ulp discrepancy can otherwise create an overlap or break a group.
    grid = 2**23
    corners = np.rint(result.x[: 4 * n].reshape(n, 4) * grid) / grid
    candidate = np.column_stack((corners[:, :2], corners[:, 2:] - corners[:, :2]))
    candidate[problem.fixed, 2:] = problem.targets[problem.fixed, 2:]
    candidate[anchors] = problem.targets[anchors]
    if not feasible(problem, candidate):
        return incumbent, "hard_check_failed"
    current, proposed = metrics(problem, incumbent), metrics(problem, candidate)
    if wire_only:
        new_lo, new_hi = bbox(candidate)
        inward = np.r_[new_lo - lo, hi - new_hi]
        if (
            np.any(inward < 0)
            or (pull_side is not None and inward[pull_side] <= 0)
            or proposed["hpwl"] > current["hpwl"]
            or not _preserves_contacts(current, proposed)
        ):
            return incumbent, "no_improvement"
    if adaptive and proposed["soft_counts"]["mib"] > current["soft_counts"]["mib"]:
        return incumbent, "no_improvement"
    if proposed["objective"] < current["objective"] - 1e-10:
        return candidate, "accepted"
    return incumbent, "no_improvement"


def screening_score(problem: Problem, value: dict) -> float:
    """Discount whitespace that can still be removed by the joint LP."""
    area = value["bbox_area"] / problem.area_scale
    quality = value["hpwl"] / problem.wire_scale + 1.0 + 0.35 * (area - 1.0)
    return 0.5 * quality * math.exp(2 * value["violations_relative"])


def forecast_area_ratio(initial: float, preview: float, anchored: float = 0.0) -> float:
    """Extrapolate four more passes of the observed fractional whitespace removal.

    All areas are divided by the sum of effective block areas. Leave a small
    packing allowance, or the span of immutable anchors if that is larger.
    A dense or expanding preview gets no credit for unobserved shrinkage.
    """
    floor = max(1.02, anchored)
    if not floor < preview < initial:
        return preview
    remaining = (preview - floor) / (initial - floor)
    return floor + (preview - floor) * remaining**4


def _forecast_switch(problem, seeds, previews, winner, log):
    """Override the discounted-area ranking only for a material, low-risk gain."""
    anchors = problem.targets[problem.preplaced]
    anchored = 0.0
    if len(anchors):
        lo, hi = bbox(anchors)
        anchored = float(np.prod(hi - lo) / problem.area_scale)
    ratios = [
        forecast_area_ratio(
            seed["bbox_area"] / problem.area_scale,
            value["bbox_area"] / problem.area_scale,
            anchored,
        )
        for seed, value in zip(seeds, previews)
    ]
    current, other = previews[winner], previews[1 - winner]
    gain = ratios[winner] - ratios[1 - winner]
    # A smaller starting outline is already reflected in the screening score.
    # Only observed extra shrinkage can justify paying for additional wire.
    removed = [start["bbox_area"] - end["bbox_area"] for start, end in zip(seeds, previews)]
    extra = (removed[1 - winner] - removed[winner]) / problem.area_scale
    allowance = max(0.0, min(0.02, gain, extra))
    if ratios[winner] <= 1.06 or gain < 0.01:
        decision = "low_gain"
    elif not _preserves_contacts(current, other):
        decision = "soft_limit"
    elif other["hpwl"] > current["hpwl"] * (1 + allowance):
        decision = "wire_limit"
    elif other["objective"] > current["objective"] * 1.02:
        decision = "objective_limit"
    else:
        decision = "switch"
    log.update(
        predicted_ratios=ratios,
        previous_winner=winner,
        decision=decision,
        extra_shrinkage=extra,
        wire_allowance=allowance,
    )
    return decision == "switch"


def _preserves_contacts(current, other):
    return all(other["soft_counts"][key] <= count for key, count in current["soft_counts"].items())


def _swap_deltas(problem, layout):
    """Exact HPWL changes for single exchanges of the two current centers."""
    centers = layout[:, :2] + layout[:, 2:] / 2
    distances = cdist(centers, np.vstack((centers, problem.pins)), metric="cityblock")
    weights = np.column_stack((problem.weights, problem.pin_weights))
    np.fill_diagonal(weights, 0)
    incident = weights @ distances.T
    change = incident - np.diag(incident)[:, None]
    # Moving one endpoint to the other would erase their net twice. A swap
    # preserves that distance, including the weight of any parallel edges.
    return change + change.T + 2 * problem.weights * distances[:, : problem.n]


def _anchor_side(problem, layout):
    """Find a missed side that can approach a preplaced block inside this frame."""
    anchors = layout[problem.preplaced]
    if not len(anchors):
        return None
    codes = problem.constraints[problem.preplaced, 4]
    lo, hi = bbox(layout)
    missing = _missing_sides(anchors, codes, lo, hi)
    inner_lo, inner_hi = bbox(anchors)
    blocked = _missing_sides(anchors, codes, inner_lo, inner_hi)
    # A corner must satisfy both requirements. Discard targets cut off
    # by another anchor or by the minimum total area of the blocks.
    possible = missing.any(axis=1) & ~blocked.any(axis=1)
    minimum = problem.area_scale - 0.01 * problem.areas[~problem.fixed].sum()
    gaps = np.r_[inner_lo - lo, hi - inner_hi]
    choices = []
    for sides in missing[possible]:
        span = hi - lo - (gaps * sides).reshape(2, 2).sum(axis=0)
        if np.prod(span) >= minimum:
            choices.extend((gaps[k], int(k)) for k in np.flatnonzero(sides))
    return min(choices)[1] if choices else None


def _edge_exchange(problem, layout, side, order, delta, gain, counts):
    """Try to reduce the depth of two neighboring slots along the same side."""
    axis = side % 2
    edge = layout[:, axis] + (layout[:, axis + 2] if side >= 2 else 0)
    frame = edge.max() if side >= 2 else edge.min()
    ids = np.flatnonzero(
        (problem.constraints[:, 4] == (1, 8, 2, 4)[side])
        & (np.abs(edge - frame) < 1e-6)
        & ~problem.fixed
        & (problem.constraints[:, 2] <= 0)
        & (order == np.arange(problem.n))
    )
    if len(ids) < 2:
        return []
    ids = ids[np.argsort(layout[ids, 1 - axis])]
    a, b = ids[:-1], ids[1:]
    gap = layout[b, 1 - axis] - layout[a, 1 - axis] - layout[a, 3 - axis]
    # The LP starts from each slot's aspect ratio scaled to the incoming
    # area. Spend at most half the predicted wire gain on relieving this edge.
    ratio = np.sqrt(problem.areas[b] / problem.areas[a])
    saved = layout[a, axis + 2] * (1 - ratio) + layout[b, axis + 2] * (1 - 1 / ratio)
    keep = (gap < 1e-6) & (np.abs(np.log(ratio)) <= 0.25) & (delta[a, b] <= 0.5 * gain)
    for k in np.argsort(-saved):
        if saved[k] <= 0:
            break
        if keep[k]:
            i, j = int(a[k]), int(b[k])
            order[i], order[j] = j, i
            if soft_counts(problem, layout[order])["grouping"] <= counts["grouping"]:
                return [(i, j)]
            order[i], order[j] = i, j
    return []


def _wire_exchanges(problem, layout, value, limit, *, wide=False, skip=(), side=None):
    """Shortlist disjoint exchanges, prioritizing a bridge or a missing side."""
    lo, hi = bbox(layout)
    start, end = layout[:, :2], layout[:, :2] + layout[:, 2:]
    sides = np.column_stack((np.abs(start - lo), np.abs(end - hi))) < 1e-6
    flags = sides @ np.array([1, 8, 2, 4])
    codes = problem.constraints[:, 4, None]
    groups = problem.constraints[:, 3]
    free = ~problem.fixed & (problem.constraints[:, 2] <= 0)
    fits = (codes & flags) == codes
    mismatch = np.abs(np.log(problem.areas[:, None] / problem.areas))
    cap, penalty = (0.60, 0.008) if wide else (0.30, 0.02)
    eligible = np.triu(fits & fits.T & free[:, None] & free & (mismatch <= cap), 1)
    for i, j in skip:
        # A rejected exchange had to enlarge the smaller slot. Give the
        # retry to a different slot or a smaller incoming block.
        small, large = (i, j) if problem.areas[i] <= problem.areas[j] else (j, i)
        larger = problem.areas >= problem.areas[large]
        eligible[small, larger] = False
        eligible[larger, small] = False
    delta = _swap_deltas(problem, layout) / max(value["hpwl"], 1e-12)
    counts = value["soft_counts"]
    missing = ~np.diag(fits)
    repair = missing[:, None] | missing
    if counts["grouping"]:
        # A free slot touching two members may join disconnected components.
        depth = np.minimum(end[:, None], end) - np.maximum(start[:, None], start)
        touches = (depth >= 0).all(axis=2) & (depth > 0).any(axis=2)
        np.fill_diagonal(touches, False)
        for group in problem.groups:
            slots = np.flatnonzero(touches[:, group].sum(axis=1) >= 2)
            repair[np.ix_(group, slots)] = True
        repair |= repair.T

    order = np.arange(problem.n)
    chosen = []
    for fixing, rank in ((True, mismatch + 10 * delta), (False, delta + penalty * mismatch**2)):
        mask = repair & (delta <= 0.01) if fixing else rank < -0.0001
        rows, cols = np.nonzero(eligible & mask)
        for pos in np.argsort(rank[rows, cols])[:24]:
            i, j = int(rows[pos]), int(cols[pos])
            if order[i] != i or order[j] != j:
                continue
            order[i], order[j] = j, i
            if fixing or groups[i] > 0 or groups[j] > 0:
                proposed = soft_counts(problem, layout[order])
                if proposed["grouping"] > counts["grouping"] or (
                    fixing and sum(proposed.values()) >= sum(counts.values())
                ):
                    order[i], order[j] = i, j
                    continue
                counts = proposed
            chosen.append((i, j))
            if len(chosen) == limit:
                if side is not None and delta[i, j] < 0:
                    chosen += _edge_exchange(
                        problem, layout, side, order, delta, -delta[i, j], counts
                    )
                return chosen
            if fixing:
                break
    return chosen


def _project_wire(problem, layout, deadline, pairs, *, wide=False, side=None):
    order = np.arange(problem.n)
    for i, j in pairs:
        order[i], order[j] = j, i
    return compact_joint(
        problem,
        layout,
        deadline,
        permutation=order,
        adaptive=True,
        wire_only=True,
        wide=wide,
        pull_side=side,
    )


def _extend_wire(problem, layout, deadline, log):
    """Test one larger area mismatch at a time after the conservative exchanges."""
    start = time.perf_counter()
    if deadline - start < 0.08:
        return layout
    original = metrics(problem, layout)
    steps = []
    log["extended_wire"] = {"before": original, "steps": steps}
    skip = []
    for attempt in range(2):
        if attempt:
            now = time.perf_counter()
            if deadline - now < max(0.075, 1.3 * (now - start)):
                break
        value = metrics(problem, layout) if attempt else original
        pairs = _wire_exchanges(problem, layout, value, 1, wide=True, skip=skip)
        if attempt and not pairs and not skip:
            break
        if deadline - time.perf_counter() < 0.055:
            break
        layout, status = _project_wire(problem, layout, deadline, pairs, wide=True)
        steps.append({"pairs": pairs, "status": status})
        if not pairs or status == "budget_exhausted":
            break
        if status != "accepted":
            skip = pairs
    # Two infeasible slot assignments can terminate early. In that case
    # keep the original topology and use the wider shape band once.
    if (
        len(steps) == 2
        and all(step["pairs"] and step["status"] == "solver_status_2" for step in steps)
        and deadline - time.perf_counter() >= 0.10
    ):
        layout, status = _project_wire(problem, layout, deadline, [], wide=True)
        steps.append({"pairs": [], "status": status})
    log["extended_wire"]["seconds"] = time.perf_counter() - start
    return layout


def refine_wire(problem, layout, deadline, log, *, extend=False):
    """Project exchanges inside the incumbent frame while LP time remains."""
    start = time.perf_counter()
    # Leave 10 ms for ranking before the 55 ms projection gate. Additional
    # projections still check the remaining budget independently.
    if deadline - start < (0.065 if extend else 0.08) or not len(problem.movable):
        return layout
    original = metrics(problem, layout)
    steps = []
    log["wire"] = {"before": original, "steps": steps}
    pairs = _wire_exchanges(problem, layout, original, 3)
    for attempt in range(2):
        if deadline - time.perf_counter() < 0.055:
            break
        layout, status = _project_wire(problem, layout, deadline, pairs)
        steps.append({"pairs": pairs, "status": status})
        if attempt or deadline - time.perf_counter() < 0.08:
            break
        if status == "accepted":
            if deadline - time.perf_counter() < 0.16:
                break
            pairs = _wire_exchanges(problem, layout, metrics(problem, layout), 2)
            if not pairs:
                break
        elif pairs and status != "budget_exhausted":
            # A failed exchange still leaves a feasible topology for a
            # continuous step with the original block order.
            pairs = []
        else:
            break
    log["wire"]["seconds"] = time.perf_counter() - start
    if extend:
        layout = _extend_wire(problem, layout, deadline, log)
    return layout


def improves_compaction(current: dict, other: dict) -> bool:
    """Only a measured improvement can displace the saved feasible layout."""
    return (
        other["bbox_area"] < current["bbox_area"] - 1e-10
        and other["objective"] < current["objective"] - 1e-10
        and other["hpwl"] <= current["hpwl"] * 1.02
        and _preserves_contacts(current, other)
    )


def _slot_permutation(problem: Problem, layout: np.ndarray, log_limit: float, penalty: float):
    """Match flexible blocks to existing rectangles, preserving established contacts."""
    permutation = np.arange(problem.n)
    groups = problem.constraints[:, 3]
    free = ~problem.fixed & (problem.constraints[:, 2] <= 0)
    start = layout[:, :2]
    end = start + layout[:, 2:]
    # A grouped block can only change slots when it has no group edge to lose.
    for group in problem.groups:
        depth = np.minimum(end[group, None], end[group]) - np.maximum(
            start[group, None], start[group]
        )
        contact = (depth >= 0).all(axis=2) & (depth > 0).any(axis=2)
        np.fill_diagonal(contact, False)
        free[group[contact.any(axis=1)]] = False
    ids = np.flatnonzero(free)
    if len(ids) < 2:
        return permutation
    centers = start + layout[:, 2:] / 2
    locations = np.vstack((centers, problem.pins))
    distances = cdist(locations, centers[ids], metric="cityblock")
    weights = np.column_stack((problem.weights[ids], problem.pin_weights[ids]))
    weights[np.arange(len(ids)), ids] = 0
    cost = weights @ distances
    # Two directly connected blocks swapping places do not erase their wire.
    cost += weights[:, ids] * distances[ids]
    cost /= problem.wire_scale
    areas = problem.areas[ids]
    change = np.abs(np.log(areas[:, None] / areas))
    cost += penalty * change**2 / problem.n
    cost[change > log_limit] = np.inf

    lo, hi = bbox(layout)
    sides = np.column_stack((np.abs(start[ids] - lo), np.abs(end[ids] - hi))) < 1e-6
    flags = sides @ np.array([1, 8, 2, 4])
    codes = problem.constraints[ids, 4, None]
    missed = (codes & flags) != codes
    # Keep a satisfied boundary, and reward a move that fixes an unmet one.
    cost[missed & ~np.diag(missed)[:, None]] = np.inf
    cost += (4 / problem.n_soft) * missed
    for row in np.flatnonzero(groups[ids] > 0):
        friends = (groups == groups[ids[row]]) & ~free
        if friends.any():
            depth = np.minimum(end[ids, None], end[friends]) - np.maximum(
                start[ids, None], start[friends]
            )
            contact = (depth >= 0).all(axis=2) & (depth > 0).any(axis=2)
            cost[row] -= (4 / problem.n_soft) * contact.any(axis=1)
    _, columns = linear_sum_assignment(cost)
    permutation[ids] = ids[columns]
    return permutation


# As the box closes, leave less area mismatch for the LP to absorb.
_ASSIGNMENT_STEPS = ((0.45, 4.0), (0.20, 6.0), (0.10, 10.0))


def _refined_step(problem, layout, deadline, step):
    permutation = _slot_permutation(problem, layout, *_ASSIGNMENT_STEPS[step])
    moved = int(np.count_nonzero(permutation != np.arange(problem.n)))
    if moved:
        candidate, status = compact_joint(problem, layout, deadline, permutation=permutation)
        if status == "accepted":
            return candidate, status, moved
    # Never expose the unprojected proposal on failure or timeout.
    candidate, status = compact_joint(problem, layout, deadline)
    return candidate, status, 0


def _choose_preview(problem, seeds, previews, allow_forecast, log):
    """Retain the original winner whenever a forecast changes the decision."""
    if previews[1][1] != "accepted":
        return 0, None
    seed = metrics(problem, seeds[0])
    values = [metrics(problem, entry[0]) for entry in previews]
    if values[1]["objective"] >= seed["objective"]:
        return 0, None
    winner = int(screening_score(problem, values[1]) < screening_score(problem, values[0]))
    if allow_forecast and previews[0][1] == "accepted":
        forecast = {}
        if log is not None:
            log["forecast"] = forecast
        initial = (seed, metrics(problem, seeds[1]))
        if _forecast_switch(problem, initial, values, winner, forecast):
            return 1 - winner, (previews[winner], values[winner], winner)
    return winner, None


def _restore_preview(protected, log, discarded):
    (layout, status, moved), _, winner = protected
    if log is not None:
        log["forecast"].update(decision="rollback", discarded_passes=discarded)
        log.update(alternative_selected=bool(winner), reassigned=[moved])
    return layout, [status]


def compact(
    problem: Problem,
    layout: np.ndarray,
    config: BaselineConfig,
    deadline: float,
    *,
    alternative=None,
    refinement=None,
    adaptive_after=5,
):
    statuses = []
    if not len(problem.movable):
        return layout, statuses
    minimum_time = 0.025
    refine = config.use_refinement(problem.n)
    polish = False
    protected = confirmed = None
    for attempt in range(config.lp_passes):
        start = time.perf_counter()
        if deadline - start < minimum_time:
            break
        step = len(statuses)
        # Spend one of the late passes on a missed anchor of a confirmed
        # forecast switch. Keep the incumbent if the exchange fails.
        if (
            confirmed is not None
            and confirmed[1] == step
            and step == adaptive_after + 4
            and config.refine_wire
            and config.extend_wire
            and config.optimize_contacts
            and deadline - start >= 0.055
        ):
            side = _anchor_side(problem, layout)
            if side is not None:
                before = metrics(problem, layout)
                pairs = _wire_exchanges(problem, layout, before, 1, wide=True, side=side)
                candidate, status = _project_wire(
                    problem, layout, deadline, pairs, wide=True, side=side
                )
                statuses.append(status)
                if refinement is not None:
                    refinement["frame"] = dict(
                        before=before,
                        side=side,
                        pairs=pairs,
                        status=status,
                        seconds=time.perf_counter() - start,
                    )
                if status == "accepted":
                    confirmed = (candidate, len(statuses))
                    break
                continue
        polishing = (
            refine
            and step >= len(_ASSIGNMENT_STEPS)
            and (polish or attempt == config.lp_passes - 1)
        )
        if polishing:
            layout, status = compact_joint(
                problem, layout, deadline, polish=True, adaptive=config.optimize_contacts
            )
            if refinement is not None:
                refinement["polish"] = status
        elif refine and step < len(_ASSIGNMENT_STEPS):
            primary = layout
            layout, status, moved = _refined_step(problem, primary, deadline, step)
            if step == 0 and alternative is not None and deadline - time.perf_counter() >= 0.10:
                other = _refined_step(problem, alternative, deadline, 0)
                previews = ((layout, status, moved), other)
                allow_forecast = (
                    config.guard_compaction
                    and config.lp_passes >= 5
                    and deadline - time.perf_counter() >= 0.20
                )
                winner, protected = _choose_preview(
                    problem, (primary, alternative), previews, allow_forecast, refinement
                )
                layout, status, moved = previews[winner]
                if refinement is not None:
                    refinement.update(compared=True, alternative_selected=bool(winner))
            if refinement is not None:
                refinement.setdefault("reassigned", []).append(moved)
        elif config.optimize_contacts and step >= adaptive_after:
            layout, status = compact_joint(problem, layout, deadline, adaptive=True)
        else:
            layout, status = compact_joint(problem, layout, deadline)
        statuses.append(status)
        if protected is not None:
            if improves_compaction(protected[1], metrics(problem, layout)):
                confirmed = (layout, len(statuses))
            elif confirmed is None and (step >= 2 or status != "accepted"):
                # Allow at most two follow-up passes to prove the switch.
                # Resume from the original preview within the same pass cap.
                layout, statuses = _restore_preview(protected, refinement, len(statuses))
                protected = None
                continue
        if polishing:
            break
        # Use one remaining pass for local wire refinement only if the main
        # search made progress and there is time left within the same budget.
        if (
            refine
            and step >= 2
            and status == "no_improvement"
            and deadline - time.perf_counter() >= 0.15
        ):
            polish = True
            continue
        if status != "accepted":
            break
        # A small design often needs only 10 ms per pass. Allow one more if
        # the previous pass fits with a 20% margin. HiGHS also gets the deadline.
        elapsed = time.perf_counter() - start
        minimum_time = min(0.025, max(0.010, 1.2 * elapsed))
        if confirmed is not None:
            # A verified replacement is already available. On large designs
            # HiGHS and the exact checks can take longer than the 25 ms cap.
            minimum_time = min(0.080, max(0.050, 1.25 * elapsed))
    if protected is not None:
        # A deadline can interrupt the trial before confirmation. Subsequent
        # wire polishing may also undo an earlier verified area improvement.
        if confirmed is None:
            return _restore_preview(protected, refinement, len(statuses))
        layout, passes = confirmed
        if passes < len(statuses):
            if refinement is not None:
                refinement["forecast"]["discarded_passes"] = len(statuses) - passes
                refinement["reassigned"] = refinement["reassigned"][:passes]
                refinement["polish"] = None
            statuses = statuses[:passes]
    # A fixed-size axis pass is useful if the first local model fails, e.g. for
    # tight anchors whose coordinates cannot be represented on the binary grid.
    if len(statuses) == 1 and statuses[0] not in ("accepted", "budget_exhausted"):
        for axis in (0, 1):
            remaining = deadline - time.perf_counter()
            if remaining < 0.025:
                break
            layout, status = compact_axis(
                problem, layout, axis, min(0.2, remaining * 0.5), deadline
            )
            statuses.append(status)
    return layout, statuses


def relocate(
    problem: Problem,
    layout: np.ndarray,
    blocks: np.ndarray,
    ideals: np.ndarray,
    new_dims: np.ndarray | None = None,
    deadline: float = math.inf,
) -> np.ndarray | None:
    candidate = layout.copy()
    if new_dims is not None:
        candidate[blocks, 2:] = new_dims
    removed = set(int(i) for i in blocks)
    placed = [i for i in range(problem.n) if i not in removed]
    for block, ideal in zip(blocks, ideals):
        if time.perf_counter() >= deadline:
            return None
        i = int(block)
        if problem.preplaced[i]:
            raise ValueError("SA cannot relocate a preplaced block")
        candidate[i] = place_block(
            problem, candidate, i, np.asarray(placed, int), ideal, grid_size=10
        )
        placed.append(i)
    return candidate


def empty_sa_stats(reason):
    return {
        "proposals": 0,
        "accepted": 0,
        "uphill_proposals": 0,
        "uphill_accepted": 0,
        "improvements": 0,
        "invalid_rejected": 0,
        "move_counts": {},
        "stop_reason": reason,
    }


def anneal(
    problem: Problem,
    layout: np.ndarray,
    shape_units: list[np.ndarray],
    config: BaselineConfig,
    deadline: float,
):
    if not len(problem.movable) or config.sa_steps <= 0:
        return layout, empty_sa_stats("disabled" if config.sa_steps <= 0 else "no_movable_blocks")
    rng = np.random.default_rng(config.seed)
    current, best = layout.copy(), layout.copy()
    current_score = best_score = metrics(problem, layout)["objective"]
    stats = empty_sa_stats("step_limit")
    started = time.perf_counter()
    budget = max(deadline - started, 1e-9)
    initial_temperature = max(current_score * 0.06, 0.01)
    temperature_scale = -math.log(config.sa_initial_uphill_probability)
    deltas = []
    stale = 0
    for step in range(config.sa_steps):
        now = time.perf_counter()
        if now >= deadline:
            stats["stop_reason"] = "time_budget"
            break
        if stale >= config.stagnation_steps:
            stats["stop_reason"] = "stagnation"
            break
        centers = current[:, :2] + current[:, 2:] / 2
        move = float(rng.random())
        try:
            if move < 0.2 and len(shape_units):
                name = "reshape"
                blocks = shape_units[int(rng.integers(len(shape_units)))]
                area = float(np.prod(current[blocks[0], 2:]))
                log_ratio = float(
                    np.log(current[blocks[0], 2] / current[blocks[0], 3])
                ) + rng.normal(0, 0.35)
                ratio = float(np.exp(np.clip(log_ratio, math.log(0.05), math.log(20))))
                dims = np.tile([math.sqrt(area * ratio), math.sqrt(area / ratio)], (len(blocks), 1))
                candidate = relocate(problem, current, blocks, centers[blocks], dims, deadline)
            elif move < 0.35 and len(problem.movable) > 1:
                name = "swap"
                blocks = rng.choice(problem.movable, 2, replace=False)
                candidate = relocate(
                    problem, current, blocks, centers[blocks[::-1]], deadline=deadline
                )
            elif move < 0.5 and len(problem.groups):
                name = "group_repair"
                group = problem.groups[int(rng.integers(len(problem.groups)))]
                blocks = group[~problem.preplaced[group]]
                if not len(blocks):
                    continue
                anchor = centers[group].mean(axis=0)
                ideals = np.tile(anchor, (len(blocks), 1))
                candidate = relocate(problem, current, blocks, ideals, deadline=deadline)
            else:
                name = "relocate"
                probabilities = (
                    1.0
                    + (problem.constraints[problem.movable, 4] != 0) * 0.5
                    + (problem.constraints[problem.movable, 3] > 0) * 0.5
                )
                i = int(rng.choice(problem.movable, p=probabilities / probabilities.sum()))
                fraction = min(1.0, (now - started) / budget)
                noise = rng.normal(0, problem.length_scale * (0.08 * (1 - fraction) + 0.01), size=2)
                ideal = centers[i] + noise
                if problem.constraints[i, 4] and rng.random() < 0.5:
                    lo, hi = bbox(current)
                    code = problem.constraints[i, 4]
                    if code & 1:
                        ideal[0] = lo[0] + current[i, 2] / 2
                    if code & 2:
                        ideal[0] = hi[0] - current[i, 2] / 2
                    if code & 4:
                        ideal[1] = hi[1] - current[i, 3] / 2
                    if code & 8:
                        ideal[1] = lo[1] + current[i, 3] / 2
                candidate = relocate(
                    problem, current, np.array([i]), np.array([ideal]), deadline=deadline
                )
        except (ValueError, RuntimeError):
            stats["invalid_rejected"] += 1
            continue
        if candidate is None:
            stats["stop_reason"] = "time_budget"
            break
        stats["proposals"] += 1
        stats["move_counts"][name] = stats["move_counts"].get(name, 0) + 1
        if not feasible(problem, candidate):
            stats["invalid_rejected"] += 1
            continue
        score = metrics(problem, candidate)["objective"]
        delta = score - current_score
        stats["uphill_proposals"] += int(delta > 1e-12)
        if step < 20 and abs(delta) > 1e-9:
            deltas.append(abs(delta))
            initial_temperature = max(
                float(np.median(deltas)) / temperature_scale, best_score * 0.01
            )
        fraction = max(step / max(config.sa_steps, 1), min(1.0, (now - started) / budget))
        temperature = initial_temperature * (0.01**fraction)
        if delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
            current, current_score = candidate, score
            stats["accepted"] += 1
            stats["uphill_accepted"] += int(delta > 1e-12)
        stale += 1
        if score < best_score - 1e-10:
            best, best_score = candidate.copy(), score
            stats["improvements"] += 1
            stale = 0
    else:
        stats["stop_reason"] = "step_limit"
    return best, stats
