from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np


def array(value, dtype=float) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype).copy()


@dataclass
class Problem:
    n: int
    areas: np.ndarray
    constraints: np.ndarray
    targets: np.ndarray
    b2b: np.ndarray
    p2b: np.ndarray
    pins: np.ndarray

    @classmethod
    def from_inputs(
        cls,
        block_count,
        area_targets,
        b2b_connectivity,
        p2b_connectivity,
        pins_pos,
        constraints,
        target_positions=None,
    ):
        n = int(block_count)
        if n <= 0:
            raise ValueError("block_count must be positive")
        areas = array(area_targets)[:n]
        con = array(constraints, int)[:n]
        target = np.full((n, 4), -1.0) if target_positions is None else array(target_positions)[:n]
        pins = array(pins_pos).reshape(-1, 2)
        pins = pins[pins[:, 0] != -1]
        edges = []
        for raw in (b2b_connectivity, p2b_connectivity):
            edge = array(raw).reshape(-1, 3)
            edge = edge[edge[:, 0] >= 0]
            if not np.isfinite(edge).all() or (edge[:, 2] < 0).any():
                raise ValueError("Invalid connectivity")
            if not np.equal(edge[:, :2], np.round(edge[:, :2])).all():
                raise ValueError("Connectivity indices must be integers")
            edges.append(edge)
        if areas.shape != (n,) or con.shape != (n, 5) or target.shape != (n, 4):
            raise ValueError("Invalid block input shape")
        if not np.isfinite(areas).all() or (areas <= 0).any() or not np.isfinite(pins).all():
            raise ValueError("Areas and coordinates must be finite; areas must be positive")
        if len(edges[0]) and ((edges[0][:, :2] < 0).any() or (edges[0][:, :2] >= n).any()):
            raise ValueError("Block edge index out of range")
        if len(edges[1]) and (
            (edges[1][:, :2] < 0).any()
            or (edges[1][:, 0] >= len(pins)).any()
            or (edges[1][:, 1] >= n).any()
        ):
            raise ValueError("Terminal edge index out of range")
        obj = cls(n, areas, con, target, *edges, pins)
        obj.preplaced = con[:, 1] != 0
        obj.fixed = (con[:, 0] != 0) | obj.preplaced
        obj.movable = np.flatnonzero(~obj.preplaced)
        if not np.isfinite(target[obj.fixed, 2:]).all() or (target[obj.fixed, 2:] <= 0).any():
            raise ValueError("Fixed/preplaced dimensions must be supplied")
        if not np.isfinite(target[obj.preplaced, :2]).all():
            raise ValueError("Preplaced coordinates must be supplied")
        obj.effective_areas = areas.copy()
        obj.effective_areas[obj.fixed] = np.prod(target[obj.fixed, 2:], axis=1)
        obj.area_scale = float(obj.effective_areas.sum())
        obj.length_scale = math.sqrt(obj.area_scale)
        obj.wire_scale = max(
            float(sum(edge[:, 2].sum() for edge in edges)) * obj.length_scale * 0.25, 1e-12
        )
        obj.groups = [np.flatnonzero(con[:, 3] == g) for g in sorted(set(con[:, 3]) - {0, -1})]
        obj.group_pairs = (
            np.array(
                [
                    (i, j)
                    for group in obj.groups
                    for k, i in enumerate(group)
                    for j in group[k + 1 :]
                ],
                dtype=int,
            )
            .reshape(-1, 2)
            .T
        )
        obj.mib = [np.flatnonzero(con[:, 2] == g) for g in sorted(set(con[:, 2]) - {0, -1})]
        obj.n_soft = max(
            1,
            int((con[:, 4] != 0).sum())
            + sum(len(g) - 1 for g in obj.groups)
            + sum(len(g) - 1 for g in obj.mib),
        )
        obj.weights = np.zeros((n, n))
        i, j = obj.b2b[:, :2].astype(int).T
        np.add.at(obj.weights, (i, j), obj.b2b[:, 2])
        obj.weights += obj.weights.T.copy()
        obj.pin_weights = np.zeros((n, len(pins)))
        pin, block = obj.p2b[:, :2].astype(int).T
        np.add.at(obj.pin_weights, (block, pin), obj.p2b[:, 2])
        return obj


def bbox(layout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return layout[:, :2].min(axis=0), (layout[:, :2] + layout[:, 2:]).max(axis=0)


def incident_wire(centers: np.ndarray, neighbors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    connected = weights != 0
    if not connected.any():
        return np.zeros(len(centers))
    nx, ny = neighbors[connected].T
    distance = np.abs(centers[:, 0, None] - nx) + np.abs(centers[:, 1, None] - ny)
    return (distance * weights[connected]).sum(axis=1)


def overlap_pairs(layout: np.ndarray) -> np.ndarray:
    x, y, w, h = layout.T
    right, top = x + w, y + h
    x_overlap = np.minimum(right[:, None], right) > np.maximum(x[:, None], x)
    y_overlap = np.minimum(top[:, None], top) > np.maximum(y[:, None], y)
    return np.argwhere(np.triu(x_overlap & y_overlap, 1))


def feasible(problem: Problem, layout: np.ndarray) -> bool:
    if (
        layout.shape != (problem.n, 4)
        or not np.isfinite(layout).all()
        or (layout[:, 2:] <= 0).any()
    ):
        return False
    if not np.array_equal(layout[problem.fixed, 2:], problem.targets[problem.fixed, 2:]):
        return False
    if not np.array_equal(layout[problem.preplaced], problem.targets[problem.preplaced]):
        return False
    free = ~problem.fixed
    if (
        np.abs(np.prod(layout[free, 2:], axis=1) - problem.areas[free]) / problem.areas[free] > 0.01
    ).any():
        return False
    return not len(overlap_pairs(layout))


def _missing_sides(rectangles, codes, lo, hi):
    start = rectangles[:, :2]
    end = start + rectangles[:, 2:]
    gaps = np.column_stack((start - lo, end - hi))
    return ((codes[:, None] & [1, 8, 2, 4]) != 0) & (np.abs(gaps) >= 1e-6)


def soft_counts(problem: Problem, layout: np.ndarray) -> dict:
    missing = _missing_sides(layout, problem.constraints[:, 4], *bbox(layout))
    boundary = int(np.count_nonzero(missing.any(axis=1)))
    start, end = layout[:, :2], layout[:, :2] + layout[:, 2:]
    grouping = 0
    for group in problem.groups:
        st, en = start[group], end[group]
        depth = np.minimum(en[:, None], en[None]) - np.maximum(st[:, None], st[None])
        # Exact shared edges match Shapely union semantics; corners do not connect.
        adj = ((depth[:, :, 0] >= 0) & (depth[:, :, 1] > 0)) | (
            (depth[:, :, 1] >= 0) & (depth[:, :, 0] > 0)
        )
        remaining = set(range(len(group)))
        components = 0
        while remaining:
            components += 1
            stack = [remaining.pop()]
            while stack:
                neighbors = set(np.flatnonzero(adj[stack.pop()])) & remaining
                remaining -= neighbors
                stack.extend(neighbors)
        grouping += max(0, components - 1)
    mib = sum(
        len({(round(float(layout[i, 2]), 4), round(float(layout[i, 3]), 4)) for i in g}) - 1
        for g in problem.mib
    )
    return {"boundary": boundary, "grouping": grouping, "mib": mib}


def metrics(problem: Problem, layout: np.ndarray) -> dict:
    # Index one coordinate at a time. This avoids building and reducing a
    # two-column array per net on every exact post-LP check.
    x, y = (layout[:, :2] + layout[:, 2:] / 2).T
    wire = 0.0
    if len(problem.b2b):
        i, j = problem.b2b[:, 0].astype(int), problem.b2b[:, 1].astype(int)
        wire += float(((np.abs(x[i] - x[j]) + np.abs(y[i] - y[j])) * problem.b2b[:, 2]).sum())
    if len(problem.p2b):
        pin, block = problem.p2b[:, 0].astype(int), problem.p2b[:, 1].astype(int)
        px, py = problem.pins.T
        lengths = np.abs(px[pin] - x[block]) + np.abs(py[pin] - y[block])
        wire += float((lengths * problem.p2b[:, 2]).sum())
    lo, hi = bbox(layout)
    area = float(np.prod(hi - lo))
    violations = soft_counts(problem, layout)
    relative = sum(violations.values()) / problem.n_soft
    # Input-only search objective. Ground-truth baselines are deliberately unavailable.
    objective = (
        0.5 * (wire / problem.wire_scale + area / problem.area_scale) * math.exp(2 * relative)
    )
    return {
        "objective": objective,
        "hpwl": wire,
        "bbox_area": area,
        "soft_counts": violations,
        "violations_relative": relative,
    }


def initial_geometry(
    problem: Problem, initial_guess=None
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    n = problem.n
    if len(problem.pins):
        span = np.ptp(problem.pins, axis=0)
        aspect = float(np.clip((span[0] + 1e-6) / (span[1] + 1e-6), 0.25, 4))
    else:
        aspect = 1.0
    outline = np.sqrt(problem.area_scale * np.array([aspect, 1 / aspect]))
    ratios = np.full(n, aspect**0.35)
    # Allocate perimeter lengths before packing, instead of placing square edge
    # blocks in arbitrarily long strips. This is a heuristic, not a fixed outline.
    for bit, axis in ((1, 1), (2, 1), (4, 0), (8, 0)):
        side = (problem.constraints[:, 4] & bit) != 0
        single = (problem.constraints[:, 4] == bit) & ~problem.fixed
        if single.any():
            fixed_length = problem.targets[side & problem.fixed, axis + 2].sum()
            available = max(outline[axis] - fixed_length, outline[axis] * 0.3)
            length_sum = np.sqrt(problem.areas[side & ~problem.fixed]).sum()
            side_ratio = (available / max(length_sum, 1e-12)) ** 2
            ratios[single] = np.clip(side_ratio if axis == 0 else 1 / side_ratio, 0.1, 10)
    guess = None
    if initial_guess is not None:
        guess = array(initial_guess)
        if guess.shape != (n, 4) or not np.isfinite(guess).all() or (guess[:, 2:] <= 0).any():
            raise ValueError("initial_guess must contain finite positive (x,y,w,h) rectangles")
        ratios = np.clip(guess[:, 2] / guess[:, 3], 0.05, 20)
    dims = np.column_stack((np.sqrt(problem.areas * ratios), np.sqrt(problem.areas / ratios)))
    dims[problem.fixed] = problem.targets[problem.fixed, 2:]
    units = []
    covered = set()
    for group in problem.mib:
        fixed = group[problem.fixed[group]]
        free = group[~problem.fixed[group]]
        if not len(free):
            continue
        if len(fixed):
            shape = dims[fixed[0]].copy()
            compatible = (
                np.array_equal(dims[fixed], np.tile(shape, (len(fixed), 1)))
                and (
                    np.abs(np.prod(shape) - problem.areas[free]) / problem.areas[free] <= 0.01
                ).all()
            )
            if compatible:
                dims[free] = shape
                covered.update(free.tolist())  # A shared fixed master has immutable shape.
        else:
            low, high = max(problem.areas[group] * 0.99), min(problem.areas[group] * 1.01)
            if low <= high:
                common_area = float(np.clip(np.median(problem.areas[group]), low, high))
                ratio = float(np.exp(np.log(ratios[group]).mean()))
                dims[group] = [math.sqrt(common_area * ratio), math.sqrt(common_area / ratio)]
                units.append(group)
                covered.update(group.tolist())
    units.extend(np.array([i]) for i in range(n) if not problem.fixed[i] and i not in covered)
    if guess is not None:
        centers = guess[:, :2] + guess[:, 2:] / 2
    else:
        weights = problem.weights.copy()
        nonzero = weights[weights > 0]
        typical = float(np.mean(nonzero)) if len(nonzero) else 1.0
        for group in problem.groups:
            if len(group) > 1:
                for i, j in zip(group[:-1], group[1:]):
                    weights[i, j] += typical
                    weights[j, i] += typical
        degree = weights.sum(axis=1)
        pin_degree = problem.pin_weights.sum(axis=1)
        ridge = max(typical * 0.1, float(np.mean(degree + pin_degree)) * 0.03)
        matrix = np.diag(degree + pin_degree + ridge) - weights
        index = np.arange(n)
        prior = (
            outline / 2
            + np.column_stack((np.sin(index * 2.39996), np.cos(index * 2.39996))) * outline * 0.12
        )
        rhs = problem.pin_weights @ problem.pins + ridge * prior
        boundary_weight = np.maximum(degree + pin_degree, typical) * 0.2
        for i, code in enumerate(problem.constraints[:, 4]):
            for axis, low_bit, high_bit in ((0, 1, 2), (1, 8, 4)):
                if code & (low_bit | high_bit):
                    target = (
                        dims[i, axis] / 2 if code & low_bit else outline[axis] - dims[i, axis] / 2
                    )
                    # Axis-specific anchors are solved in separate systems below.
                    rhs[i, axis] += boundary_weight[i] * target
        centers = np.empty((n, 2))
        for axis, bits in ((0, 3), (1, 12)):
            axis_matrix = matrix.copy()
            active = (problem.constraints[:, 4] & bits) != 0
            axis_matrix[np.arange(n), np.arange(n)] += boundary_weight * active
            for i in np.flatnonzero(problem.preplaced):
                axis_matrix[i] = 0
                axis_matrix[i, i] = 1
                rhs[i, axis] = problem.targets[i, axis] + dims[i, axis] / 2
            centers[:, axis] = np.linalg.solve(axis_matrix, rhs[:, axis])
    centers[problem.preplaced] = (
        problem.targets[problem.preplaced, :2] + dims[problem.preplaced] / 2
    )
    return dims, centers, units


def placement_order(problem: Problem, dims: np.ndarray, variant=0) -> list[int]:
    degree = problem.weights.sum(axis=1) + problem.pin_weights.sum(axis=1)
    codes = problem.constraints[:, 4]
    score = np.log1p(np.prod(dims, axis=1)) + degree / max(degree.max(initial=1), 1e-12)
    if variant == 0:
        score += np.array([int(code).bit_count() * 4 for code in codes])
    else:
        score += (codes != 0) * 1.5
    score[problem.preplaced] = -np.inf
    groups = problem.constraints[:, 3]
    placed_friends = {}
    for g in np.unique(groups[groups > 0]):
        members = groups == g
        placed_friends[g] = np.count_nonzero(problem.preplaced[members])
        score[members] += 3 * min(2, placed_friends[g])
    order = []
    for _ in problem.movable:
        i = int(np.argmax(score))
        score[i] = -np.inf
        order.append(i)
        g = groups[i]
        if g > 0 and placed_friends[g] < 2:
            score[groups == g] += 3
            placed_friends[g] += 1
    return order


def place_block(
    problem: Problem,
    layout: np.ndarray,
    i: int,
    placed: np.ndarray,
    ideal: np.ndarray,
    grid_size=18,
    dims=None,
    *,
    scan_all_frontiers=False,
) -> np.ndarray:
    wh = layout[i, 2:] if dims is None else dims
    desired = np.maximum(ideal - wh / 2, 0)
    if not len(placed):
        return np.r_[desired, wh]
    others = layout[placed]
    lo, hi = bbox(others)
    xs = np.r_[
        desired[0],
        lo[0],
        hi[0] - wh[0],
        hi[0],
        others[:, 0],
        others[:, 0] + others[:, 2],
        others[:, 0] - wh[0],
        others[:, 0] + others[:, 2] - wh[0],
        0,
    ]
    ys = np.r_[
        desired[1],
        lo[1],
        hi[1] - wh[1],
        hi[1],
        others[:, 1],
        others[:, 1] + others[:, 3],
        others[:, 1] - wh[1],
        others[:, 1] + others[:, 3] - wh[1],
        0,
    ]
    xs, ys = np.unique(xs[xs >= 0]), np.unique(ys[ys >= 0])
    all_xs = xs.copy()
    if not scan_all_frontiers and grid_size <= 12 and len(all_xs) > 48:
        nearby = np.argsort(np.abs(all_xs - desired[0]), kind="stable")[:32]
        spread = np.linspace(0, len(all_xs) - 1, 16, dtype=int)
        all_xs = all_xs[np.unique(np.r_[nearby, spread])]
    xs = xs[np.argsort(np.abs(xs - desired[0]), kind="stable")[:grid_size]]
    ys = ys[np.argsort(np.abs(ys - desired[1]), kind="stable")[:grid_size]]
    xg, yg = np.meshgrid(xs, ys)
    candidates = np.column_stack((xg.ravel(), yg.ravel()))
    # Scan every x frontier for its lowest legal y. A nearest-coordinate grid
    # alone can miss interior vacancies and repeatedly append exterior shelves.
    x_overlap = (all_xs[:, None] < others[None, :, 0] + others[None, :, 2]) & (
        all_xs[:, None] + wh[0] > others[None, :, 0]
    )
    pushed_y = np.zeros(len(all_xs))
    for _ in range(len(others) + 1):
        clashes = (
            x_overlap
            & (pushed_y[:, None] < others[None, :, 1] + others[None, :, 3])
            & (pushed_y[:, None] + wh[1] > others[None, :, 1])
        )
        affected = clashes.any(axis=1)
        if not affected.any():
            break
        tops = np.max(np.where(clashes, others[None, :, 1] + others[None, :, 3], 0.0), axis=1)
        pushed_y[affected] = tops[affected]
    candidates = np.vstack((candidates, np.column_stack((all_xs, pushed_y))))
    extra = [
        [hi[0], max(0.0, lo[1])],
        [max(0.0, lo[0]), hi[1]],
        [lo[0] - wh[0], desired[1]],
        [desired[0], lo[1] - wh[1]],
        [lo[0], lo[1]],
        [hi[0] - wh[0], lo[1]],
        [lo[0], hi[1] - wh[1]],
        [hi[0] - wh[0], hi[1] - wh[1]],
    ]
    group = problem.constraints[i, 3]
    friends = placed[problem.constraints[placed, 3] == group] if group > 0 else np.array([], int)
    for j in friends:
        x, y, w, h = layout[j]
        extra.extend([[x + w, y], [x - wh[0], y], [x, y + h], [x, y - wh[1]]])
    candidates = np.vstack((candidates, np.asarray(extra)))
    candidates = candidates[(candidates >= 0).all(axis=1)]
    x, y = candidates.T
    ox, oy, ow, oh = others.T
    overlaps = (
        (x[:, None] < ox + ow)
        & ((x + wh[0])[:, None] > ox)
        & (y[:, None] < oy + oh)
        & ((y + wh[1])[:, None] > oy)
    )
    candidates = candidates[~overlaps.any(axis=1)]
    if not len(candidates):
        # There is no fixed outline. An exterior shelf is always available.
        return np.r_[np.nextafter(max(0.0, hi[0]), np.inf), max(0.0, lo[1]), wh]
    centers = candidates + wh / 2
    other_centers = others[:, :2] + others[:, 2:] / 2
    wire = incident_wire(centers, other_centers, problem.weights[i, placed])
    wire += incident_wire(centers, problem.pins, problem.pin_weights[i])
    new_lo, new_hi = np.minimum(candidates, lo), np.maximum(candidates + wh, hi)
    area = np.prod(new_hi - new_lo, axis=1)
    rank = 0.5 * (wire / problem.wire_scale + area / problem.area_scale)
    rank += 0.04 * np.abs(centers - ideal).sum(axis=1) / problem.length_scale
    code = problem.constraints[i, 4]
    touches = np.column_stack(
        (
            np.abs(candidates[:, 0] - new_lo[:, 0]) < 1e-6,
            np.abs(candidates[:, 0] + wh[0] - new_hi[:, 0]) < 1e-6,
            np.abs(candidates[:, 1] + wh[1] - new_hi[:, 1]) < 1e-6,
            np.abs(candidates[:, 1] - new_lo[:, 1]) < 1e-6,
        )
    )
    if code:
        required = [k for k, bit in enumerate((1, 2, 4, 8)) if code & bit]
        rank += 2 / problem.n_soft * (~touches[:, required].all(axis=1))
    if len(friends):
        fr = layout[friends]
        depth = np.minimum(
            candidates[:, None] + wh, fr[None, :, :2] + fr[None, :, 2:]
        ) - np.maximum(candidates[:, None], fr[None, :, :2])
        connected = ((depth[:, :, 0] >= 0) & (depth[:, :, 1] > 0)) | (
            (depth[:, :, 1] >= 0) & (depth[:, :, 0] > 0)
        )
        rank += 2 / problem.n_soft * (~connected.any(axis=1))
    best = int(np.argmin(rank))
    return np.r_[candidates[best], wh]


def legalize(
    problem: Problem,
    dims: np.ndarray,
    centers: np.ndarray,
    variant=0,
    *,
    grid_size=18,
    deadline=math.inf,
) -> np.ndarray:
    layout = np.column_stack((centers - dims / 2, dims))
    layout[problem.preplaced] = problem.targets[problem.preplaced]
    placed = list(np.flatnonzero(problem.preplaced))
    if len(placed) and len(overlap_pairs(layout[placed])):
        raise ValueError("Preplaced blocks overlap; immutable inputs cannot be legalized")
    order = placement_order(problem, dims, variant)
    for step, i in enumerate(order):
        if time.perf_counter() >= deadline:
            # There is no fixed outline. Finish on an exterior shelf when the
            # fallback has no time left for a full scan of the free positions.
            right = max(0.0, float(bbox(layout[placed])[1][0])) if placed else 0.0
            for j in order[step:]:
                layout[j, :2] = (right, 0.0)
                right += layout[j, 2]
            break
        layout[i] = place_block(
            problem,
            layout,
            i,
            np.asarray(placed, int),
            centers[i],
            grid_size=grid_size,
            scan_all_frontiers=True,
        )
        placed.append(i)
    if not feasible(problem, layout):
        raise RuntimeError("Legalization failed a hard constraint")
    return layout


def cut_free_rectangles(spaces: np.ndarray, block: np.ndarray, *, ordered=True) -> np.ndarray:
    """Keep maximal empty rectangles (left, bottom, right, top) after placing a block."""
    x, y, w, h = block
    left, bottom, right, top = spaces.T
    hit = (left < x + w) & (bottom < y + h) & (right > x) & (top > y)
    if not hit.any():
        return spaces
    unchanged = spaces[~hit]
    occupied = spaces[hit]
    left, bottom, right, top = occupied.T
    side, parent = np.nonzero((left < x, bottom < y, right > x + w, top > y + h))
    if not len(parent):
        return unchanged
    # Each fragment retains three edges of a maximal parent. Equal fragments
    # from the same cut would imply nested parents. Different cuts lie on
    # different sides and span the block on the perpendicular axis.
    new = occupied[parent]
    new[np.arange(len(parent)), side ^ 2] = np.array([x, y, x + w, y + h])[side]
    # A fragment is contained in its parent, so it cannot contain any of the
    # other maximal rectangles. Only the new rows need containment tests.
    left, bottom, right, top = np.concatenate((new, unchanged)).T
    x0, y0, x1, y1 = new.T
    contained = (
        (x0[:, None] >= left)
        & (y0[:, None] >= bottom)
        & (x1[:, None] <= right)
        & (y1[:, None] <= top)
    )
    np.fill_diagonal(contained, False)
    maximal = np.concatenate((new[~contained.any(axis=1)], unchanged))
    return maximal[np.lexsort(maximal.T[::-1])] if ordered else maximal


def _outline_bounds(
    problem: Problem, dims: np.ndarray, centers: np.ndarray, area_factor: float, anchor_axis=None
):
    codes = problem.constraints[:, 4]
    predicted_lo = (centers - dims / 2).min(axis=0)
    span = (centers + dims / 2).max(axis=0) - predicted_lo
    lo = np.maximum(predicted_lo, 0)
    if len(problem.pins) > 1:
        pin_span = np.ptp(problem.pins, axis=0)
        if (pin_span > 0).all():
            span = pin_span
            lo = np.maximum(problem.pins.min(axis=0), 0)
    aspect = np.clip(span[0] / span[1], 0.25, 4.0)
    size = np.sqrt(area_factor * problem.area_scale * np.array([aspect, 1 / aspect]))
    size = np.maximum(size, dims.max(axis=0))
    for bit, axis in ((1, 1), (2, 1), (4, 0), (8, 0)):
        size[axis] = max(size[axis], dims[(codes & bit) != 0, axis].sum())
    anchors = problem.targets[problem.preplaced]
    if len(anchors):
        anchor_lo, anchor_hi = bbox(anchors)
        lo = np.minimum(lo, anchor_lo)
        if anchor_axis is not None:
            # Keep all anchors inside, including any lying beyond a requested
            # side. Rebalance the other span to retain the requested area.
            span = anchor_hi[anchor_axis] - lo[anchor_axis]
            if span > 0:
                size[anchor_axis] = span
                size[1 - anchor_axis] = area_factor * problem.area_scale / span
        return lo, np.maximum(lo + size, anchor_hi)
    return lo, lo + size


def anchor_trial(problem, dims, centers, layout, selected):
    """Propose one packing retry using only anchor locations and current unmet sides."""
    anchored = problem.preplaced
    if not anchored.any():
        return None
    codes = problem.constraints[:, 4]
    lo, hi = bbox(layout)
    missing = _missing_sides(layout, codes, lo, hi)
    flexible = ~problem.fixed & (problem.constraints[:, 2] <= 0)
    groups = problem.constraints[:, 3]

    # A flexible edge block can span the gap to an interior member of its
    # group. Overlap a quarter of the anchor's projection to allow contact
    # along the perpendicular edge, even when other blocks fill the strip.
    bridges = []
    for i in np.flatnonzero(flexible & (groups > 0) & missing.any(axis=1)):
        if int(codes[i]).bit_count() != 1:
            continue
        side = int(np.argmax(missing[i]))
        axis = side % 2
        # Leave an unobstructed gap to the LP. Repacking can look better
        # before compaction even when the original order reaches the edge.
        other = 1 - axis
        crosses = (layout[:, other] < layout[i, other] + layout[i, other + 2]) & (
            layout[:, other] + layout[:, other + 2] > layout[i, other]
        )
        if side < 2:
            ahead = layout[:, axis] + layout[:, axis + 2] <= layout[i, axis]
        else:
            ahead = layout[:, axis] >= layout[i, axis] + layout[i, axis + 2]
        if not (ahead & crosses).any():
            continue
        for j in np.flatnonzero(anchored & (groups == groups[i])):
            size = layout[j, axis + 2]
            gap = layout[j, axis] - lo[axis] if side < 2 else hi[axis] - layout[j, axis] - size
            length = gap + 0.25 * size
            if gap > 0 and 0.05 <= length**2 / problem.areas[i] <= 20:
                bridges.append((length / dims[i, axis], int(i), int(j), axis, length))
    if bridges:
        _, i, j, axis, length = min(bridges)
        sizes = dims.copy()
        sizes[i, axis] = length
        sizes[i, 1 - axis] = problem.areas[i] / length
        return sizes, centers, selected.copy(), {"bridge": [i, j]}

    # A corner counts once. Compare complete boundary requests instead of
    # adding votes independently for a top edge and a right edge.
    missed = int(missing[anchored].any(axis=1).sum())
    if not missed or len(problem.pins) < 2:
        return None
    pin_span = np.ptp(problem.pins, axis=0)
    if (pin_span <= 0).any():
        return None
    # Reuse the tight packing area. Both anchor axes must compete with
    # the same amount of whitespace.
    factor = 1.12
    choice = None
    for axis in (0, 1):
        lower, upper = _outline_bounds(problem, dims, centers, factor, axis)
        failures = _missing_sides(layout[anchored], codes[anchored], lower, upper)
        count = int(failures.any(axis=1).sum())
        if count < missed:
            missed = count
            choice = axis, lower, upper
    if choice is None:
        return None
    axis, lower, upper = choice
    # Move halfway towards the positions rescaled into the new frame.
    # The pins remain in the original coordinates, as do all the anchors.
    scale = (upper - lower) / pin_span
    projected = centers.copy()
    projected[~anchored] = lower + (centers[~anchored] - lower) * ((1 + scale) / 2)
    info = dict(area_factor=factor, group_priority=True, anchor_axis=axis, follow_groups=False)
    return dims, projected, info, {"projected_axis": axis}


def _cavity_candidates(spaces, shape, ideal, reshapable_area):
    lower = spaces[:, :2]
    if reshapable_area is None:
        shapes = np.empty_like(lower)
        shapes[:] = shape
    else:
        # Retain area when a soft block needs a different aspect ratio to fit.
        room = spaces[:, 2:] - lower
        min_w = np.maximum(reshapable_area / room[:, 1], math.sqrt(reshapable_area * 0.05))
        max_w = np.minimum(room[:, 0], math.sqrt(reshapable_area * 20))
        keep = min_w <= max_w
        spaces = spaces[keep]
        lower = spaces[:, :2]
        shapes = np.empty_like(lower)
        shapes[:, 0] = np.clip(shape[0], min_w[keep], max_w[keep])
        shapes[:, 1] = reshapable_area / shapes[:, 0]
    upper = spaces[:, 2:] - shapes
    # high - width + width can round just outside a previously occupied rectangle.
    np.nextafter(upper, -np.inf, out=upper, where=upper + shapes > spaces[:, 2:])
    fits = (lower <= upper).all(axis=1)
    if not fits.all():
        spaces, upper, shapes = spaces[fits], upper[fits], shapes[fits]
        lower = spaces[:, :2]
    # Corners, projections onto each edge, and the closest feasible point to the prediction.
    choices = np.empty((len(lower), 3, 2))
    choices[:, 0] = lower
    choices[:, 1] = np.clip(ideal - shapes / 2, lower, upper)
    choices[:, 2] = upper
    return choices, shapes, spaces


def _best_cavity(rank, spaces):
    """Resolve equal scores in the same order as sorting all free rectangles."""
    k, index = divmod(int(rank.argmin()), 9)
    if k + 1 < len(spaces):
        # argmin already picked the first occurrence within the winning cavity.
        tied = rank[k + 1 :] == rank.flat[9 * k + index]
        if tied.any():
            ids = np.r_[k, k + 1 + np.flatnonzero(tied.any(axis=(1, 2)))]
            k = int(ids[np.lexsort(spaces[ids].T[::-1])[0]])
            index = int(rank[k].argmin())
    return k, index


def _cavity_wire(centers, neighbors, weights):
    """All nine Cartesian products of the three x and three y choices per cavity."""
    # Manhattan distance is separable. Evaluate each coordinate just once.
    connected = weights != 0
    nx, ny = neighbors[connected].T
    weights = weights[connected]
    x = np.abs(centers[:, :, 0, None] - nx) @ weights
    y = np.abs(centers[:, :, 1, None] - ny) @ weights
    return x[:, :, None] + y[:, None, :]


def _reserve_perimeter(problem: Problem, dims, span, fraction):
    """Shorten single-side blocks along a crowded edge without changing their area."""
    sizes = dims.copy()
    codes = problem.constraints[:, 4]
    flexible = ~problem.fixed & (problem.constraints[:, 2] <= 0)
    for bit, axis in ((1, 1), (2, 1), (8, 0), (4, 0)):
        movable = (codes == bit) & flexible
        if not movable.any():
            continue
        occupied = ((codes & bit) != 0) & ~movable
        room = span[axis] - sizes[occupied, axis].sum()
        demand = sizes[movable, axis].sum()
        scale = np.clip(fraction * room / demand, 0.52, 1.0)
        sizes[movable, axis] *= scale
        sizes[movable, 1 - axis] /= scale
    return sizes


def pack_outline(
    problem: Problem,
    dims,
    centers,
    area_factor: float,
    deadline: float,
    *,
    group_priority=False,
    follow_groups=False,
    anchor_axis=None,
    perimeter=None,
):
    """Try packing inside one shared outline. Return only a complete feasible layout."""
    lo, hi = _outline_bounds(problem, dims, centers, area_factor, anchor_axis)
    if (hi <= np.maximum(lo, 0)).any():
        return None
    if perimeter is not None:
        fraction = 0.65 if perimeter == "wide" else 0.82
        dims = _reserve_perimeter(problem, dims, hi - lo, fraction)
    spaces = np.array([[*np.maximum(lo, 0), *hi]])
    layout = np.column_stack((centers - dims / 2, dims))
    anchors = problem.targets[problem.preplaced]
    layout[problem.preplaced] = anchors
    placed = problem.preplaced.copy()
    for block in anchors:
        spaces = cut_free_rectangles(spaces, block, ordered=False)

    codes = problem.constraints[:, 4]
    sides = np.array([int(code).bit_count() for code in codes])
    if follow_groups:
        # Recompute priorities as mates are placed, including preplaced mates.
        order = placement_order(problem, dims)
    elif group_priority:
        # Keep room for highly connected blocks before the large cavities close.
        degree = problem.weights.sum(axis=1) + problem.pin_weights.sum(axis=1)
        relative = degree / degree.mean() if degree.any() else np.ones(problem.n)
        priority = np.log1p(problem.effective_areas * relative**2)
        grouped = problem.constraints[:, 3] > 0
        if perimeter is None:
            priority += 6 * sides + 2 * grouped
        else:
            # Rigid edge blocks cannot adapt to a narrow gap later in packing.
            rigid = (sides > 0) & (problem.fixed | (problem.constraints[:, 2] > 0))
            if perimeter == "wide":
                priority += 10 * sides + 3 * grouped + 3 * rigid
            else:
                priority += 12 * sides + 4 * grouped + 4 * rigid
        order = problem.movable[np.argsort(-priority[problem.movable], kind="stable")]
    else:
        # Reserve corners and sides first, then fill the interior in decreasing area order.
        order = problem.movable[
            np.lexsort((-problem.effective_areas[problem.movable], -sides[problem.movable]))
        ]
    current_centers = np.concatenate((centers, problem.pins))
    weights = np.column_stack((problem.weights, problem.pin_weights))
    np.fill_diagonal(weights, 0.0)
    for i in order:
        if time.perf_counter() >= deadline or not len(spaces):
            return None
        reshapable = not problem.fixed[i] and problem.constraints[i, 2] <= 0
        choices, shapes, cavities = _cavity_candidates(
            spaces, dims[i], centers[i], problem.areas[i] if reshapable else None
        )
        if not len(choices):
            return None
        cand_centers = choices + shapes[:, None, :] / 2
        rank = _cavity_wire(cand_centers, current_centers, weights[i]) / problem.wire_scale
        offsets = np.abs(cand_centers - centers[i])
        distance = (offsets[:, :, 0, None] + offsets[:, None, :, 1]) / problem.length_scale
        if follow_groups:
            # Stay closer to predicted shapes to leave room for subsequent mates.
            reshape = np.abs(np.log(shapes[:, 0] / dims[i, 0]))
            rank += 0.08 * distance + 0.04 * reshape[:, None, None]
        else:
            rank += (0.07 if perimeter == "compact" else 0.02) * distance
        x, y = choices[:, :, 0, None], choices[:, None, :, 1]
        if codes[i]:
            meets_side = np.ones(rank.shape, dtype=bool)
            for bit, edge, limit in (
                (1, x, lo[0]),
                (2, x + shapes[:, None, None, 0], hi[0]),
                (4, y + shapes[:, None, None, 1], hi[1]),
                (8, y, lo[1]),
            ):
                if codes[i] & bit:
                    meets_side &= np.abs(edge - limit) < 1e-6
            rank += (4 / problem.n_soft) * ~meets_side
        group = problem.constraints[i, 3]
        if group > 0:
            friends = layout[placed & (problem.constraints[:, 3] == group)]
            if len(friends):
                ends = choices + shapes[:, None, :]
                depth = np.minimum(ends[:, :, None], friends[:, :2] + friends[:, 2:]) - np.maximum(
                    choices[:, :, None], friends[:, :2]
                )
                dx, dy = depth[:, :, None, :, 0], depth[:, None, :, :, 1]
                touches = ((dx >= 0) & (dy > 0)) | ((dx > 0) & (dy >= 0))
                rank += (4 / problem.n_soft) * ~touches.any(axis=3)
        k, index = _best_cavity(rank, cavities)
        ix, iy = divmod(index, 3)
        layout[i] = [x[k, ix, 0], y[k, 0, iy], *shapes[k]]
        current_centers[i] = cand_centers[k, ix, 0], cand_centers[k, iy, 1]
        placed[i] = True
        spaces = cut_free_rectangles(spaces, layout[i], ordered=False)
    return layout if feasible(problem, layout) else None


def repair(problem: Problem, layout: np.ndarray) -> np.ndarray:
    layout = layout.copy()
    layout[problem.preplaced] = problem.targets[problem.preplaced]
    for _ in range(problem.n * 2):
        pairs = overlap_pairs(layout)
        if not len(pairs):
            return layout
        i, j = pairs[0]
        block = int(j if not problem.preplaced[j] else i)
        if problem.preplaced[block]:
            raise ValueError("Preplaced overlap cannot be repaired")
        other = np.delete(np.arange(problem.n), block)
        ideal = layout[block, :2] + layout[block, 2:] / 2
        layout[block] = place_block(problem, layout, block, other, ideal, grid_size=12)
    raise RuntimeError("Overlap repair did not converge")
