"""Body surface contacts and upper-body floor clearance for Motion Correction.

An extension of the foot / palm planner, not another solver:

* Probes: the lowest surface point of each knee, shin, thigh/buttock, pelvis
  and elbow/forearm patch, sampled by the caller like the sole probes.
* Timing: geometric evidence only, as for automatic hand contacts: a patch is
  in contact while it is within a small height of the frame's lowest support
  and moves slowly. Flight intervals are not grounded, except a seated pelvis /
  buttock at the frame's lowest point (a seated actor does not jump).
* Root: a grounded knee, shin or buttock grounds the WHOLE body through the
  existing root offset (ground_target). The torso, the root rotation and the
  stance foot goals are not changed.
* Legs: a knee or shin on the floor whose foot is free becomes an ankle goal
  for the native anatomical solver (the lower leg carries the knee's offset).
  A knee whose foot is planted keeps its residual.
* Arms: an elbow or forearm on the floor whose palm is free becomes a wrist
  goal for the fixed-length arm solver (hand_lock.solve).

Unreachable goals keep a residual. Bones are never stretched and no pose
outside the legs and arms is edited.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

# kind: (role joint per side, contact height above the frame's lowest support)
KINDS = {'knee': ((4, 5), .10), 'shin': ((4, 5), .06), 'thigh': ((1, 2), .05), 'hip': ((0,), .05), 'elbow': ((18, 19), .05)}
ROOT_KINDS = ('knee', 'shin', 'thigh', 'hip')
UPPER_ROLES = {'head': (15,), 'shoulder': (16, 17)}
# Keep the existing layout codes stable for archived SOMA inputs.
LAYOUT_KINDS = (*KINDS, *UPPER_ROLES)
LEG_KINDS = ('knee', 'shin')
CONFIG = dict(speed=.30, seat_speed=.60, leverage=2., wrist_move=.10, rate=.03, minimum=.15, gap=2, travel=.05, ramp=.2, iterations=4, clearance=.01, cap_raise=False,
              tolerance=1.,
              knee_pin=False, pin_move=.15, pin_swivel=45., pin_twist=15., pin_step=.02, pin_bridge=.6, pin_travel=.05, pin_ankle=25.,
              hand_floor_guard=False, hand_step=.02, hand_floor_ranges=None, hand_edge_step=.005)
# Lock Preset -> contact timing. Normal is CONFIG. Weak accepts fewer, clearer contacts (lower, slower, longer);
# Strong accepts faster-moving patches and bridges short dropouts (a higher contact height let a knee that is still
# coming down start a contact early). Root, leg and arm goals are the same for all presets.
PRESETS = {'weak': dict(tolerance=.7, speed=.20, minimum=.25), 'normal': {}, 'strong': dict(speed=.40, gap=4)}
WARNING = 'Body Contact applies to Flat Ground only.'
# A seated pelvis / buttock at the frame's lowest point is not a jump: the flight test (a whole-body rise) does not
# exclude it. Its lowest point rolls while the actor rocks, so its speed gate is looser.
SEAT_KINDS = ('hip', 'thigh')


def enabled(options):
    """Body Contact is checked and the correction uses one floor."""
    return bool(options.get('body_contact')) and options.get('mode', 'flat') == 'flat'


def role_weights(weights, parents, roles=range(22)):
    """[V,J] skin weights -> [V,22]: every joint's weight goes to its nearest ancestor among ``roles`` (fingers -> wrist,
    jaw / eyes -> head). ``parents`` is the full joint hierarchy (-1 at the root), ``roles`` the joint id of each role."""
    w = np.asarray(weights, np.float64)
    role = {int(j): r for r, j in enumerate(roles)}
    out = np.zeros((len(w), len(role)))
    for j in range(w.shape[1]):
        a = j
        while a >= 0 and a not in role:
            a = int(parents[a])
        out[:, role.get(a, 0)] += w[:, j]
    return out


def layout_codes(layout):
    """[(kind, side)] -> int array [K,2] (archives without pickled strings)."""
    names = LAYOUT_KINDS
    return np.asarray([[names.index(k), s] for k, s in layout], np.int64).reshape(-1, 2)


def layout_from_codes(codes):
    names = LAYOUT_KINDS
    return [(names[int(k)], int(s)) for k, s in np.asarray(codes).reshape(-1, 2)]


def options_config(options, tracks=None):
    """Body Contact sub-options of the correction options -> BodyContacts config (both off = unchanged).
    ``tracks``: the saved contact edits; a Hand Floor Guard track limits the guard to its frames."""
    config = dict(hand_floor_guard=bool(options.get('hand_floor_guard')), knee_pin=bool(options.get('knee_pin')))
    if (tracks or {}).get('hand_floor_guard') is not None:
        config['hand_floor_ranges'] = tracks['hand_floor_guard']
    return config


def hand_vertices(weights, limit=96):
    """[V,22] role skin weights -> vertex ids [2,K] of the left / right hand (palm + fingers: the wrist role dominates),
    evenly thinned to the same count K <= ``limit``; None without hand skin."""
    dom = np.asarray(weights).argmax(1)
    ids = [np.flatnonzero(dom == wrist) for wrist in (20, 21)]
    k = min(limit, *map(len, ids))
    if not k:
        return None
    return np.stack([i[np.linspace(0, len(i) - 1, k).round().astype(int)] for i in ids])


def hand_points(vertices, rest):
    """Hand vertices [2,K,3] of a pose whose wrists are unrotated (the rest frame) -> points in the wrist frames."""
    return np.asarray(vertices, np.float64) - np.asarray(rest, np.float64)[[20, 21], None]


def finish(plan, root, quat, report, *, sample_body=None, hand_points=None):
    """Finish elbow goals and upper-body clearance after the existing palm solver."""
    hands = report['hand_lock'].get('segments', ())
    plan.pin_legs(root, quat, report['floor'])
    arms = plan.arm_goals(root, quat, hands, report['floor'])
    locks = (*report.get('segments', ()), *hands)
    plan.apply_upper_clearance(root, quat, report['floor'], locks, sample_body)
    arms = plan.hand_floor(root, quat, report['floor'], hand_points, hands) or arms
    if plan.stats.get('upper_lift_frames', 0):
        report['max_root_y_offset_m'] = float(np.abs(root[:, 1] - plan.source_root[:, 1]).max())
    report['body_contacts'] = plan.report()
    return arms


def intervals(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def nearest(frames, n):
    """For every frame 0..n-1, the nearest of the sorted, non-empty ``frames`` (the earlier one on a tie)."""
    frames = np.asarray(frames)
    right = np.clip(np.searchsorted(frames, np.arange(n)), 0, len(frames) - 1)
    left = np.clip(right - 1, 0, len(frames) - 1)
    t = np.arange(n)
    return np.where(np.abs(frames[left] - t) <= np.abs(frames[right] - t), frames[left], frames[right])


def taper(mask, radius):
    """1 inside, a cosine ramp of ``radius`` frames outside (finite approach / release)."""
    w = mask.astype(np.float64)
    n = len(w)
    for s, e in intervals(mask):
        for k in range(1, radius + 1):
            v = .5 * (1 + np.cos(np.pi * k / (radius + 1)))
            if s - k >= 0:
                w[s - k] = max(w[s - k], v)
            if e - 1 + k < n:
                w[e - 1 + k] = max(w[e - 1 + k], v)
    return w


def edge_ease(inside, height, step, shortest, longest):
    """Ease inside each edge, using only the heights in that edge's own interval."""
    def ramp(heights):
        radius = shortest
        while True:
            peak = heights[:radius + 1].max()
            wider = min(longest, int(np.ceil(np.pi * peak / (2 * step))) - 1)
            if wider <= radius:
                samples = np.arange(1, min(len(heights), radius) + 1)
                return .5 * (1. - np.cos(np.pi * samples / (radius + 1)))
            radius = wider

    weight = np.asarray(inside, dtype=np.float64).copy()
    for start, end in intervals(inside):
        if start > 0:
            left = ramp(height[start:end])
            weight[start:start + len(left)] = left
        if end < len(weight):
            right = ramp(height[start:end][::-1])[::-1]
            weight[end - len(right):end] = np.minimum(weight[end - len(right):end], right)
    return weight


def region_vertices(rest_vertices, weights, rest, knee_radius=.09, elbow_radius=.08):
    """Vertex ids per (kind, side) from role skin weights [V,22] and role rest joints [22,3] (standing, y up)."""
    v = np.asarray(rest_vertices, np.float64)
    w = np.asarray(weights, np.float64)
    dom = w.argmax(1)
    out = {}
    for side, (hip, knee, ankle, toe, shoulder, elbow, wrist) in enumerate(((1, 4, 7, 10, 16, 18, 20), (2, 5, 8, 11, 17, 19, 21))):
        leg = w[:, [hip, knee, ankle, toe]].sum(1) > .5
        near_knee = np.linalg.norm(v - rest[knee], axis=1) < knee_radius
        foot = w[:, [ankle, toe]].sum(1) > .3
        out[('knee', side)] = np.flatnonzero(leg & near_knee & ~foot)
        out[('shin', side)] = np.flatnonzero((dom == knee) & ~near_knee & ~foot)
        # buttock / back of the thigh: the proximal part only (the distal thigh is low whenever the knee is down)
        along = (v - rest[hip]) @ (rest[knee] - rest[hip]) / np.sum((rest[knee] - rest[hip]) ** 2)
        out[('thigh', side)] = np.flatnonzero((dom == hip) & ~near_knee & (along < .6))
        arm = w[:, [shoulder, elbow, wrist]].sum(1) > .5
        near_elbow = np.linalg.norm(v - rest[elbow], axis=1) < elbow_radius
        # elbow + proximal forearm (the wrist end is low whenever the palm is down)
        along = (v - rest[elbow]) @ (rest[wrist] - rest[elbow]) / np.sum((rest[wrist] - rest[elbow]) ** 2)
        out[('elbow', side)] = np.flatnonzero(arm & (near_elbow | (dom == elbow)) & (along < .5) & (w[:, wrist] < .3))
        # The shoulder patch covers the collar and proximal upper arm.
        shoulder_axis = rest[elbow] - rest[shoulder]
        shoulder_distance = np.linalg.norm(v - rest[shoulder], axis=1)
        along = (v - rest[shoulder]) @ shoulder_axis / np.dot(shoulder_axis, shoulder_axis)
        collar = 13 + side
        out[('shoulder', side)] = np.flatnonzero(
            (w[:, collar] + w[:, shoulder] > .5) & (shoulder_distance < .17) & (along < .32))
    out[('hip', 0)] = np.flatnonzero(dom == 0)
    out[('head', 0)] = np.flatnonzero(dom == 15)
    return {k: ids for k, ids in out.items() if len(ids) >= 3}


def sample(vertices, groups, lowest=8, share=.03, share_range=(3, 25)):
    """-> (probes [n,K,3], contact height [n,K]).  Probe Y = the patch's physical minimum, XZ = mean of its lowest
    vertices.  Contact height = height of the patch's k-th lowest vertex (k = share of the patch, clipped): a patch
    touches only when several of its vertices are low, not one corner of it."""
    n = len(vertices)
    out = np.empty((n, len(groups), 3), np.float64)
    level = np.empty((n, len(groups)), np.float64)
    for k, ids in enumerate(groups):
        patch = np.asarray(vertices[:, ids], np.float64)
        y = np.sort(patch[..., 1], axis=1)
        order = np.argsort(patch[..., 1], axis=1)[:, :min(lowest, len(ids))]
        low = np.take_along_axis(patch, order[..., None], axis=1)
        out[:, k] = low.mean(1)
        out[:, k, 1] = y[:, 0]
        level[:, k] = y[:, int(np.clip(round(share * len(ids)), *share_range)) - 1 if len(ids) >= share_range[0] else -1]
    return out, level


class BodyContacts:
    """Planner state shared by the correction hooks.

    ``probes`` [n,K,3] in the motion's world frame, ``layout`` [(kind, side)]
    matching its columns, ``level`` [n,K] the contact heights of :func:`sample`.
    ``ranges`` optionally fixes the timing per column.
    """

    def __init__(self, probes, layout, fps=30., config=None, ranges=None, level=None, preset='normal'):
        probes = np.asarray(probes, np.float64)
        layout = [tuple(item) for item in layout]
        self.upper_cols = [i for i, (kind, _) in enumerate(layout) if kind in UPPER_ROLES]
        self.upper_layout = [layout[i] for i in self.upper_cols]
        self.upper_probes = probes[:, self.upper_cols] if self.upper_cols else None
        lower_cols = [i for i, (kind, _) in enumerate(layout) if kind not in UPPER_ROLES]
        self.probes = probes[:, lower_cols] if self.upper_cols else probes
        self.level = self.probes[..., 1] if level is None else np.asarray(level, np.float64)
        if level is not None and self.upper_cols:
            self.level = self.level[:, lower_cols]
        self.layout = [layout[i] for i in lower_cols]
        self.upper_roles = np.asarray([UPPER_ROLES[kind][side] for kind, side in self.upper_layout], dtype=int)
        self.upper_counts = {}
        self.fps = float(fps)
        self.cfg = {**CONFIG, **PRESETS[preset], **(config or {})}
        self.ranges = ranges or {}
        self.automatic_ranges = {}
        self.roles = np.array([KINDS[k][0][min(s, len(KINDS[k][0]) - 1)] for k, s in self.layout], dtype=int)
        self.kind = np.array([k for k, _ in self.layout], dtype=str)
        self.side = np.array([s for _, s in self.layout], dtype=int)
        n, K = self.probes.shape[:2]
        self.active = np.zeros((n, K), bool)
        self.weight = np.zeros((n, K))
        self.anchor = np.full((n, K, 3), np.nan)
        self.segments = []
        self.root_weight = np.zeros(n)
        self.stats = dict(no_penetration_frames=0, leverage_limited_frames=0, leg_goal_frames=0, leg_goal_error_max_m=0., foot_clearance_frames=0, arm_goal_frames=0,
                          arm_goal_error_max_m=0., limited_drop_m=0., limited_raise_m=0.)

    # ---------------------------------------------------------------- timing
    def detect(self, foot_height, flight):
        cfg = self.cfg
        n, K = self.probes.shape[:2]
        if n < 2 or not K:
            return
        h = self.level
        lowest = np.minimum(self.probes[..., 1].min(1), np.asarray(foot_height).min(1))
        xz = gaussian_filter1d(self.probes[..., [0, 2]], max(.5, self.fps * .04), axis=0, mode='nearest')
        speed = np.linalg.norm(np.gradient(xz, axis=0), axis=-1) * self.fps
        tol = np.array([KINDS[k][1] for k in self.kind]) * cfg['tolerance']
        seat = np.isin(self.kind, SEAT_KINDS)
        gate = np.where(seat, cfg['seat_speed'], cfg['speed'])
        active = (h - lowest[:, None] < tol) & (speed < gate) & (~np.asarray(flight)[:, None] | seat)
        minimum = max(4, round(self.fps * cfg['minimum']))
        for k in range(K):
            for s, e in intervals(~active[:, k]):
                if s > 0 and e < n and e - s <= cfg['gap']:
                    active[s:e, k] = True
            for s, e in intervals(active[:, k]):
                if e - s < minimum:
                    active[s:e, k] = False
            kind, side = self.layout[k]
            self.automatic_ranges[f'{kind}_{side}'] = [(int(s), int(e)) for s, e in intervals(active[:, k])]
            if (kind, side) in self.ranges:
                active[:, k] = False
                for s, e in self.ranges[kind, side]:
                    active[s:e, k] = True
        self.active = active
        # One pin per stance; a travelling contact (crawling) starts a new pin
        # once it drifts, as the foot anchors do.
        for k in range(K):
            for s, e in intervals(active[:, k]):
                start = s
                while start < e:
                    stop = start + 1
                    while stop < e and np.linalg.norm(self.probes[stop, k, [0, 2]] - self.probes[start, k, [0, 2]]) < cfg['travel']:
                        stop += 1
                    if e - stop < minimum:
                        stop = e
                    a = np.median(self.probes[start:stop, k], axis=0)
                    self.anchor[start:stop, k] = a
                    self.segments.append(dict(kind=self.layout[k][0], side=int(self.layout[k][1]), start=int(start), end=int(stop),
                                              anchor=a.tolist()))
                    start = stop
        radius = max(2, round(self.fps * cfg['ramp']))
        self.weight = np.stack([taper(active[:, k], radius) for k in range(K)], 1) if K else self.weight
        # anchors also cover the approach / release frames (nearest stance)
        for k in range(K):
            known = np.flatnonzero(np.isfinite(self.anchor[:, k, 0]))
            if len(known):
                near = known[np.abs(np.arange(n)[:, None] - known[None]).argmin(1)]
                self.anchor[:, k] = self.anchor[near, k]

    # ------------------------------------------------------------------ root
    def ground(self, rest, root, quat, probes, active, shift, floor, fps, mode):
        from .correction import airborne_excursions, fk, ground_target
        self.rest = np.asarray(rest, np.float64)
        self.source_root = np.asarray(root, np.float64)
        n = len(root)
        j, g = fk(rest, root, quat)
        rel = self.probes - j[:, self.roles]
        self.offsets = np.einsum('tkji,tkj->tki', g[:, self.roles], rel)          # probe in its role joint's frame
        if self.upper_layout:
            offsets = self.upper_probes - j[:, self.upper_roles]
            self.upper_offsets = np.einsum('tkji,tkj->tki', g[:, self.upper_roles], offsets)
        foot_height = np.asarray(probes)[..., 1].reshape(n, 2, 2).min(2)
        self.foot_height = foot_height
        self.sole_active = np.asarray(active, bool).copy()
        flight = airborne_excursions(probes, fps) if mode == 'flat' else np.zeros(n, bool)
        self.detect(foot_height, flight)
        root_cols = np.isin(self.kind, ROOT_KINDS)
        body_active = self.active[:, root_cols]
        support_body = body_active.any(1)
        if mode != 'flat' or not support_body.any():
            self.floor = floor
            return shift, floor
        if not np.asarray(active).any():
            floor = float(np.quantile(self.probes[..., 1][:, root_cols][body_active], .05))
        self.floor = floor
        body_height = np.where(body_active, self.probes[..., 1][:, root_cols], np.inf).min(1)
        foot = np.where(active, foot_height, np.inf).min(1)
        support = np.asarray(active).any(1) | support_body
        height = np.where(support_body, body_height, foot)
        out = np.array(shift, copy=True)
        target = ground_target(height, support, floor, fps)
        # one-sided, per frame: the banded grounding may carry a large seated drop into neighbouring frames; the root
        # never pushes a knee, shin or buttock below the floor (not a filter: frames above the limit are unchanged).
        # Hands do not bound it (they would hold the body up in hands-only stretches); palms are the palm lock's
        # (feet are not counted: RGBMocap's stance goals / swing guard already keep the soles on or above the floor)
        lowest = np.where(root_cols, self.probes[..., 1], np.inf).min(1)
        limit = np.where(np.isfinite(lowest), floor - lowest, -np.inf)
        self.stats['no_penetration_frames'] = int((target < limit - 1e-6).sum())
        # the part of the root offset added by body supports changes by at most `rate` per frame (a support that starts or
        # ends together with a jump of the source would otherwise switch it in one frame); a bound on the correction,
        # the source motion itself is not filtered
        extra = np.maximum(target, limit) - np.asarray(shift, np.float64)[:, 1]
        rate = self.cfg['rate'] * 30. / fps
        for t in range(1, n):
            extra[t] = np.clip(extra[t], extra[t - 1] - rate, extra[t - 1] + rate)
        for t in range(n - 2, -1, -1):
            extra[t] = np.clip(extra[t], extra[t + 1] - rate, extra[t + 1] + rate)
        out[:, 1] = np.clip(np.maximum(np.asarray(shift, np.float64)[:, 1] + extra, limit), -.75, .75)
        self.root_weight = taper(support_body, max(2, round(fps * self.cfg['ramp'])))
        self._leg_offsets(out, flight, floor)
        return out, floor

    def _leg_offsets(self, shift, flight, floor):
        """Knee / shin stance offsets per leg, carried into the neighbouring frames by the same bounded Hermite
        approach / release as the sole offsets (contact_trajectory.contact_offsets)."""
        from .contact_trajectory import contact_offsets
        n = len(shift)
        active = np.zeros((n, 2), bool)
        support = np.zeros((n, 2, 3))
        anchor = np.zeros((n, 2, 3))
        segments = []
        for f in (0, 1):
            for kind in ('shin', 'knee'):                        # knee wins where both touch
                cols = np.flatnonzero((self.kind == kind) & (self.side == f))
                for c in cols:
                    m = self.active[:, c]
                    support[m, f] = self.probes[m, c]
                    anchor[m, f] = self.anchor[m, c]
                    anchor[m, f, 1] = floor
                    active[:, f] |= m
            for s, e in intervals(active[:, f]):
                segments.append(dict(foot=f, start=int(s), end=int(e)))
        # approach / release are always planned here: a body goal released into a frame the sole planner calls flight
        # would otherwise end in a single frame
        offsets, transition = contact_offsets(support, active, anchor, support, shift, segments, self.fps,
                                              np.ones((n, 2), np.float32), np.zeros(n, bool))
        self.leg_active, self.leg_transition = active, transition
        self.leg_offsets = offsets
        self.leg_support = support
        self.shift_ground = np.asarray(shift, np.float64).copy()
        # approach / release frames: the same material point (knee or shin patch) as the nearest stance
        for f in (0, 1):
            col = np.full(n, -1)
            for kind in ('shin', 'knee'):
                for c in np.flatnonzero((self.kind == kind) & (self.side == f)):
                    col[self.active[:, c]] = c
            known = np.flatnonzero(col >= 0)
            if len(known):
                near = col[known[np.abs(np.arange(n)[:, None] - known[None]).argmin(1)]]
                free = ~active[:, f]
                self.leg_support[free, f] = self.probes[np.flatnonzero(free), near[free]]
        self.leg_cols = [np.flatnonzero((self.kind == 'knee') & (self.side == f)) for f in (0, 1)]

    def limit_drop(self, drop):
        # Lowering for out-of-reach feet would push a grounded knee or buttock
        # through the floor: the foot keeps the residual instead.
        out = drop * (1 - self.root_weight)
        self.stats['limited_drop_m'] = float(np.max(drop - out, initial=0.))
        return out.astype(drop.dtype)

    def limit_raise(self, raise_):
        if not self.cfg['cap_raise']:
            return raise_
        out = raise_ * (1 - self.root_weight)
        self.stats['limited_raise_m'] = float(np.max(raise_ - out, initial=0.))
        return out.astype(raise_.dtype)

    # ------------------------------------------------------------------ legs
    def _probe(self, j, g, cols, t):
        return j[t, self.roles[cols]] + np.einsum('tij,tj->ti', g[t, self.roles[cols]], self.offsets[t, cols])

    def leg_goals(self, left, right, roots, quat, targets, solve_active, planned, floor):
        from .anatomical_ik import solve_legs
        from .correction import PARENTS, fk
        cfg = self.cfg
        targets = np.array(targets, np.float64, copy=True)
        solve_active = np.array(solve_active, copy=True)
        if getattr(self, 'leg_offsets', None) is None:
            return targets.astype(np.float32), solve_active
        m = right - left
        roots = np.asarray(roots, np.float64)
        positions, world = fk(self.rest, self.source_root[left:right], quat)
        moved = roots - self.source_root[left:right]                         # final root shift
        follow = positions[:, [7, 8]] + moved[:, None]
        base = np.where(solve_active[..., None], targets, follow)
        radius = max(2, round(self.fps * cfg['ramp']))
        foot_w = np.stack([taper(np.asarray(planned)[:, f], radius) for f in (0, 1)], 1)
        for f in (0, 1):
            if not len(self.leg_cols[f]):
                continue
            act = self.leg_active[left:right, f]
            tr = self.leg_transition[left:right, f]
            a = (1 - foot_w[:, f]) * (act | tr)
            ids = np.flatnonzero(a > 1e-4)
            if not len(ids):
                continue
            # knee goal = the probe carried by the grounding shift + the stance / transition offset; in contact frames it is
            # the anchor on the floor, away from them it blends back to the probe following the final root
            g = taper(self.leg_active[:, f], radius)[left:right][ids, None]
            sh = self.shift_ground[left:right][ids] * g + moved[ids] * (1 - g)
            goal = self.leg_support[left:right][ids, f] + sh + self.leg_offsets[left:right][ids, f]
            # which material point: the stance column (knee or shin) recorded in leg_support, located on the shin bone
            off = np.einsum('tji,tj->ti', world[ids, 4 + f], self.leg_support[left:right][ids, f] - positions[ids, 4 + f])
            tgt = base[ids, f].copy()
            on = np.zeros((m, 2), bool)
            on[ids, f] = True
            first = None
            for _ in range(cfg['iterations']):
                trial = targets.copy()
                trial[ids, f] = tgt
                local, _ = solve_legs(self.rest, positions, world, roots, trial, on)
                jj, gg = _fk_local(self.rest, roots, local, PARENTS)
                probe = jj[ids, 4 + f] + np.einsum('tij,tj->ti', gg[ids, 4 + f], off)
                err = goal - probe
                first = np.linalg.norm(err, axis=1) if first is None else first
                tgt = tgt + err
            # an ill-conditioned knee goal (the ankle would have to move much more than the knee) is scaled back: the knee
            # keeps a residual instead of the lower leg swinging away
            move = tgt - base[ids, f]
            cap = cfg['leverage'] * first + .02
            norm = np.linalg.norm(move, axis=1)
            scale = np.minimum(1., cap / np.maximum(norm, 1e-9))
            self.stats['leverage_limited_frames'] += int((scale < 1).sum())
            tgt = base[ids, f] + (a[ids] * scale)[:, None] * move
            # a free foot carried down with its knee may not enter the floor
            sole = self.foot_height[left:right][ids, f] + tgt[:, 1] - positions[ids, 7 + f, 1]
            low = sole < floor - cfg['clearance']
            tgt[low, 1] += (floor - cfg['clearance']) - sole[low]
            self.stats['foot_clearance_frames'] += int(low.sum())
            full = (a[ids] > .999) & act[ids]
            self.stats['leg_goal_frames'] += int(full.sum())
            self.stats['leg_goal_error_max_m'] = max(self.stats['leg_goal_error_max_m'], float(np.linalg.norm(err[full], axis=1).max(initial=0.)))
            targets[ids, f] = tgt
            solve_active[ids, f] = True
        return targets.astype(np.float32), solve_active

    # ------------------------------------------------------------------ arms
    def arm_goals(self, root, quat, palm_segments, floor):
        """Elbow / forearm contacts of arms whose palm is free -> wrist goals for hand_lock.solve (in place).
        -> True when an arm was solved."""
        from .correction import fk
        from .hand_lock import solve
        n = len(root)
        palm = np.zeros((n, 2), bool)
        for s in palm_segments or []:
            palm[s['start']:s['end'], s['foot']] = True
        palm_w = np.stack([taper(palm[:, h], max(2, round(self.fps * self.cfg['ramp']))) for h in (0, 1)], 1)
        j, g = fk(self.rest, root, quat)
        targets = j[:, [20, 21]].copy()
        active = np.zeros((n, 2), bool)
        for h in (0, 1):
            cols = np.flatnonzero((self.kind == 'elbow') & (self.side == h))
            if not len(cols):
                continue
            w = self.weight[:, cols]
            best = w.argmax(1)
            a = w[np.arange(n), best] * (1 - palm_w[:, h])
            ids = np.flatnonzero(a > 1e-4)
            if not len(ids):
                continue
            col = cols[best[ids]]
            elbow = j[ids, self.roles[col]] + np.einsum('tij,tj->ti', g[ids, self.roles[col]], self.offsets[ids, col])
            goal = self.anchor[ids, col].copy()
            goal[:, 1] = floor
            move = goal - elbow
            norm = np.linalg.norm(move, axis=1, keepdims=True)
            move *= np.minimum(1., self.cfg['wrist_move'] / np.maximum(norm, 1e-9))       # bounded, like the palm plan
            targets[ids, h] += a[ids, None] * move
            active[ids, h] = True
            self.stats['arm_goal_frames'] += int((a[ids] > .999).sum())
        if active.any():
            quat[:] = solve(self.rest, root, quat, targets, active)
            j2, g2 = fk(self.rest, root, quat)
            for h in (0, 1):
                cols = np.flatnonzero((self.kind == 'elbow') & (self.side == h))
                for c in cols:
                    m = self.active[:, c] & active[:, h]
                    if m.any():
                        p = j2[m, self.roles[c]] + np.einsum('tij,tj->ti', g2[m, self.roles[c]], self.offsets[m, c])
                        goal = self.anchor[m, c].copy()
                        goal[:, 1] = floor
                        self.stats['arm_goal_error_max_m'] = max(self.stats['arm_goal_error_max_m'], float(np.linalg.norm(p - goal, axis=1).max()))
        return bool(active.any())

    def apply_upper_clearance(self, root, quat, floor, locks, sample_body):
        if not self.upper_layout or len(root) < 2:
            return
        if sample_body is None:
            # The bridge from native SOMA has sampled probes and joint frames.
            # Carry each probe by its role when final skinning runs separately.
            from .correction import fk
            joints, world = fk(self.rest, root, quat)
            points = joints[:, self.upper_roles] + np.einsum(
                'tkij,tkj->tki', world[:, self.upper_roles], self.upper_offsets)
            heights = points[..., 1]
            lowest = heights.min(1)
            if self.layout:
                lowest = np.minimum(lowest, self.probes[..., 1].min(1) + root[:, 1] - self.source_root[:, 1])
        else:
            points = np.empty_like(self.upper_probes)
            lowest = np.empty(len(root))
            for start in range(0, len(root), 128):
                end = min(start + 128, len(root))
                sampled, _ = sample_body(root[start:end], quat[start:end])
                points[start:end] = sampled[:, self.upper_cols]
                lowest[start:end] = sampled[..., 1].min(1)
            heights = points[..., 1]

        # A low shoulder/head can support a roll without a stationary XZ pin.
        # Keep this pass vertical and leave all existing hand/foot locks intact.
        eligible = ((heights <= floor + .045) & (heights <= lowest[:, None] + .055)
                    & (heights < root[:, 1, None] + .06))
        for col, (kind, side) in enumerate(self.upper_layout):
            self.automatic_ranges[f'{kind}_{side}'] = [(int(s), int(e)) for s, e in intervals(eligible[:, col])]
            if (kind, side) in self.ranges:
                eligible[:, col] = False
                for first, end in self.ranges[kind, side]:
                    eligible[first:end, col] = heights[first:end, col] <= floor + .045
        request = np.maximum(np.where(eligible, floor - .008 - heights, 0.).max(1), 0.)
        locked = np.zeros(len(root), dtype=bool)
        for segment in locks:
            locked[segment['start']:segment['end']] = True
        lift = bounded_upper_lift(request, locked, self.cfg['rate'] * 30. / self.fps)
        root[:, 1] += lift.astype(root.dtype)
        points[..., 1] += lift[:, None]
        self.stats['upper_lift_frames'] = int(np.count_nonzero(lift))
        self.stats['upper_lift_max_m'] = float(lift.max())
        near_floor = eligible & (np.abs(points[..., 1] - floor) <= .025)
        self.stats['upper_near_floor_frames'] = {}
        for col, (kind, side) in enumerate(self.upper_layout):
            name = f'{kind}_{"C" if kind == "head" else "LR"[side]}'
            self.upper_counts[name] = int(eligible[:, col].sum())
            self.stats['upper_near_floor_frames'][name] = int(near_floor[:, col].sum())
            # Store nearby detected anchors for the viewport, including a
            # residual when lift is bounded by the surrounding locks.
            patch = points[:, col]
            for start, end in intervals(eligible[:, col]):
                first = start
                while first < end:
                    stop = first + 1
                    while stop < end and np.linalg.norm(patch[stop, [0, 2]] - patch[first, [0, 2]]) < self.cfg['travel']:
                        stop += 1
                    anchor = np.median(patch[first:stop], axis=0)
                    self.segments.append(dict(kind=kind, side=side, start=int(first), end=int(stop),
                                              anchor=anchor.tolist()))
                    first = stop

    # ------------------------------------------------------------- knee pins
    def pin_legs(self, root, quat, floor):
        """Knee Pin (``knee_pin``, experimental): after the leg solve, hold ONE material point of a grounded knee / shin
        patch on ONE floor point per contact range (in place on ``quat``).  Hip (ball joint) and the native knee hinge
        (calibrated axis, 160 degree limit) only; the root, trunk and free ankle's world rotation are kept. Foot Lock
        has priority, and a manually edited leg uses the selected knee/shin intervals. For automatic timings a short
        gap can be bridged if the probe stays within ``pin_travel``. Unreachable pins keep a residual. Frames that
        worsen floor penetration or exceed the ankle limit retain the incoming leg pose, with easing around them."""
        from scipy.spatial.transform import Rotation
        from .correction import fk
        cfg = self.cfg
        if not cfg['knee_pin'] or getattr(self, 'rest', None) is None or not len(self.layout):
            return quat
        n = len(root)
        root = np.asarray(root, np.float64)
        radius = max(2, round(self.fps * cfg['ramp']))
        j0, g0 = fk(self.rest, root, quat)
        source = Rotation.from_quat(np.asarray(quat, np.float64)[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(n, 22, 3, 3)
        stats = dict(pin_frames=0, pin_error_p90_m=0., pin_error_max_m=0., pin_limited_frames=0, pin_released_frames=0)
        segments, errors = [], []
        for f, leg in enumerate(((1, 4, 7), (2, 5, 8))):
            plan = self._pin_plan(f, j0, g0, floor, radius)
            if plan is None:
                continue
            ids, cs, w, anchor, material, ranges = plan
            segments.extend(ranges)
            released = np.zeros(n, bool)
            release = self._pin_ramp(cfg['pin_move'], radius)
            for _ in range(6):
                weight = w * (1 - taper(released, release)[ids])
                on = weight > 1e-4
                frames = ids[on]
                if not len(frames):
                    break
                local, limited, rejected = self._pin_leg(
                    leg, root, source, frames, cs[on], weight[on], anchor[on], material[on], floor)
                released[frames[rejected]] = True
                if not rejected.any():
                    break
            if len(frames) and (~rejected).any():
                # A rejection on the final pass also keeps the original pose.
                accepted = ~rejected
                for joint in leg:
                    quat[frames[accepted], joint] = Rotation.from_matrix(local[accepted, joint]).as_quat()[:, [3, 0, 1, 2]]
                full = (weight[on] > .999) & accepted
                if full.any():
                    j, g = fk(self.rest, root, quat)
                    point = self._pin_probe(j, g, frames[full], cs[on][full], material[on][full])
                    errors.append(np.linalg.norm(point - anchor[on][full], axis=1))
                stats['pin_frames'] += int(full.sum())
                stats['pin_limited_frames'] += int((limited & full).sum())
            stats['pin_released_frames'] += int((released[ids] & (w > .999)).sum())
        if errors and len(np.concatenate(errors)):
            e = np.concatenate(errors)
            stats['pin_error_p90_m'] = float(np.percentile(e, 90))
            stats['pin_error_max_m'] = float(e.max())
        self.stats.update(stats)
        self.pin_segments = segments
        return quat

    def _pin_probe(self, j, g, ids, cs, offset):
        return j[ids, self.roles[cs]] + np.einsum('tij,tj->ti', g[ids, self.roles[cs]], offset)

    def _pin_plan(self, f, j0, g0, floor, radius):
        """Plan the Knee Pin targets for one leg."""
        cfg = self.cfg
        n = len(j0)
        col = np.full(n, -1)
        for kind in ('shin', 'knee'):                                       # knee wins where both touch
            for c in np.flatnonzero((self.kind == kind) & (self.side == f)):
                col[self.active[:, c]] = c
        mask = col >= 0
        if not mask.any():
            return None
        # Edited lanes define the allowed support windows for this leg. Only automatic gaps may be bridged.
        manual = any((kind, f) in self.ranges for kind in LEG_KINDS)
        ranges = intervals(mask)
        for (s0, s), (e, _) in zip(ranges, ranges[1:]):
            if not manual and e - s <= round(cfg['pin_bridge'] * self.fps):
                c = col[s - 1]
                off = np.median(self.offsets[s0:s, c], axis=0)
                p = self._pin_probe(j0, g0, np.arange(s - 1, e + 1), np.full(e - s + 2, c), np.broadcast_to(off, (e - s + 2, 3)))
                if np.linalg.norm(p - p[0], axis=1).max() <= cfg['pin_travel']:
                    mask[s:e] = True
                    col[s:e] = c
        anchor = np.full((n, 3), np.nan)
        material = np.full((n, 3), np.nan)
        segments = []
        for s, e in intervals(mask):
            ids = np.arange(s, e)
            knee_cols = [c_ for c_ in np.unique(col[ids]) if self.kind[c_] == 'knee']
            c = int(knee_cols[0]) if knee_cols else int(np.bincount(col[ids]).argmax())
            # one material point (the patch's median lowest point in the knee frame; a per-frame lowest point rolls),
            # held where the solved leg put it (median over the range), at its height above the patch's lowest point
            off = np.median(self.offsets[ids, c], axis=0)
            cs = np.full(len(ids), c)
            p = self._pin_probe(j0, g0, ids, cs, np.broadcast_to(off, (len(ids), 3)))
            lowest = self._pin_probe(j0, g0, ids, cs, self.offsets[ids, c])
            a = np.median(p, axis=0)
            a[1] = floor + max(0., float(np.median(p[:, 1] - lowest[:, 1])))
            anchor[s:e] = a
            material[s:e] = off
            col[s:e] = c
            segments.append(dict(side=f, start=int(s), end=int(e), anchor=a.tolist(), kind=self.layout[c][0]))
        near = nearest(np.flatnonzero(mask), n)
        col, anchor, material = col[near], anchor[near], material[near]       # ramp frames: the nearest range
        # Size the cosine ramps from the estimated correction. Manual boundaries ease inside the selected windows.
        w = np.zeros(n)
        segs = intervals(mask)
        for k_, (s, e) in enumerate(segs):
            room = ((s - segs[k_ - 1][1]) // 2 - 1 if k_ else n, (segs[k_ + 1][0] - e) // 2 - 1 if k_ + 1 < len(segs) else n)
            seg = np.zeros(n)
            seg[s:e] = 1.
            for (end, sign), lim in zip(((s, -1), (e - 1, 1)), room):
                if manual and ((sign < 0 and s > 0) or (sign > 0 and e < n)):
                    lim = 0
                # the largest offset the ramp has to carry (the estimated knee can keep moving away from the anchor)
                r = radius
                for _ in range(3):
                    t = np.clip(end + sign * np.arange(r + 1), 0, n - 1)
                    gap = np.linalg.norm(self._pin_probe(j0, g0, t, col[t], material[t]) - anchor[t], axis=1).max()
                    r = self._pin_ramp(gap, radius)
                top = end - sign * (r - max(0, min(r, lim)))                    # the last frame at full weight
                for k in range(1, r + 1):
                    t, v = top + sign * k, .5 * (1 + np.cos(np.pi * k / (r + 1)))
                    if 0 <= t < n:
                        seg[t] = min(seg[t], v) if s <= t < e else max(seg[t], v)
            w = np.maximum(w, seg)
        if manual:
            w[~mask] = 0.
        # Keep the original Foot Lock pose, including its ankle position, throughout every stance frame.
        w *= 1 - taper(self.sole_active[:, f], radius)
        ids = np.flatnonzero(w > 1e-4)
        return ids, col[ids], w[ids], anchor[ids], material[ids], segments

    def _pin_ramp(self, gap, radius):
        """Bounded cosine ramp length estimated from a correction of ``gap`` metres."""
        return int(np.clip(np.ceil(np.pi * gap / (2 * self.cfg['pin_step'] * 30. / self.fps)) - 1, radius, 4 * radius))

    def _pin_leg(self, leg, root, source, ids, cs, w, anchor, material, floor):
        """Solve the free leg and identify frames that must retain their incoming pose."""
        from scipy.spatial.transform import Rotation
        from .correction import PARENTS
        from .mixamo_rig import align
        cfg = self.cfg
        hip, knee, ankle = leg
        rest = self.rest
        local = source[ids].copy()
        j0, g0 = _fk_local(rest, root[ids], local, PARENTS)
        upper = rest[knee] - rest[hip]
        lower = rest[ankle] - rest[knee]
        lt, ls = np.linalg.norm(upper), np.linalg.norm(lower)
        axis = align([0, -1, 0], upper) @ np.array([1., 0, 0])
        k0, a0 = j0[:, knee].copy(), j0[:, ankle].copy()
        ankle_world = g0[:, ankle].copy()
        every = np.arange(len(ids))
        source_point = self._pin_probe(j0, g0, every, cs, material)
        goal = source_point + w[:, None] * (anchor - source_point)
        limited = np.zeros(len(ids), bool)
        for _ in range(cfg['iterations']):
            j, g = _fk_local(rest, root[ids], local, PARENTS)
            h = j[:, hip]
            p = self._pin_probe(j, g, every, cs, material)
            kg = j[:, knee] + goal - p
            d = kg - k0
            dn = np.linalg.norm(d, axis=1, keepdims=True)
            over = dn[:, 0] > cfg['pin_move']
            kg = np.where(over[:, None], k0 + d * cfg['pin_move'] / np.maximum(dn, 1e-9), kg)
            ks = h + lt * (kg - h) / np.maximum(np.linalg.norm(kg - h, axis=1, keepdims=True), 1e-9)
            ag = a0 + ks - k0
            at = ks + ls * (ag - ks) / np.maximum(np.linalg.norm(ag - ks, axis=1, keepdims=True), 1e-9)
            v = np.einsum('tij,j->ti', local[:, knee], lower)
            dot = v @ axis
            perp = v - dot[:, None] * axis
            a_, b_ = perp @ upper, np.cross(axis, v) @ upper
            rad = np.hypot(a_, b_)
            desired = (np.sum((at - h) ** 2, axis=1) - lt * lt - ls * ls) * .5 - (upper @ axis) * dot
            flex = np.minimum(np.arccos(np.clip(desired / np.maximum(rad, 1e-12), -1, 1)), np.deg2rad(160))
            bend = Rotation.from_rotvec((np.arctan2(b_, a_) + flex)[:, None] * axis).as_matrix()
            kl = bend @ local[:, knee]
            gh = g[:, hip]
            u = np.einsum('tij,j->ti', gh, upper)
            e = np.einsum('tij,tj->ti', gh, upper + np.einsum('tij,j->ti', kl, lower))
            M = 10. * np.einsum('ti,tj->tij', ks - h, u) + np.einsum('ti,tj->tij', at - h, e)
            U_, _, Vt = np.linalg.svd(M)
            D = np.ones((len(ids), 3))
            D[:, 2] = np.sign(np.linalg.det(U_ @ Vt))
            rot = (U_ * D[:, None]) @ Vt
            ang = Rotation.from_matrix(rot).as_rotvec()
            an = np.linalg.norm(ang, axis=1)
            big = an > np.deg2rad(cfg['pin_swivel'])
            if big.any():
                rot[big] = Rotation.from_rotvec(ang[big] * (np.deg2rad(cfg['pin_swivel']) / an[big])[:, None]).as_matrix()
            u_new = np.einsum('tij,tj->ti', rot, u)
            swing = np.stack([align(u[k], u_new[k]) for k in range(len(ids))])
            tw = Rotation.from_matrix(np.swapaxes(swing, -1, -2) @ rot).as_rotvec()
            twn = np.linalg.norm(tw, axis=1)
            over_t = twn > np.deg2rad(cfg['pin_twist'])
            if over_t.any():
                rot[over_t] = swing[over_t] @ Rotation.from_rotvec(tw[over_t] * (np.deg2rad(cfg['pin_twist']) / twn[over_t])[:, None]).as_matrix()
            limited |= big | over | over_t
            gh_new = rot @ gh
            local[:, hip] = np.swapaxes(g[:, PARENTS[hip]], -1, -2) @ gh_new
            local[:, knee] = kl
            local[:, ankle] = np.swapaxes(gh_new @ kl, -1, -2) @ ankle_world      # the foot keeps its world rotation
        change = np.swapaxes(source[ids, ankle], -1, -2) @ local[:, ankle]
        turned = np.arccos(np.clip((np.trace(change, axis1=1, axis2=2) - 1) / 2, -1, 1)) > np.deg2rad(cfg['pin_ankle'])
        j, g = _fk_local(rest, root[ids], local, PARENTS)
        # Check both sampled patches in the solved pose. Existing penetration may improve or stay as it was.
        cols = np.flatnonzero(np.isin(self.kind, LEG_KINDS) & (self.side == hip - 1))
        offsets = self.offsets[ids[:, None], cols]
        joints = self.roles[cols]
        source_height = j0[:, joints, 1] + np.einsum('tki,tki->tk', g0[:, joints, 1], offsets)
        height = j[:, joints, 1] + np.einsum('tki,tki->tk', g[:, joints, 1], offsets)
        penetrated = (height < np.minimum(source_height, floor) - 1e-5).any(axis=1)
        return local, limited, turned | penetrated

    # ------------------------------------------------------- free-hand floor
    def hand_floor(self, root, quat, floor, hand_points, palm_segments=()):
        """Hand Floor Guard (``hand_floor_guard``): no hand point below the floor.  ``hand_points`` [2,K,3] or
        [n,2,K,3] = hand surface points (palm + fingers) in the wrist's frame.  Frames whose lowest point is below the
        floor get a wrist goal raised by the penetration; the raise changes by <= ``hand_step`` per frame (a bound on the
        correction, not a filter).  The fixed-length arm solve (hand_lock.solve) bends the elbow, its branch continuous
        in time; the +-30 degree elbow limit keeps a residual.  Hand Lock (``palm_segments``) and elbow contact frames keep
        their arm, the guard eases out towards them.  ``hand_floor_ranges`` (None: the whole clip) limits the guard to
        [start, end) intervals: only a penetration inside them counts, the frames outside keep their arm, and at each
        interval edge the guard eases in or out inside the interval over at least ``ramp``, longer for a deeper raise
        there, so that the easing changes it by at most ``hand_edge_step`` a frame.  Arm only, in place on ``quat``."""
        from .correction import PARENTS, fk
        from .foot_contacts import range_mask
        from .hand_lock import solve
        cfg = self.cfg
        if not cfg['hand_floor_guard'] or getattr(self, 'rest', None) is None or hand_points is None:
            return False
        n = len(root)
        P = np.asarray(hand_points, np.float64)
        P = np.broadcast_to(P, (n, *P.shape)) if P.ndim == 3 else P

        def lowest(q):
            j, g = fk(self.rest, root, q)
            height = j[:, [20, 21], 1][..., None] + np.einsum('thij,thkj->thki', g[:, [20, 21]], P)[..., 1]
            return height.min(2), j, g

        low, j, g = lowest(quat)
        need = np.maximum(floor - low, 0.)
        outside = np.zeros(n, bool) if cfg['hand_floor_ranges'] is None else ~range_mask(cfg['hand_floor_ranges'], n)
        need[outside] = 0.
        spans = intervals(~outside)
        rate = cfg['hand_step'] * 30. / self.fps
        for start, end in spans:
            for t in range(start + 1, end):
                need[t] = np.maximum(need[t], need[t - 1] - rate)
            for t in range(end - 2, start - 1, -1):
                need[t] = np.maximum(need[t], need[t + 1] - rate)
        active = need > 1e-4
        if active.any():
            targets = j[:, [20, 21]].copy()
            targets[..., 1] += need
            solved = solve(self.rest, root, quat, targets, active, continuous=True)
            moved, _ = fk(self.rest, root, solved)
            for h in (0, 1):
                locked = self.active[:, (self.kind == 'elbow') & (self.side == h)].any(1)
                for segment in palm_segments or ():
                    if segment['foot'] == h:
                        locked[segment['start']:segment['end']] = True
                shoulder, elbow, wrist = 16 + h, 18 + h, 20 + h
                weight = np.ones(n)
                if locked.any():
                    distance = np.linalg.norm(moved[:, elbow] - j[:, elbow], axis=1)
                    for start, end in spans:
                        radius = int(np.clip(np.ceil(np.pi * distance[start:end].max() / (2 * rate)) - 1, 2,
                                             8 * max(2, round(self.fps * cfg['ramp']))))
                        left, right = max(0, start - radius), min(n, end + radius)
                        weight[start:end] -= taper(locked[left:right], radius)[start-left:end-left]
                if outside.any():
                    shortest = max(2, round(self.fps * cfg['ramp']))
                    weight = np.minimum(weight, edge_ease(~outside, need[:, h], cfg['hand_edge_step'] * 30. / self.fps,
                                                          shortest, 8 * shortest))
                active[:, h] &= weight > 0.
                arm = [shoulder, elbow, wrist]
                upper = self.rest[elbow] - self.rest[shoulder]
                for start, end in intervals(active[:, h]):
                    frames = slice(start, end)
                    q0 = quat[frames, arm].astype(np.float64)
                    q1 = solved[frames, arm].astype(np.float64)
                    quat[frames, arm] = _guard_arm(q0, q1, weight[frames], upper, g[frames, PARENTS[shoulder]],
                                                  j[frames, elbow] - j[frames, shoulder], rate, start > 0, end < n)
        low, _, _ = lowest(quat)
        self.stats['hand_floor_frames'] = int(active.any(1).sum())
        self.stats['hand_floor_residual_max_m'] = float(np.maximum(floor - low, 0.)[~outside].max(initial=0.))
        return bool(active.any())

    def report(self):
        frames = dict(self.upper_counts)
        for (k, s), col in zip(self.layout, self.active.T):
            frames[f'{k}_{"LR"[s] if k != "hip" else "C"}'] = int(col.sum())
        return dict(method='Body floor contacts: root grounding and clearance, ankle / wrist goals',
                    contact_frames=frames, segments=self.segments, automatic_ranges=self.automatic_ranges,
                    root_support_frames=int((self.root_weight >= 1).sum()),
                    **self.stats, **({'pin_segments': self.pin_segments} if hasattr(self, 'pin_segments') else {}))


def _guard_arm(source, solved, weight, upper, shoulder_parent, source_upper, rate, start_ramp, end_ramp):
    """Limit added elbow motion measured in world space, including the edges of the guard interval."""
    from scipy.spatial.transform import Rotation

    same_sign = np.sum(source * solved, axis=-1, keepdims=True) >= 0.
    difference = np.where(same_sign, solved, -solved) - source

    def blend(strength):
        pose = source + strength[:, None, None] * difference
        return pose / np.linalg.norm(pose, axis=-1, keepdims=True)

    def elbow_delta(pose):
        upper_local = Rotation.from_quat(pose[:, 0][:, [1, 2, 3, 0]]).apply(upper)
        return np.einsum('tij,tj->ti', shoulder_parent, upper_local) - source_upper

    def largest_step(delta):
        padded = np.pad(delta, ((int(start_ramp), int(end_ramp)), (0, 0)))
        return np.linalg.norm(np.diff(padded, axis=0), axis=1).max(initial=0.)

    pose = blend(weight)
    delta = elbow_delta(pose)
    if largest_step(delta) <= rate:
        return pose

    # Near extension, a small wrist lift can cause a much larger elbow step. Cap the amplitude ahead of each dip
    # so most of the correction can still reach full strength. Changes in direction also need the final world check.
    distance = np.linalg.norm(delta, axis=1)
    amplitude = distance.copy()
    if start_ramp:
        amplitude[0] = min(amplitude[0], rate)
    if end_ramp:
        amplitude[-1] = min(amplitude[-1], rate)
    for i in range(1, len(amplitude)):
        amplitude[i] = min(amplitude[i], amplitude[i - 1] + rate)
    for i in range(len(amplitude) - 2, -1, -1):
        amplitude[i] = min(amplitude[i], amplitude[i + 1] + rate)
    weight = weight * np.divide(amplitude, distance, out=np.ones_like(distance), where=distance > 1e-12)
    pose = blend(weight)
    if largest_step(elbow_delta(pose)) <= rate:
        return pose

    # Retain the strongest tested pose whose actual elbow trajectory is within the budget.
    low, high = 0., 1.
    accepted = source
    for _ in range(8):
        scale = (high + low) * .5
        pose = blend(scale * weight)
        if largest_step(elbow_delta(pose)) <= rate:
            low, accepted = scale, pose
        else:
            high = scale
    return accepted


def bounded_upper_lift(request, locked, rate):
    """Fit a one-sided lift into the available time between existing locks."""
    ceiling = np.where(locked, 0., .18)
    for i in range(1, len(ceiling)):
        ceiling[i] = min(ceiling[i], ceiling[i - 1] + rate)
    for i in range(len(ceiling) - 2, -1, -1):
        ceiling[i] = min(ceiling[i], ceiling[i + 1] + rate)
    lift = np.minimum(request, ceiling)
    for i in range(1, len(lift)):
        lift[i] = max(lift[i], lift[i - 1] - rate)
    for i in range(len(lift) - 2, -1, -1):
        lift[i] = max(lift[i], lift[i + 1] - rate)
    lift[locked] = 0.
    return lift


def _fk_local(rest, root, local, parents):
    n = len(root)
    g = local.copy()
    j = np.empty((n, len(parents), 3))
    j[:, 0] = root
    for k in range(1, len(parents)):
        p = parents[k]
        j[:, k] = j[:, p] + np.einsum('tij,j->ti', g[:, p], rest[k] - rest[p])
        g[:, k] = g[:, p] @ local[:, k]
    return j, g
