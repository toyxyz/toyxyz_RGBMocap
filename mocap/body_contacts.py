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
              tolerance=1.)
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


def finish(plan, root, quat, report, *, sample_body=None):
    """Finish elbow goals and upper-body clearance after the existing palm solver."""
    hands = report['hand_lock'].get('segments', ())
    arms = plan.arm_goals(root, quat, hands, report['floor'])
    locks = (*report.get('segments', ()), *hands)
    plan.apply_upper_clearance(root, quat, report['floor'], locks, sample_body)
    if plan.stats.get('upper_lift_frames', 0):
        report['max_root_y_offset_m'] = float(np.abs(root[:, 1] - plan.source_root[:, 1]).max())
    report['body_contacts'] = plan.report()
    return arms


def intervals(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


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

    def report(self):
        frames = dict(self.upper_counts)
        for (k, s), col in zip(self.layout, self.active.T):
            frames[f'{k}_{"LR"[s] if k != "hip" else "C"}'] = int(col.sum())
        return dict(method='Body floor contacts: root grounding and clearance, ankle / wrist goals',
                    contact_frames=frames, segments=self.segments, automatic_ranges=self.automatic_ranges,
                    root_support_frames=int((self.root_weight >= 1).sum()),
                    **self.stats)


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
