"""Fit a rigid rod to its image outline and the selected person's grip."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

from .object_tracking_worker import mask_at, read_masks, rod_outline
from .object_camera_motion import project_scene_points


def project(points, intrinsic):
    pixels = points @ intrinsic.T
    with np.errstate(divide='ignore', invalid='ignore'):
        return pixels[..., :2] / pixels[..., 2:]


def runs(flags):
    return np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)


def grip_observations(track, folder, hands, intrinsic, camera, image_size):
    """Use the raw rod's direction to label both ends of the SAM outline."""
    packed, height, width = read_masks(folder)
    count = len(track['valid'])
    if len(packed) != count:
        raise ValueError('The rod masks and motion have different frame counts.')
    raw_rotation = Rotation.from_quat(track['rotation'])
    raw_axis = raw_rotation.apply([0., 1., 0.])
    span = raw_axis * (track['size'][1]/2)
    ends = np.stack((track['position']-span, track['position']+span), axis=1)
    matrices = np.broadcast_to(camera, (count,4,4))
    raw_pixels = project(project_scene_points(ends, matrices), intrinsic)
    observed = np.full_like(raw_pixels, np.nan)
    for index in np.flatnonzero(track['valid']):
        outline = rod_outline(mask_at(packed, height, width, index))
        if outline is None:
            continue
        pixels = outline[0] * np.asarray(image_size) / [width, height]
        if (pixels[1]-pixels[0]) @ (raw_pixels[index,1]-raw_pixels[index,0]) < 0:
            pixels = pixels[::-1]
        observed[index] = pixels
    camera_hands = project_scene_points(hands, matrices)
    pixels = project(camera_hands, intrinsic)
    span_px = observed[:, 1]-observed[:, 0]
    rel = pixels-observed[:, :1]
    fraction = np.sum(rel*span_px[:, None], axis=2)/np.maximum(1., np.sum(span_px**2, axis=1)[:, None])
    gap = np.linalg.norm(rel-np.clip(fraction, 0., 1.)[..., None]*span_px[:, None], axis=2)
    known = np.isfinite(gap) & (camera_hands[...,2] > .1)
    return observed, camera_hands, fraction, gap, known


def suggest_grips(observations, fps, image_size):
    _, _, fraction, gap, known = observations
    limit = .023 * np.hypot(*image_size)
    eligible = known & (gap < limit) & (fraction > -.08) & (fraction < 1.08)
    # A momentary overlap in the image can happen as the rod passes a hand.
    travel = np.abs(np.diff(fraction, axis=0, prepend=fraction[:1]))*fps
    relative_motion = np.nan_to_num(travel, nan=0., posinf=0.) * .035
    costs = np.c_[np.zeros(len(gap)), np.where(eligible, gap/(limit*.46) - 1.85 + relative_motion, 1e5)]
    transition = np.array([[0., 1.6, 1.6], [1.6, 0., 3.3], [1.6, 3.3, 0.]])
    duration = 30./fps
    parents = np.zeros(costs.shape, dtype=np.intp)
    score = costs[0]*duration
    for frame in range(1, len(costs)):
        options = score[:, None] + transition
        parents[frame] = options.argmin(axis=0)
        score = options[parents[frame], np.arange(3)] + costs[frame]*duration
    labels = np.zeros(len(costs), dtype=np.intp)
    labels[-1] = score.argmin()
    for frame in range(len(costs)-1, 0, -1):
        labels[frame-1] = parents[frame, labels[frame]]
    minimum = max(2, round(.10*fps))
    return [[(int(a), int(b)) for a, b in runs(labels == side) if b-a >= minimum] for side in (1, 2)]


def fit_grips(track, observations, ranges, intrinsic, camera, fps):
    """Return a derived track. Frames outside the hand intervals retain the raw pose."""
    observed, hands, fraction, gap, known = observations
    active = np.zeros(known.shape, dtype=bool)
    for side, intervals in enumerate(ranges):
        for begin, end in intervals:
            active[max(0, begin):min(len(active), end), side] = True
    active &= known
    if not active.any():
        return track
    priority = np.where(active, gap, np.inf)
    for side in (0, 1):
        priority[:,side] = median_filter(priority[:,side], size=3, mode='nearest')
    choice = np.where(active, priority, np.inf).argmin(axis=1)
    choice = np.where(active[np.arange(len(active)), choice], choice, active.argmax(axis=1))
    position, rotation = track['position'].copy(), track['rotation'].copy()
    base_rotation = Rotation.from_quat(track['rotation'])
    world_axis = base_rotation.apply([0., 1., 0.])
    matrices = np.broadcast_to(camera, (len(known),4,4))
    rotations = matrices[:,:3,:3]
    raw_axis = np.einsum('fij,fj->fi', rotations, world_axis)
    inv_k = np.linalg.inv(intrinsic)
    length = track['size'][1]
    candidates = np.linspace(-np.deg2rad(78), np.deg2rad(78), 65)
    for hand in (0, 1):
        for start, end in runs(active[:,hand] & (choice == hand)):
            section = slice(start, end)
            # The rod can slide in the grip. Filter short variations within each hold.
            u = np.clip(median_filter(fraction[section,hand], size=3, mode='nearest'), .02, .98)
            pixels = observed[section]
            rays = np.concatenate((pixels, np.ones((*pixels.shape[:2],1))), axis=2) @ inv_k.T
            contact_ray = rays[:,0] + u[:,None]*(rays[:,1]-rays[:,0])
            estimated_grip = contact_ray * hands[section,hand,2:3]
            grip = .8*estimated_grip + .2*hands[section,hand]
            tangent = rays[:,1]-rays[:,0]
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            normal = contact_ray - np.sum(contact_ray*tangent, axis=1)[:,None]*tangent
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)

            directions = np.cos(candidates)[None,:,None]*tangent[:,None] + np.sin(candidates)[None,:,None]*normal[:,None]
            along = np.stack((-u, 1-u), axis=1)*length
            endpoints = grip[:,None,None] + along[:,None,:,None]*directions[:,:,None]
            differences = project(endpoints, intrinsic) - pixels[:,None]
            error = np.sum(differences**2, axis=(2,3))
            # The uncorrected depth tilt breaks the two-way monocular ambiguity.
            error += 24.**2*(1.-np.sum(directions*raw_axis[section,None], axis=2))
            angle = candidates[error.argmin(axis=1)]
            angle = gaussian_filter1d(angle, max(.5,.040*fps), mode='nearest')
            direction = np.cos(angle[:,None])*tangent + np.sin(angle[:,None])*normal
            center = grip + ((.5-u)*length)[:,None]*direction

            # Ramp only from/to a free frame. Never modify the neighboring flight.
            fade = max(1, round(.15*fps))
            edge = np.ones(end-start)
            if start and not active[start-1].any():
                edge = np.minimum(edge, np.arange(end-start)/fade)
            if end < len(active) and not active[end].any():
                edge = np.minimum(edge, np.arange(end-start-1,-1,-1)/fade)
            weight = edge**2*(3.-2.*edge)
            center = np.einsum('fi,fij->fj', center-matrices[section,:3,3], rotations[section])
            target_axis = np.einsum('fi,fij->fj', direction, rotations[section])
            cross = np.cross(world_axis[section], target_axis)
            magnitude = np.linalg.norm(cross, axis=1)
            angle = np.arctan2(magnitude, np.sum(world_axis[section]*target_axis, axis=1))
            delta = cross * (weight*angle/np.maximum(magnitude, 1e-8))[:,None]
            fitted = np.flatnonzero(weight > 0)
            if not fitted.size:
                continue
            indices = start+fitted
            position[indices] += weight[fitted,None]*(center[fitted]-position[indices])
            rotation[indices] = (Rotation.from_rotvec(delta[fitted])*base_rotation[indices]).as_quat()
    return dict(track, position=position, rotation=rotation)
