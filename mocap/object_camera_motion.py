"""Calibrate saved monocular camera displacement against static background."""

import cv2
import numpy as np


def project_scene_points(points, camera):
    return np.einsum('fij,f...j->f...i', camera[:, :3, :3], points) + camera[:, None, :3, 3]


def background_mask(mask, body, k):
    height, width = mask.shape
    background = 1-cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    valid = np.isfinite(body).all(axis=1) & (body[:, 2] > .1)
    if valid.any():
        projected = body[valid] @ k.T
        pixels = projected[:, :2]/projected[:, 2:]
        margin = .08*max(height, width)
        x0, y0 = np.clip(np.floor(pixels.min(axis=0)-margin), 0, [width,height]).astype(int)
        x1, y1 = np.clip(np.ceil(pixels.max(axis=0)+margin), 0, [width,height]).astype(int)
        background[y0:y1, x0:x1] = 0
    return background


def static_matches(source, target, source_mask, target_mask, body, target_body, k):
    source = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    target = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    features = cv2.goodFeaturesToTrack(source, 192, .015, 8,
                                      mask=background_mask(source_mask, body, k))
    if features is None or len(features) < 12:
        return None
    options = dict(winSize=(21, 21), maxLevel=3)
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(source, target, features, None, **options)
    if moved is None:
        return None
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(target, source, moved, None, **options)
    if returned is None:
        return None
    first, last = features[:,0], moved[:,0]
    good = forward.ravel().astype(bool) & backward.ravel().astype(bool)
    good &= np.linalg.norm(returned[:,0]-first, axis=1) < .85
    h, w = source_mask.shape
    good &= np.isfinite(last).all(axis=1) & ((last >= 2) & (last < [w-2,h-2])).all(axis=1)
    x, y = np.rint(last[good]).astype(int).T
    good[good] &= background_mask(target_mask, target_body, k)[y,x].astype(bool)
    return (first[good], last[good]) if good.sum() >= 12 else None


def camera_scale_sample(matches, depths, first, last, displacement, k):
    """Image-space evidence for a common scale in the saved displacement basis."""
    a, b = matches
    good = np.isfinite(depths) & (depths > .03)
    if good.sum() < 12:
        return None
    a, b, depths = a[good], b[good], depths[good]
    k_inv = np.linalg.inv(k)
    native = (np.c_[a, np.ones(len(a))] @ k_inv.T) * depths[:,None]
    world = native @ first[:3,:3].T + first[:3,3]
    target_rotation = last[:3,:3]
    rotated = (world-last[:3,3]) @ target_rotation
    translation = displacement @ target_rotation
    if np.linalg.norm(translation) < 1.e-5:
        return None
    target_ray = np.c_[b, np.ones(len(b))] @ k_inv.T
    rhs = rotated[:,:2]-rotated[:,2:]*target_ray[:,:2]
    axis = translation[:2]-translation[2]*target_ray[:,:2]
    denom = np.sum(axis**2, axis=1)
    usable = denom > (1.e-4*np.linalg.norm(translation))**2
    ratios = np.sum(rhs[usable]*axis[usable], axis=1)/denom[usable]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0.)]
    if len(ratios) < 12:
        return None
    return rotated, translation, b, float(np.median(ratios))


def displacement_scale(samples, k):
    if not samples:
        raise ValueError('Could not calibrate the moving camera from static background. Use a clip with visible background and parallax.')
    center = np.median([sample[3] for sample in samples])
    factors = np.r_[0., np.geomspace(center*.35, center*2.6, 45)]

    def errors(factor, rows):
        scores = []
        for rotated, shift, pixels, _ in rows:
            projected = (rotated-shift*factor) @ k.T
            positive = projected[:,2] > .03
            pixel_error = np.full(len(projected), 10.)
            pixel_error[positive] = np.linalg.norm(projected[positive,:2]/projected[positive,2:] - pixels[positive], axis=1)
            scores.append(np.mean(np.minimum(pixel_error, 10.)))
        return float(np.median(scores))

    train = samples[::2] if len(samples) >= 6 else samples
    check = samples[1::2] if len(samples) >= 6 else samples
    best = float(factors[np.argmin([errors(scale, train) for scale in factors])])
    before, after = errors(0., check), errors(best, check)
    if before < .9 and before-after < .3:
        return 0., before, before
    if not best or before-after < max(.25, .10*before):
        raise ValueError('Moving-camera scale did not improve background alignment. The 3D object track was not saved.')
    return best, before, after


def stabilize_rigid_depth(position, valid, camera_to_world, masks, reference, fps):
    """Use apparent size as a depth prior for whole, compact silhouettes."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    area = np.zeros(len(valid))
    fill = np.zeros(len(valid))
    visible = np.zeros(len(valid), dtype=bool)
    for frame, mask in masks:
        y, x = np.nonzero(mask)
        if len(x) < 12:
            continue
        area[frame] = len(x)
        fill[frame] = len(x)/((np.ptp(x)+1)*(np.ptp(y)+1))
        visible[frame] = (x.min()>1 and y.min()>1 and x.max()<mask.shape[1]-2 and y.max()<mask.shape[0]-2)
    if not visible[reference] or fill[reference] < .45:
        return
    rotations, centers = camera_to_world[:,:3,:3], camera_to_world[:,:3,3]
    rays = position-centers
    z = np.sum(rays*rotations[:,:,2], axis=1)
    usable = valid & visible & (fill > .65*fill[reference]) & (z > .1)
    if z[reference] <= .1:
        return
    for start, end in np.flatnonzero(np.diff(np.r_[False, usable, False])).reshape(-1,2):
        if end-start < 3:
            continue
        section = slice(start,end)
        observed = median_filter(area[section], size=3, mode='nearest')
        prior = z[reference]*np.sqrt(area[reference]/observed)
        candidate = gaussian_filter1d(.16*z[section] + .84*prior, max(.5,fps/30), mode='nearest')
        # Fade at missing silhouette boundaries, where the size prior is ambiguous.
        edge = np.ones(end-start)
        fade = max(1, round(.13*fps))
        if start:
            edge = np.minimum(edge, np.arange(1,end-start+1)/(fade+1))
        if end < len(valid):
            edge = np.minimum(edge, np.arange(end-start,0,-1)/(fade+1))
        depth = z[section] + edge*(candidate-z[section])
        position[section] = centers[section] + rays[section]*(depth/z[section])[:,None]
