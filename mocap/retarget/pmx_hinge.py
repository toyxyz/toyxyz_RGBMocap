"""Match a PMX knee hinge while retaining the captured ankle target."""
import numpy as np


def hinge_chain(upper, lower, thigh, shin, axis, limits, align):
    # In the thigh frame, solve |u + R(axis,theta)v|^2 = |ankle-hip|^2.
    # Preserve the captured thigh twist with a minimum swing, even at extension.
    axis = np.asarray(axis, float)
    fixed = axis * (axis @ shin)
    radial = shin - fixed
    tangent = np.cross(axis, shin)
    a, b = thigh @ radial, thigh @ tangent
    amplitude = np.hypot(a, b)
    if amplitude < 1.e-10:
        return upper, lower
    goal = upper @ thigh + lower @ shin
    cosine = ((goal * goal).sum(1) - thigh @ thigh - shin @ shin - 2*(thigh @ fixed)) / (2*amplitude)
    lo, hi = limits
    sign = 1 if hi >= -lo else -1
    theta = np.clip(np.arctan2(b, a) + sign * np.arccos(np.clip(cosine, -1, 1)), lo, hi)
    x, y, z = axis
    skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    turn = (np.eye(3) + np.sin(theta)[:,None,None]*skew +
            (1 - np.cos(theta))[:,None,None]*(skew @ skew))
    candidate = upper @ (thigh + turn @ shin)[...,None]
    swing = np.stack([align(a, b) if min(np.linalg.norm(a), np.linalg.norm(b)) > 1.e-7 else np.eye(3)
                      for a, b in zip(candidate[...,0], goal)])
    upper = swing @ upper
    return upper, upper @ turn
