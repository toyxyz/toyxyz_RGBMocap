"""macOS only: measure the lens for ExMR's SimpleVO from how the background moves.

A rotating camera maps the background between frames by H = K R K^-1, so the focal length
whose K^-1 H K is closest to a rotation is the lens. Returns the full-frame equivalent in mm
for SimpleVO's f_mm, or None when the camera barely turns and the lens cannot be told.
"""
import numpy as np

FULL_FRAME_DIAGONAL = float(np.hypot(24, 36))
STEP, SIDE, MIN_TURN = 4, 960, 30.  # below 30° of summed turn the lens is poorly determined


def measure(video_path):
    import cv2
    capture = cv2.VideoCapture(str(video_path))
    frames, index = [], 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if index % STEP == 0:
                scale = min(1., SIDE / max(image.shape[:2]))
                frames.append(cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
            index += 1
    finally:
        capture.release()
    if len(frames) < 3:
        return None
    height, width = frames[0].shape
    homographies = []
    for before, after in zip(frames, frames[1:]):
        points = cv2.goodFeaturesToTrack(before, 800, .01, 8)
        if points is None:
            continue
        moved, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(21, 21), maxLevel=4)
        found = found.ravel() == 1
        if found.sum() < 50:
            continue
        H, inliers = cv2.findHomography(points[found], moved[found], cv2.RANSAC, 1.5)
        if H is not None and inliers.sum() >= 50:
            homographies.append(H)
    if len(homographies) < 2:
        return None
    diagonal = float(np.hypot(width, height))
    focals = diagonal * np.geomspace(.25, 3., 120)
    def rotations(focal):
        K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])
        for H in homographies:
            R = np.linalg.solve(K, H @ K)
            yield R / np.cbrt(np.linalg.det(R))
    costs = [np.mean([np.linalg.norm(R.T @ R - np.eye(3)) for R in rotations(f)]) for f in focals]
    best = int(np.argmin(costs))
    if best in (0, len(focals) - 1):
        return None
    turn = sum(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))) for R in rotations(focals[best]))
    return FULL_FRAME_DIAGONAL * focals[best] / diagonal if turn >= MIN_TURN else None
