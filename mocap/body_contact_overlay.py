"""Read-only, sparse viewport markers from applied Body Contact segments."""
from bisect import bisect_right
from math import isfinite

import numpy as np

from .foot_contacts import BODY_TRACKS

LABELS={(kind,side):label for kind,side,label in BODY_TRACKS}


def track_from_report(report):
    body = report.get('body_contacts')
    if not isinstance(body, dict) or report.get('mode', 'flat') != 'flat':
        return None
    floor = report.get('floor')
    frames = report.get('frames')
    segments = body.get('segments')
    if (not isinstance(floor, (int, float)) or not isfinite(floor) or
            type(frames) is not int or not isinstance(segments, list)):
        return None

    groups = {}
    for segment in segments:
        try:
            start, end = segment['start'], segment['end']
            kind, side = segment['kind'], segment['side']
            point = np.asarray(segment['anchor'], dtype=np.float64)
            if (type(start) is not int or type(end) is not int or not 0 <= start < end <= frames
                    or not isinstance(kind, str) or side not in (0, 1)
                    or point.shape != (3,) or not np.isfinite(point).all()):
                continue
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        groups.setdefault((kind, side), []).append((start, end, point))

    tracks = []
    for region, intervals in groups.items():
        intervals.sort(key=lambda interval: interval[0])
        tracks.append((LABELS.get(region), [interval[0] for interval in intervals], intervals))
    return (float(floor), tracks) if tracks else None


def active_points(track, frame):
    floor, tracks = track
    for label, starts, intervals in tracks:
        index = bisect_right(starts, frame) - 1
        if index >= 0 and frame < intervals[index][1]:
            yield intervals[index][2], floor, label
