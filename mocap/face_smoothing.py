"""Deterministic One Euro filtering shared by face playback and export."""
import math

import numpy as np


# How far apart an open eye's lids stand, in the units of the tracked offsets,
# and how far a head may turn (degrees) before its far eye reads open by mistake.
EYE_OPENING = .1
HEAD_TURN = 16.


def _alpha(cutoff, dt):
    return 1 / (1 + 1 / (2 * math.pi * np.asarray(cutoff) * dt))


class _AdaptiveFilter:
    def __init__(self, min_cutoff, beta, max_cutoff, vector):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.max_cutoff = max_cutoff
        self.vector = vector
        self.raw = self.value = self.derivative = None

    def update(self, value, dt):
        sample = np.asarray(value, dtype=np.float64)
        if self.raw is not None and dt == 0 and self.raw.shape == sample.shape:
            return self.value.astype(np.float32)
        if self.raw is None or not 0 < dt <= .25 or self.raw.shape != sample.shape:
            self.raw = sample.copy()
            self.value = sample.copy()
            self.derivative = np.zeros_like(sample)
            return self.value.astype(np.float32)

        derivative = (sample - self.raw) / dt
        self.derivative += _alpha(1., dt) * (derivative - self.derivative)
        speed = (np.linalg.norm(self.derivative, axis=-1, keepdims=True)
                 if self.vector else np.abs(self.derivative))
        cutoff = np.minimum(self.max_cutoff, self.min_cutoff + self.beta * speed)
        self.value += _alpha(cutoff, dt) * (sample - self.value)
        self.raw = sample.copy()
        return self.value.astype(np.float32)


def expression_profile(name):
    if name.startswith(('eyeBlink', 'eyeLook')):
        return 9., 3.2, 32.
    if name.startswith('jaw') or (name.startswith('mouth') and
            not name.startswith(('mouthSmile', 'mouthFrown', 'mouthDimple'))):
        return 4.5, 1.8, 24.
    return 2.4, .9, 16.


def smooth_valid(values, valid, fps, profiles, *, vector=False, cancelled=None):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid face capture frame rate.')
    minimum, beta, maximum = np.asarray(profiles).T
    if vector:
        minimum, beta, maximum = minimum[:, None], beta[:, None], maximum[:, None]
    smoothing = _AdaptiveFilter(min_cutoff=minimum, beta=beta, max_cutoff=maximum,
                               vector=vector)
    filtered = values.copy()
    previous = None
    for count, index in enumerate(np.flatnonzero(valid)):
        if count % 64 == 0 and cancelled is not None and cancelled():
            raise InterruptedError('Face smoothing cancelled.')
        if not np.isfinite(values[index]).all():
            raise ValueError('Face tracking contains non-finite samples.')
        elapsed = 0. if previous is None else (index - previous) / fps
        filtered[index] = smoothing.update(values[index], elapsed)
        previous = index
    return filtered


def smooth_face_values(values, valid, fps, channels, *, steady_blinks=False, offsets=None,
                       turns=None, cancelled=None):
    smooth = smooth_valid(values, valid, fps, [expression_profile(n) for n in channels],
                          cancelled=cancelled)
    return steady_eyes(smooth, valid, fps, list(channels), offsets, turns) if steady_blinks else smooth


def steady_eyes(values, valid, fps, channels, offsets=None, turns=None):
    """Steady Blinks: both eyes blink by the less closed eye, above its resting level over the surrounding second.

    MediaPipe raises eyeBlink while the gaze is lowered and often reads one eye
    closed for long stretches. Real blinks close both eyes briefly.
    With the tracked offsets and head turns, an eye that winks closes alone.
    """
    from scipy.ndimage import percentile_filter
    index = np.flatnonzero(valid)
    if not len(index):
        return values
    eyes = [channels.index('eyeBlinkLeft'), channels.index('eyeBlinkRight')]
    blink = values[index][:, eyes].min(1)
    rest = percentile_filter(blink, 20, size=2*round(fps)+1, mode='nearest')
    out = values.copy()
    out[index[:, None], eyes] = np.clip((blink-rest)/np.maximum(1.-rest, .1), 0., 1.)[:, None]
    if offsets is not None and turns is not None:
        out[index[:, None], eyes] = np.maximum(out[index][:, eyes],
                                               winks(values[index][:, eyes], offsets[index], turns[index], fps))
    return out


def winks(blinks, offsets, turns, fps):
    """(N, 2): how much each eye winks, left first, 0 to 1.

    MediaPipe reads a wink half closed, and the open eye partly closed too. So
    the tracked lids and eyeBlink must both say that the same eye is more
    closed, for a fifth of a second: in a blink one eye can be earlier than the
    other. When the head is turned, the far eye can read open while it is shut.
    """
    from scipy.ndimage import binary_opening, find_objects, label
    from .face_data import EYELIDS

    upper, lower = EYELIDS
    lids = (offsets[:, lower, 1]-offsets[:, upper, 1]).mean(2)
    closed = (lids-np.percentile(lids, 30, axis=0))/EYE_OPENING  # against this eye's usual opening
    more = np.minimum(closed-closed[:, ::-1], 1.5*(blinks-blinks[:, ::-1]))
    clear = binary_opening((more > .2) & (closed > .4), np.ones((max(2, round(.2*fps)), 1)))
    apart = (more > .08) & (closed > .3)
    wink = np.zeros_like(more)
    for eye in (0, 1):
        for stretch, in find_objects(label(apart[:, eye])[0]):
            if clear[stretch, eye].any() and np.median(np.abs(turns[stretch])) < HEAD_TURN:
                wink[stretch, eye] = np.clip((more[stretch, eye]-.08)/.1, 0., 1.)
    return wink


def smooth_face_offsets(offsets, valid, fps, *, cancelled=None):
    from .face_data import CONTOURS, POINTS

    eyes = set(CONTOURS[0]) | set(CONTOURS[1])
    lips = set(CONTOURS[4]) | set(CONTOURS[5])
    profiles = [expression_profile('eyeBlink' if n in eyes else 'mouth' if n in lips
                                   else 'landmark') for n in POINTS]
    return smooth_valid(offsets, valid, fps, profiles, vector=True, cancelled=cancelled)


def prepare_archive(root, cancelled=None):
    from .face_data import FaceArchive

    archive = FaceArchive(root)
    from .face_neutral import neutral_frames, relative_values
    archive.neutral_frames = neutral_frames(archive)
    fps = float(archive.info['fps'])
    for slot, valid in enumerate(archive.valid):
        if cancelled is not None and cancelled():
            raise InterruptedError('Face smoothing cancelled.')
        archive.values[slot] = smooth_face_values(archive.values[slot], valid, fps, archive.channels,
                                                  steady_blinks=archive.options['steady_blinks'],
                                                  offsets=archive.offsets[slot], turns=archive.turns_of(slot),
                                                  cancelled=cancelled)
        archive.offsets[slot] = smooth_face_offsets(archive.offsets[slot], valid, fps,
                                                    cancelled=cancelled)
        frame = archive.neutral_frames.get(archive.ids[slot])
        if frame is not None:
            archive.values[slot] = relative_values(archive.values[slot], frame)
            archive.offsets[slot] -= archive.offsets[slot, frame].copy()
    archive.values.setflags(write=False)
    archive.offsets.setflags(write=False)
    return archive
