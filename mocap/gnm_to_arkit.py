"""Google GNM's reading of a face -> the 52 ARKit values.

arkit() takes what GNM's mesh regressor (GMR v4.0, head) gives: expression (N, 383), identity (N, 253) and rotations (N, 4, 3, 3) of
neck, head, left eye and right eye. It returns (N, 52), 0 to 1, in the order of CHANNELS. Left and right are the person's own.
shots (N,) is the camera shot of each frame of a clip; without it every row is a picture of its own.

How it works. Google ships 68 OpenXR sliders as shapes on GNM's own head mesh. Each ARKit value is one of those shapes, or a sum of
them. solve() finds the values between 0 and 1 whose shapes together come closest to the expression that was read (bounded least
squares over the skin of the face and the lower teeth). A small price on every value keeps a resting face at zero.
What that solve cannot tell apart is measured on the mesh: how shut each eye is (the gap between the lids over the iris, against the
same person's gap at rest), the gap between the lips, the jaw (how far the lower teeth have dropped), the tongue. The gaze comes from the eye joints,
the same for both eyes: GNM does not see crossed eyes (a man looking at his own nose reads as looking ahead), and what it does read
between the two, up to 12 degrees apart on eyes that look at one point, is error that would leave a character wall-eyed.

Brows need the identity too. GNM reads a frown partly as a person whose brows sit low, so the expression alone comes out weak. In a
clip the person is known (the median of their identities), and all that a frame's identity differs from theirs around brows and eyes
goes back into the expression. In a single picture nobody can tell the two apart, and half of the brows' height above the eyes goes
back. A shot in which GNM sees somebody quite different from the rest of the clip (another person after a cut, or the same one through
a wet window) is read like pictures.

gnm_to_arkit.npz holds small tables worked out from Google's own head files by tools/build_gnm_tables.py.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .face_data import CHANNELS

# Degrees an eye has turned at value 1, and the pitch GNM reads for eyes that look straight ahead.
EYE_UP, EYE_DOWN, EYE_SIDE, EYE_LEVEL = 16., 17., 20., -8.
# eyeLookDown lowers the lids of an ARKit face by about this share by itself.
LOOK_DOWN_LIDS = .45
# The solve reads some values low and some high; set by eye on photographs.
GAIN = {'mouthSmile': 1.4, 'mouthPucker': 1.15, 'mouthUpperUp': 1.5, 'mouthLowerDown': .8, 'mouthShrugLower': 1.6,
        'mouthRollLower': 1.4, 'mouthFrown': 1.4, 'mouthLeft': 1.4, 'mouthRight': 1.4}
GAIN_PICTURE = {'browDown': 3., 'browInnerUp': 1., 'browOuterUp': .75}
GAIN_CLIP = {'browDown': 1.1, 'browInnerUp': 1., 'browOuterUp': .7}
# The lower teeth drop this far, as a share of the full jaw slider, before a gap shows between them and the upper teeth.
JAW_REST, JAW_RANGE = .10, .65
# The gap between the lips as a share of the mouth's width. A shut mouth reads between these two, each person their own: in a clip it is
# what their most closed frames read. The jaw opens it by LIPS_JAW; the rest is the lips. From LIPS_APART on, a character's sealed lips
# need PARTED to be seen apart, and at LIPS_WIDE, a smile that shows all the upper teeth, they need WIDE.
LIPS_SHUT, LIPS_JAW, LIPS_APART, LIPS_WIDE = (.01, .05), .41, .06, .16
PARTED = {'mouthUpperUp': .25, 'mouthLowerDown': .3, 'jawOpen': .06}
WIDE = {'mouthUpperUp': 1., 'mouthLowerDown': .6, 'jawOpen': .12}
# Lips pressed together make the mouth narrow, as a kiss does, but their red gets lower instead of higher (as a share of its height at
# rest). From the first of these down a pucker is pressed lips, from the second up it is a kiss.
RED_PRESSED, RED_KISS = -.15, 0.
# Identities further apart than this are two people to GNM. The shots of one actor in one scene stand 10 to 40 apart.
STRANGER = 60.


@lru_cache(maxsize=1)
def tables():
    with np.load(Path(__file__).with_name('gnm_to_arkit.npz'), allow_pickle=False) as data:
        return {name: data[name].astype(np.float64) if data[name].dtype.kind == 'f' else data[name] for name in data.files}


def box_solve(matrix, target, sweeps=400, tolerance=1e-5):
    """min over 0 <= x <= 1 of x'Mx/2 - t'x for every row t of target, one value at a time."""
    x = np.zeros_like(target)
    slope = -target.copy()                                  # gradient at x
    for _ in range(sweeps):
        moved = 0.
        for i in range(target.shape[1]):
            step = np.clip(x[:, i]-slope[:, i]/matrix[i, i], 0., 1.)-x[:, i]
            x[:, i] += step
            slope += step[:, None]*matrix[i]
            moved = max(moved, float(np.abs(step).max()))
        if moved < tolerance:
            break
    return x


def gaze(rotations):
    """(N, 2, 2): yaw and pitch in degrees of the left and the right eye; yaw + is to the person's own left, pitch + is up."""
    ahead = np.asarray(rotations, np.float64)[:, 2:4, :, 2]
    return np.degrees(np.stack((np.arctan2(ahead[..., 0], ahead[..., 2]), np.arcsin(np.clip(ahead[..., 1], -1., 1.))), -1))


def person_of(identity, shots):
    """The person of a clip, and which frames show them as GNM knows them."""
    shots = np.asarray(shots)
    own = {shot: np.median(identity[shots == shot], axis=0) for shot in np.unique(shots)}
    person = np.median(identity, axis=0)
    for _ in range(3):
        near = [shot for shot, one in own.items() if np.linalg.norm(one-person) <= STRANGER]
        known = np.isin(shots, near or [max(own, key=lambda shot: np.count_nonzero(shots == shot))])
        person = np.median(identity[known], axis=0)
    return person, known


def lids(expression, identity):
    """(N, 2): 0 is the person's own eye at rest, 1 is shut, below 0 is wide."""
    t = tables()
    return -(expression @ t['lid_expression'].T)/(t['lid_rest']+identity @ t['lid_identity'].T)


def solve(expression, down, given_back):
    """{name: (N,)}: the mouth, brow and cheek values, and 'drop', how far the lower teeth have dropped (1 is the full jaw slider).
    down is each eye's lowered gaze, 0 to 1, whose lids are not a squint. given_back is what the identity holds of the expression."""
    t = tables()
    names = [str(name) for name in t['solved']]
    jaw, rest = names.index('jawOpen'), [i for i, name in enumerate(names) if name != 'jawOpen']
    drop = np.clip(expression @ t['jaw_drop'], 0., 1.2)
    target = expression @ t['expression'].T-down @ t['look_down'].T+given_back-t['price']-drop[:, None]*t['matrix'][jaw]
    values = box_solve(t['matrix'][np.ix_(rest, rest)], target[:, rest])
    return {**{names[i]: column for i, column in zip(rest, values.T)}, 'drop': drop}


def arkit(expression, identity, rotations, shots=None):
    expression = np.atleast_2d(np.asarray(expression, np.float64))
    identity = np.atleast_2d(np.asarray(identity, np.float64))
    rotations = np.asarray(rotations, np.float64).reshape(-1, 4, 3, 3)
    t = tables()
    out = np.zeros((len(expression), 52))
    at = {name: i for i, name in enumerate(CHANNELS)}

    person, known = (None, np.zeros(len(out), bool)) if shots is None else person_of(identity, shots)
    shut = lids(expression, identity)
    look = gaze(rotations).mean(1, keepdims=True)
    pitch, yaw = look[..., 1]-EYE_LEVEL, look[..., 0]
    out[:, [at['eyeLookUpLeft'], at['eyeLookUpRight']]] = pitch/EYE_UP
    out[:, [at['eyeLookDownLeft'], at['eyeLookDownRight']]] = -pitch/EYE_DOWN
    out[:, [at['eyeLookOutLeft'], at['eyeLookInRight']]] = yaw/EYE_SIDE
    out[:, [at['eyeLookInLeft'], at['eyeLookOutRight']]] = -yaw/EYE_SIDE

    given_back = .5*identity @ t['identity_picture'].T
    if known.any():
        given_back[known] = (identity[known]-person) @ t['identity_clip'].T
    solved = solve(expression, np.clip(-pitch/30., 0., 1.).repeat(2, axis=1), given_back)
    drop = solved.pop('drop')
    for name, column in solved.items():
        plain = name if name in ('mouthLeft', 'mouthRight') else name.removesuffix('Left').removesuffix('Right')
        out[:, at[name]] = column*(np.where(known, GAIN_CLIP[plain], GAIN_PICTURE[plain]) if plain in GAIN_CLIP else GAIN.get(plain, 1.))
    jaw = np.clip((drop-JAW_REST)/JAW_RANGE, 0., 1.)
    pucker = np.maximum(out[:, at['mouthPucker']], 0.)
    pressed = .75*pucker*np.clip((RED_KISS-expression @ t['red_expression'])/(RED_KISS-RED_PRESSED), 0., 1.)
    out[:, at['mouthPucker']] = pucker-pressed
    firm = pressed*np.clip((pucker-.4)/.3, 0., 1.)                          # a little of it is only how a face rests
    out[:, [at['mouthPressLeft'], at['mouthPressRight']]] += firm[:, None]
    out[:, at['cheekPuff']] += .35*firm                                     # the pucker held a part of the cheeks' volume
    # A smile with the teeth together shows the upper ones; a lowered lip on top of it would leave the mouth hanging open.
    sides = lambda name: [at[name+'Left'], at[name+'Right']]
    together = np.clip(1.-jaw/.4, 0., 1.)[:, None]
    out[:, sides('mouthLowerDown')] *= 1.-.6*np.clip(out[:, sides('mouthSmile')]/.6, 0., 1.)*together
    kiss = np.clip((pucker[:, None]-.3)/.3, 0., 1.)*together                # lips that push out, or press together, touch
    out[:, sides('mouthLowerDown')] *= 1.-.8*kiss
    gap = t['lip_rest']+expression @ t['lip_expression']
    closed = np.full(len(gap), LIPS_SHUT[1])
    if known.any():
        closed[known] = np.clip(np.percentile(gap[known], 10), *LIPS_SHUT)
    apart = gap-closed-LIPS_JAW*np.clip(drop, 0., 1.)
    parted = np.clip(2.*apart/LIPS_APART-1., 0., 1.)*(1.-kiss[:, 0])
    wide = np.clip((apart-LIPS_APART)/(LIPS_WIDE-LIPS_APART), 0., 1.)*together[:, 0]         # a dropped jaw opens the mouth by itself
    least = {name: parted*(PARTED[name]+wide*(WIDE[name]-PARTED[name])) for name in PARTED}
    for name in ('mouthUpperUp', 'mouthLowerDown'):
        out[:, sides(name)] = np.maximum(out[:, sides(name)], least[name][:, None])
    jaw = np.maximum(jaw, least['jawOpen'])
    out[:, sides('mouthFrown')] *= 1.-.8*np.clip(pucker[:, None]-.2, 0., 1.)    # a kiss draws the corners in, not down

    squint = out[:, [at['eyeSquintLeft'], at['eyeSquintRight']]]
    # Eyes that are shut read .65 and up. A squint lowers the lids too, but never that far; half a blink already looks shut on a character.
    blink = np.clip((shut-.05)/.7-.35*squint*np.clip((.7-shut)/.3, 0., 1.), 0., 1.)**1.5
    # A wink reads half shut: what tells it is the other eye.
    other = shut-shut[:, ::-1]
    wink = np.clip((other-.17)/.13, 0., 1.)*np.clip((shut-.25)/.1, 0., 1.)
    blink = np.maximum(blink, .95*wink)
    out[:, [at['eyeWideLeft'], at['eyeWideRight']]] = np.clip((-shut-.08)/.27, 0., 1.)-1.5*blink
    out[:, [at['eyeBlinkLeft'], at['eyeBlinkRight']]] = blink

    tongue = np.minimum(np.clip((expression @ t['tongue_out']-.25)/.35, 0., 1.), jaw/.3)     # none through a shut mouth
    out[:, at['tongueOut']] = tongue
    out[:, at['jawOpen']] = jaw*(1.-.45*tongue)             # the tongue holds the mouth open: less jaw is needed
    return np.clip(out, 0., 1.)


def share_lids(values):
    """arkit()'s eyeBlink is how far the lids are closed. What a lowered gaze closes of it is not a blink. On a shut eye the gaze fades out."""
    values = values.copy()
    for side in ('Left', 'Right'):
        blink, down = CHANNELS.index('eyeBlink'+side), CHANNELS.index('eyeLookDown'+side)
        values[:, down] *= np.clip((1.-values[:, blink])/.5, 0., 1.)
        values[:, blink] = np.clip(values[:, blink]-LOOK_DOWN_LIDS*values[:, down], 0., 1.)
    return values
