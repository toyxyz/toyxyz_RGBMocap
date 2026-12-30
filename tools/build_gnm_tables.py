"""Work out mocap/gnm_to_arkit.npz and mocap/face_gnm.npz from Google's own head files (Apache 2.0). Needs numpy only.

    python tools/build_gnm_tables.py <gnm_head.npz> <gnm_openxr_head.npz>

gnm_head.npz carries the 383 expression shapes that GNM's mesh regressor answers in, gnm_openxr_head.npz the 68 OpenXR sliders as
shapes on the same mesh. Both v4.0, from huggingface.co/google/gnm-v4.
face_gnm.npz also says which GLR landmark ('landmarks') and which vertex of the head ('vertices') stands where MediaPipe has its
points. Those two were matched on photographs and are kept as they are.
"""
import sys
from pathlib import Path

import numpy as np

SLIDERS = {
    'browDownLeft': ['brow_lowerer_l'], 'browDownRight': ['brow_lowerer_r'],
    'browInnerUp': ['inner_brow_raiser_l', 'inner_brow_raiser_r'],
    'browOuterUpLeft': ['outer_brow_raiser_l'], 'browOuterUpRight': ['outer_brow_raiser_r'],
    'cheekPuff': ['cheek_puff_l', 'cheek_puff_r'],
    'cheekSquintLeft': ['cheek_raiser_l'], 'cheekSquintRight': ['cheek_raiser_r'],
    'eyeBlinkLeft': ['eyes_closed_l'], 'eyeBlinkRight': ['eyes_closed_r'],
    'eyeSquintLeft': ['lid_tightener_l'], 'eyeSquintRight': ['lid_tightener_r'],
    'eyeWideLeft': ['upper_lid_raiser_l'], 'eyeWideRight': ['upper_lid_raiser_r'],
    'jawForward': ['jaw_thrust'], 'jawLeft': ['jaw_sideways_left'], 'jawOpen': ['jaw_drop'], 'jawRight': ['jaw_sideways_right'],
    'mouthClose': ['lips_toward'], 'mouthDimpleLeft': ['dimpler_l'], 'mouthDimpleRight': ['dimpler_r'],
    'mouthFrownLeft': ['lip_corner_depressor_l'], 'mouthFrownRight': ['lip_corner_depressor_r'],
    'mouthFunnel': ['lip_funneler_lb', 'lip_funneler_lt', 'lip_funneler_rb', 'lip_funneler_rt'],
    'mouthLeft': ['mouth_left'], 'mouthRight': ['mouth_right'],
    'mouthLowerDownLeft': ['lower_lip_depressor_l'], 'mouthLowerDownRight': ['lower_lip_depressor_r'],
    'mouthPressLeft': ['lip_pressor_l'], 'mouthPressRight': ['lip_pressor_r'], 'mouthPucker': ['lip_pucker_l', 'lip_pucker_r'],
    'mouthRollLower': ['lip_suck_lb', 'lip_suck_rb'], 'mouthRollUpper': ['lip_suck_lt', 'lip_suck_rt'],
    'mouthShrugLower': ['chin_raiser_b'], 'mouthShrugUpper': ['chin_raiser_t'],
    'mouthSmileLeft': ['lip_corner_puller_l'], 'mouthSmileRight': ['lip_corner_puller_r'],
    'mouthStretchLeft': ['lip_stretcher_l'], 'mouthStretchRight': ['lip_stretcher_r'],
    'mouthUpperUpLeft': ['upper_lip_raiser_l'], 'mouthUpperUpRight': ['upper_lip_raiser_r'],
    'noseSneerLeft': ['nose_wrinkler_l'], 'noseSneerRight': ['nose_wrinkler_r'],
}
# Each value's price is this share of its own shape's size squared, held between two limits.
PRICE, LEAST, MOST = .08, .04, .15


def lid_pairs(rest, closing, skin):
    """Vertices of the upper lid over the middle of the eye, each with the lower lid vertex it meets when the eye shuts."""
    drop = -closing[:, 1]*skin
    upper = np.where(drop > .8*drop.max())[0]
    middle = rest[upper, 0].mean()
    upper = upper[np.argsort(np.abs(rest[upper, 0]-middle))][:8]
    near = np.where(skin & (np.abs(rest[:, 0]-middle) < .02))[0]
    lower = []
    for vertex in upper:
        meets = rest[vertex]+closing[vertex]
        below = near[rest[near, 1] < rest[vertex, 1]-.3*drop.max()]
        lower.append(below[np.argmin(np.linalg.norm(rest[below]+closing[below]-meets, axis=1))])
    return upper, np.array(lower)


def lip_pairs(rest, mask):
    """Vertices in the middle of the upper lip, each with the vertex of the lower lip it rests on."""
    upper, lower = (np.where(mask[name+'_lip_region'] & mask['skin'])[0] for name in ('upper', 'lower'))
    width = np.ptp(rest[np.concatenate((upper, lower)), 0])
    middle = np.median(rest[upper, 0])
    upper, lower = (part[np.abs(rest[part, 0]-middle) < .06*width] for part in (upper, lower))
    apart = np.linalg.norm(rest[upper][:, None]-rest[lower][None], axis=2)
    nearest = np.argsort(apart.min(1))[:6]
    return (upper[nearest], lower[apart[nearest].argmin(1)]), width


def lip_edges(rest, mask, width):
    """Vertices in the middle of the lips' outer edges: where the red ends above and below."""
    edges = []
    for name, sign in (('upper_lip', 1), ('lower_lip', -1)):
        part = np.where(mask[name] & mask['skin'])[0]
        part = part[np.abs(rest[part, 0]-np.median(rest[part, 0])) < .06*width]
        part = part[rest[part, 2] > np.percentile(rest[part, 2], 30)]
        edges.append(part[np.argsort(-sign*rest[part, 1])[:5]])
    return edges


def build(head_path, sliders_path):
    head, xr = np.load(head_path), np.load(sliders_path)
    groups = {str(name): head['vertex_groups'][i].astype(np.float64) for i, name in enumerate(head['vertex_group_names'])}
    mask = {name: weight > .5 for name, weight in groups.items()}
    rest = head['template_vertex_positions'].astype(np.float64)
    names = [str(name) for name in xr['expression_names']]
    slider = {name: shape.astype(np.float64) for name, shape in zip(names, xr['expression_basis'])}
    expression = head['expression_basis']

    weight = np.ones(len(rest))
    for name, value in (('upper_lip_region', 3.), ('lower_lip_region', 3.), ('left_orbital_region', 2.5), ('right_orbital_region', 2.5),
                        ('left_brow_region', 2.), ('right_brow_region', 2.), ('middle_brow_region', 2.)):
        weight[mask[name]] = value
    teeth = mask['lower_teeth_and_gums']
    weight[teeth] = .6
    keep = (mask['hockey_mask'] & mask['skin']) | teeth
    scale = np.sqrt(weight[keep]/keep.sum())*1000.

    def column(shape):
        return (np.asarray(shape, np.float64)[keep]*scale[:, None]).ravel()
    B = np.stack([column(sum(slider[name] for name in row)) for row in SLIDERS.values()], 1)
    E = np.stack([column(shape) for shape in expression], 1)
    look = np.stack([column(slider['eyes_look_down_'+side]) for side in 'lr'], 1)
    tables = dict(solved=np.array(list(SLIDERS)), matrix=B.T @ B+1e-3*np.eye(B.shape[1]), expression=B.T @ E, look_down=B.T @ look,
                  price=np.clip(PRICE*(B*B).sum(0), LEAST, MOST))

    # What the identity holds of the brows: for a clip, brows and eyes against the nose; for a picture, the brows' height above their own eye.
    identity = head['vertex_identity_basis'].astype(np.float64)
    brows = mask['left_brow_region'] | mask['right_brow_region'] | mask['middle_brow_region'] | mask['forehead_region']
    eyes = mask['left_orbital_region'] | mask['right_orbital_region']
    clip = np.where((brows | eyes)[None, :, None], identity-identity[:, mask['nose_region']].mean(1, keepdims=True), 0.)
    beside = np.where(rest[:, 0] > 0, identity[:, mask['left_orbital_region'], 1].mean(1, keepdims=True),
                      identity[:, mask['right_orbital_region'], 1].mean(1, keepdims=True))
    picture = np.zeros_like(identity)
    picture[..., 1] = np.where(brows, identity[..., 1]-beside, 0.)
    for name, shapes in (('identity_clip', clip), ('identity_picture', picture)):
        tables[name] = B.T @ np.stack([column(shape) for shape in shapes], 1)

    height = lambda basis, pairs: np.asarray(basis[:, pairs[0], 1]-basis[:, pairs[1], 1], np.float64).mean(1)
    pairs = [lid_pairs(rest, slider['eyes_closed_'+side], mask['skin']) for side in 'lr']
    tables.update(lid_rest=np.array([(rest[u, 1]-rest[l, 1]).mean() for u, l in pairs]),
                  lid_identity=np.stack([height(head['vertex_identity_basis'], p) for p in pairs]),
                  lid_expression=np.stack([height(expression, p) for p in pairs]))

    # The gap between the lips, as a share of the mouth's width.
    pair, width = lip_pairs(rest, mask)
    tables.update(lip_rest=np.array((rest[pair[0], 1]-rest[pair[1], 1]).mean()/width), lip_expression=height(expression, pair)/width)

    # The height of the lips' red, as a share of what it is at rest. A kiss makes it higher, pressed lips lower.
    above, below = lip_edges(rest, mask, width)
    def red(basis):
        y = np.asarray(basis[..., 1], np.float64)
        return y[..., above].mean(-1)-y[..., pair[0]].mean(-1)+y[..., pair[1]].mean(-1)-y[..., below].mean(-1)
    tables.update(red_expression=red(expression)/red(rest))

    def along(name, part):
        """What an expression moves this part of the mesh along the way the slider moves it; the slider itself gives 1."""
        way = slider[name][part].ravel()
        return np.stack([shape[part].astype(np.float64).ravel() for shape in expression]) @ way/(way @ way)
    tables.update(jaw_drop=along('jaw_drop', teeth), tongue_out=along('tongue_out', mask['tongue']))
    return {name: table if table.dtype.kind == 'U' else table.astype(np.float32) for name, table in tables.items()}


if __name__ == '__main__':
    mocap = Path(__file__).resolve().parents[1]/'mocap'
    np.savez_compressed(mocap/'gnm_to_arkit.npz', **build(sys.argv[1], sys.argv[2]))
    head = np.load(sys.argv[1])
    with np.load(mocap/'face_gnm.npz') as matched:
        landmarks, vertices = matched['landmarks'], matched['vertices']
    np.savez_compressed(mocap/'face_gnm.npz', landmarks=landmarks, vertices=vertices,
                        rest=head['template_vertex_positions'][vertices].astype(np.float32),
                        expression=head['expression_basis'][:, vertices].astype(np.float16))
