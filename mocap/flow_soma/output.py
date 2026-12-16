"""One selection for the preview rig, BVH and skeleton-only FBX."""
import numpy as np

from .motion import display_tails, export_bvh


def display_pose(pose):
    """Encode surface roll in a straight reference skeleton for BVH and preview.

    BVH has no rest-roll channel. Both import and overlay derive a zero-roll
    reference from each offset. Undo the neutral alignment on those offsets
    and put it back on the animated world axes, preserving all joint heads.
    """
    if 'alignment' not in pose:
        return pose
    alignment = pose['alignment']
    bind, parents = pose['bind'], pose['parents']
    view = bind.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            offset = alignment[p].T @ (bind[j] - bind[p])
            offset[np.abs(offset) < 1e-12] = 0.
            view[j] = view[p] + offset
    return dict(pose, bind=view, basis=alignment.swapaxes(1, 2) @ pose['basis'],
                rotations=pose['rotations'] @ alignment)


def export_fbx(path, pose, fps, *, reference=None):
    from ..bone_overlay import reference_frame
    from ..fbx_writer import write

    names = pose['names'].tolist()
    bind, parents = pose['bind'], pose['parents']
    # FBX supports explicit rest axes. Keep its physical rest positions.
    if reference is None:
        reference = display_pose(pose)['bind']
    direction = display_tails(reference, parents)
    for index, name in enumerate(names):
        children = np.flatnonzero(parents == index)
        if len(children):
            primary = {'Hips': 'Spine1', 'Head': 'HeadEnd'}.get(name)
            child = names.index(primary) if primary in names else -1
            tail = reference[child] if child in children else reference[children].mean(axis=0)
            direction[index] = tail - reference[index]
    direction[np.linalg.norm(direction, axis=1) < .001] = (0., .02, 0.)
    display = np.stack([reference_frame(axis) for axis in direction])
    if 'alignment' in pose:
        display = pose['alignment'] @ display
        direction = np.einsum('nij,nj->ni', pose['alignment'], direction)
    tips = np.einsum('nji,nj->ni', display, direction)
    frames = np.broadcast_to(np.eye(4), (*pose['positions'].shape[:2], 4, 4)).copy()
    frames[..., :3, :3] = pose['rotations']
    frames[..., :3, 3] = pose['positions']
    write(path, names, parents, bind, display, display, tips, frames, fps,
          rig_name='SOMA_X', expected_bones=77)


def write_take(folder, pose, fps, assets, *, align_limbs, preview, fbx):
    """Write into the worker's unpublished staging folder. Never overwrite raw FK."""
    fitted = None
    selected = pose
    version = None
    if align_limbs or preview:
        from .surface import fit_surface, write_preview
        fitted = fit_surface(pose['bind'], assets)
    if align_limbs:
        from .limbs import aligned, MOVING, LIMBS, VERSION
        selected, poles = aligned(pose, fitted, assets, fps)
        version = VERSION
        with (folder / 'limb-axes.npz').open('xb') as stream:
            np.savez(stream, version=VERSION, names=[row[0] for row in LIMBS], poles=poles,
                     joints=MOVING, rotations=selected['rotations'][:, MOVING],
                     neutral=selected['alignment'][MOVING])
    view = display_pose(selected)
    export_bvh(folder / 'motion.bvh', view, fps)
    if fbx:
        export_fbx(folder / 'motion.fbx', selected, fps, reference=view['bind'])
    if preview:
        write_preview(folder, pose, assets, fitted=fitted, display_pose=view)
    return version
