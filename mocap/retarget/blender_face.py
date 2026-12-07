"""Key tracked ARKit face weights onto a character's matching shape keys."""
import numpy as np


def key_name(name):
    # Maya-style exports prefix the blend shape node: "blendShape1.eyeBlinkLeft".
    return name.rsplit('.', 1)[-1].lower()


def bake_face(objects, path, start):
    import bpy

    with np.load(path, allow_pickle=False) as data:
        channels, weights = data['channels'].tolist(), np.clip(data['weights'], 0., 1.)
    wanted = {name.lower(): i for i, name in enumerate(channels)}
    keys = np.zeros((len(weights), 2), dtype=np.float32)
    keys[:, 0] = np.arange(start, start + len(weights), dtype=np.float32)
    matched = set()
    for obj in objects:
        shapes = obj.data.shape_keys if obj.type == 'MESH' else None
        if shapes is None:
            continue
        found = [(block.name, wanted[key_name(block.name)]) for block in shapes.key_blocks[1:]
                 if key_name(block.name) in wanted]
        if not found:
            continue
        # Layered action API, as in ue5_fbx_scene: Blender 4.5 LTS and later.
        action = bpy.data.actions.new(obj.name + ' Face')
        animation = shapes.animation_data_create()
        animation.action = action
        animation.action_slot = action.slots.new('KEY', shapes.name)
        channelbag = action.layers.new('Face').strips.new(type='KEYFRAME').channelbags.new(animation.action_slot)
        for name, channel in found:
            curve = channelbag.fcurves.new(f'key_blocks["{bpy.utils.escape_identifier(name)}"].value')
            keys[:, 1] = weights[:, channel]
            curve.keyframe_points.add(len(keys))
            curve.keyframe_points.foreach_set('co', keys.ravel())
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
            curve.update()
            matched.add(channels[channel])
        yield f'Face: keyed {len(found)} shape keys on {obj.name}'
    if not matched:
        raise ValueError('The character has no shape keys named after ARKit face channels.')
    missing = sorted(set(channels) - matched - {'tongueOut'})
    if missing:
        yield f'Face: no shape key for {len(missing)} channels ({", ".join(missing[:6])}{"..." if len(missing) > 6 else ""})'
