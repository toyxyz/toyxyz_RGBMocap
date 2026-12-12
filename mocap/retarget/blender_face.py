"""Key tracked ARKit face weights onto a character's matching shape keys."""
from collections import Counter

import numpy as np

from .file_paths import io_path


def key_name(name):
    # Maya-style exports prefix the blend shape node: "blendShape1.eyeBlinkLeft".
    return name.rsplit('.', 1)[-1].lower()


def read_face_track(path, frames):
    with np.load(io_path(path), allow_pickle=False) as data:
        channels, weights = data['channels'].tolist(), data['weights']
    if not 1 <= len(channels) <= 52 or weights.shape != (frames, len(channels)) or not np.isfinite(weights).all():
        raise ValueError('Face tracking must contain finite weights for every frame of the character take.')
    return channels, np.clip(weights, 0., 1.).astype(np.float32, copy=False)


def face_track(objects, path, frames, *, pmx=False):
    channels, weights = read_face_track(path, frames)
    if pmx:
        from .pmx_face import remap, vertex_morph_names
        channels, weights = remap(channels, weights, vertex_morph_names(objects))
        return channels, weights, str
    return channels, weights, key_name


def bake_face(objects, path, start, end, report, *, pmx=False, allow_empty=False):
    import bpy

    channels, weights, match_name = face_track(objects, path, end - start + 1, pmx=pmx)
    wanted = {match_name(name): i for i, name in enumerate(channels)}
    keys = np.zeros((len(weights), 2), dtype=np.float32)
    keys[:, 0] = np.arange(start, start + len(weights), dtype=np.float32)
    matched = set()
    baked = set()
    expected = Counter()
    animated = Counter()
    for obj in objects:
        shapes = obj.data.shape_keys if obj.type == 'MESH' else None
        if shapes is None:
            continue
        found = [(block, wanted[match_name(block.name)]) for block in shapes.key_blocks[1:]
                 if match_name(block.name) in wanted]
        if not found:
            continue
        if not shapes.use_relative:
            raise ValueError(f'{obj.name} needs relative shape keys to bake independent ARKit weights.')
        # The FBX exporter evaluates active non-armature modifiers into a new
        # mesh datablock without shape keys. Keep the original face topology.
        skipped = []
        for modifier in obj.modifiers:
            if modifier.type != 'ARMATURE' and (modifier.show_viewport or modifier.show_render):
                modifier.show_viewport = modifier.show_render = False
                skipped.append(modifier.name)
        if skipped:
            report(f'Face: skipped modifiers on {obj.name} to keep shape keys ({", ".join(skipped)})')
        if shapes in baked:
            continue
        baked.add(shapes)

        # Layered action API, as in ue5_fbx_scene: Blender 4.5 LTS and later.
        action = bpy.data.actions.new(obj.name + ' Face')
        animation = shapes.animation_data_create()
        value_paths = {block.path_from_id('value') for block, _ in found}
        for driver in animation.drivers:
            if driver.data_path in value_paths:
                driver.mute = True
        animation.use_nla = False
        animation.action = action
        animation.action_blend_type = 'REPLACE'
        animation.action_influence = 1.0
        animation.action_slot = action.slots.new('KEY', shapes.name)
        channelbag = action.layers.new('Face').strips.new(type='KEYFRAME').channelbags.new(animation.action_slot)
        for block, channel in found:
            curve = channelbag.fcurves.new(block.path_from_id('value'))
            keys[:, 1] = weights[:, channel]
            curve.keyframe_points.add(len(keys))
            curve.keyframe_points.foreach_set('co', keys.ravel())
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
            curve.update()
            matched.add(channels[channel])
            expected[block.name] += 1
            if np.ptp(weights[:, channel]) > 1e-6:
                animated[block.name] += 1
        report(f'Face: keyed {len(found)} shape keys on {obj.name}')
    if not matched and not allow_empty:
        raise ValueError('The character has no supported PMX facial morphs.' if pmx
                         else 'The character has no shape keys named after ARKit face channels.')
    missing = sorted(set(channels) - matched - {'tongueOut'})
    if missing:
        report(f'Face: no shape key for {len(missing)} channels ({", ".join(missing[:6])}{"..." if len(missing) > 6 else ""})')
    return expected, animated


def verify_fbx_face(path, expected, animated):
    from io_scene_fbx.parse_fbx import parse

    root, _ = parse(io_path(path))
    objects = next(element.elems for element in root.elems if element.id == b'Objects')
    connections = next(element.elems for element in root.elems if element.id == b'Connections')
    channels = {
        props[0]: props[1].split(b'\x00\x01', 1)[0].decode('utf-8')
        for element in objects if element.id == b'Deformer'
        if (props := element.props)[-1] == b'BlendShapeChannel'
    }
    varying_curves = set()
    for element in objects:
        if element.id == b'AnimationCurve':
            values = next((child.props[0] for child in element.elems if child.id == b'KeyValueFloat'), ())
            if len(values) > 1 and max(values) != min(values):
                varying_curves.add(element.props[0])
    shape_nodes = set()
    node_channels = {}
    for element in connections:
        if len(element.props) != 4:
            continue
        kind, source, dest, prop = element.props
        if kind == b'OP' and prop == b'd|DeformPercent' and source in varying_curves:
            shape_nodes.add(dest)
        if kind == b'OP' and prop == b'DeformPercent' and dest in channels:
            node_channels[source] = dest
    animated_ids = {dest for node, dest in node_channels.items() if node in shape_nodes}
    missing = expected - Counter(channels.values())
    missing_animation = animated - Counter(channels[dest] for dest in animated_ids)
    if missing or missing_animation:
        names = ', '.join(sorted(missing.keys() | missing_animation.keys())[:6])
        raise ValueError(f'The FBX exporter omitted face shape keys or animation ({names}).')
