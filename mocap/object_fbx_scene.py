"""Run in Blender to bake an animated rigid object to FBX."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector


def export(work):
    data = json.loads((work/'object.json').read_text(encoding='utf-8'))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Map RGB MoCap's Y-up axes into Blender's Z-up right-handed axes.
    basis = Matrix(((1., 0., 0.), (0., 0., -1.), (0., 1., 0.)))
    mesh = bpy.data.meshes.new(data['name'])
    mesh.from_pydata([basis @ Vector(vertex) for vertex in data['vertices']], [], data['faces'])
    mesh.update()
    obj = bpy.data.objects.new(data['name'], mesh)
    bpy.context.scene.collection.objects.link(obj)
    if data['kind'] == 'Sphere':
        for face in mesh.polygons:
            face.use_smooth = True
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.
    fps = float(data['fps'])
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    count = len(data['position'])
    scene.frame_start = 0
    scene.frame_end = count-1
    obj.rotation_mode = 'QUATERNION'
    previous = None
    for frame, (position, (x,y,z,w)) in enumerate(zip(data['position'], data['rotation'])):
        obj.location = basis @ Vector(position)
        rotation = (basis @ Quaternion((w,x,y,z)).to_matrix() @ basis.transposed()).to_quaternion()
        if previous is not None:
            rotation.make_compatible(previous)
        obj.rotation_quaternion = rotation
        previous = rotation.copy()
        if count > 1:
            obj.keyframe_insert('location', frame=frame)
            obj.keyframe_insert('rotation_quaternion', frame=frame)
    scene.frame_set(scene.frame_start)
    print('@@BLEND@@'+json.dumps(dict(current=1, total=2, message='Writing animated object mesh')), flush=True)
    result = bpy.ops.export_scene.fbx(filepath=str(work/'object.fbx'), use_selection=True, object_types={'MESH'},
                                      axis_forward='-Z', axis_up='Y', apply_unit_scale=True,
                                      apply_scale_options='FBX_SCALE_UNITS', bake_anim=count > 1,
                                      bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                                      bake_anim_simplify_factor=0., bake_anim_force_startend_keying=True)
    if result != {'FINISHED'}:
        raise RuntimeError('Object FBX export did not finish.')


if __name__ == '__main__':
    export(Path(sys.argv[sys.argv.index('--')+1]))
