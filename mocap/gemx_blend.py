"""Portable Blender export for one committed native SOMA result."""

import json
from pathlib import Path

import numpy as np

from .blend_support import Bundle, Inputs, build, copy_video, disk_check
from .gemx_result import FILES, FPS, JOINT_COUNT, MESH, POSE, RECEIPT, VERTEX_COUNT, load_rig, manifest
from .motion_tools import selected_export

STAGE = 'save_blend'


def prepare(row, work, emit):
    project = Path(row['project']).resolve()
    source = Path(row['source']).resolve()
    kind = row['kind']
    flow = row.get('flow_soma')
    if flow:
        from .flow_soma.character import resolve_take
        from .flow_soma.session import read
        folder, pair, files = resolve_take(project, kind, flow)
        if source != (folder / 'motion.bvh').resolve():
            raise ValueError('SOMA-X generation changed')
        inputs = Inputs()
        for item in files + [project / 'input.mp4', project / 'project.json']:
            inputs.track(item)
        state = read(project / 'project.json')
        frames, fps = pair['frames'], pair['fps']
        rig = load_rig(folder)
    else:
        state, fps = manifest(project), FPS
        if selected_export(project, kind) != source:
            raise ValueError('The selected native SOMA result changed.')
        inputs = Inputs()
        for name in ('project.json', RECEIPT, *FILES):
            inputs.track(project / name)
        from .gemx_correct import selected
        folder = project if kind == 'initial' else selected(project)[0]
        if folder != project:
            for path in (source, folder / MESH, folder / POSE):inputs.track(path)
        frames = manifest(project)['frames']
        rig = load_rig(project)
    video = project / 'input.mp4'
    include = row.get('include_body_mesh', True)
    disk_check(work, video.stat().st_size + (frames * VERTEX_COUNT * 12 if include else 0))
    copy_video(video, work / 'video.mp4', emit, STAGE)
    native = np.load(folder / POSE, mmap_mode='r', allow_pickle=False)
    try:
        if native.shape != (frames, JOINT_COUNT, 4, 4):
            raise ValueError('Invalid SOMA animation dimensions.')
        if include:
            from .blend_surface import write_surface
            surface = np.load(folder / MESH, mmap_mode='r', allow_pickle=False)
            try:
                if len(surface) != frames:
                    raise ValueError('Invalid SOMA surface length.')
                rig['first'] = write_surface(work / 'surface.pc2', surface, VERTEX_COUNT, emit)
            finally:
                surface._mmap.close()
        else:
            rig.pop('faces')
        np.savez(work / 'rig.npz', **rig, pose=native)
    finally:
        native._mmap.close()
    job = dict(include_body_mesh=include, start=float(state['start']), name=row.get('rig_name', 'Person'), frames=frames, fps=fps, width=state['width'], height=state['height'])
    if flow:
        from .blend_export import prepare_camera
        from .flow_soma import session
        from .flow_soma.placement import camera_data

        info = session.saved(project)
        original, _, saved_pair = session.resolve(project, info)
        start = float(state['start'])
        cameras = camera_data(original, saved_pair, info, start)
        _, camera, track, animate, _ = prepare_camera(
            cameras, row, project, inputs, start, frames, fps, emit, {})
        moving = animate and not np.array_equal(track, np.broadcast_to(track[0], track.shape))
        if moving:
            np.save(work / 'camera.npy', track, allow_pickle=False)
        job['camera'] = dict(first=1, frames=frames, prepend_tpose=False, video='video.mp4',
                             width=state['width'], height=state['height'], K=camera['K'].tolist(),
                             world_to_camera=track[0].tolist(), camera_track='camera.npy' if moving else None)

    def verify():
        inputs.verify()
        if flow:
            resolve_take(project, kind, flow)
        elif selected_export(project, kind) != source:
            raise ValueError('Native motion changed during export.')
    return job, verify


def run(row, request, emit):
    return run_many([row], request, emit)


def run_many(rows, request, emit):
    bundle = Bundle(rows[0]['target'], request)
    try:
        work = bundle.work
        takes, checks = [], []
        for i, row in enumerate(rows):
            name = f'take-{i:04d}' if len(rows) > 1 else ''
            folder = work / name
            if name:
                folder.mkdir()
            take, verify = prepare(row, folder, emit)
            take['folder'] = name
            takes.append(take)
            checks.append(verify)
        fps = takes[0]['fps']
        start = min(t['start'] for t in takes)
        for take in takes:
            if abs(take['fps'] - fps) > 1.e-5:
                raise ValueError('Combined Native77 takes must use the same frame rate.')
            take['offset'] = round((take['start'] - start) * fps)
        if max(t['offset'] + t['frames'] for t in takes) > 1048574:
            raise ValueError('Combined take exceeds the Blender timeline.')
        job = dict(target=bundle.target.name, takes=takes)
        (work/'blend-job.json').write_text(json.dumps(job), encoding='utf-8')
        build(work, 'gemx_blender_scene.py', emit, STAGE)
        for take in takes:
            folder = work / take['folder']
            (folder/'rig.npz').unlink()
            if take.get('camera', {}).get('camera_track'):
                (folder/'camera.npy').unlink()
        for name in ('blend-job.json', 'blender.log'):
            (work/name).unlink()
        (work/'README.txt').write_text(
            'Keep the entire folder together. SOMA Motion contains editable rigs. '
            'Input Video contains the synchronized clips.'
            + (' Keep all surface.pc2 files. Bone edits do not deform the baked surfaces.'
               if any(t['include_body_mesh'] for t in takes) else ''), encoding='utf-8')
        for verify in checks:
            verify()
        bundle.publish()
        return len(rows)
    finally:
        bundle.close()
