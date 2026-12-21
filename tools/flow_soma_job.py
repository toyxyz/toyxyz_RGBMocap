"""Isolated GUI worker. Only publish through session.publish after normal exit."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flow_soma_static import isolate, run, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--generation', required=True)
    parser.add_argument('--options', required=True)
    parser.add_argument('--correct-only', action='store_true')
    args = parser.parse_args()
    request = json.loads(args.options)
    flow = request['flow_options']
    moving = flow['camera_interval'] != -1 and not args.correct_only
    check, seen = isolate(flow['camera_model'] if moving else None)
    from flow_soma_correct import build_pair
    from mocap.flow_soma import session
    from mocap.storage import atomic_json
    from mocap.foot_contacts import read_contact_edits

    project, key = args.project.resolve(), args.generation
    if flow['body_model'] != 'soma_x' or flow['camera_model'] not in ('vggt_omega', 'vggt_commercial'):
        raise ValueError('Expected SOMA-X and a supported camera')
    stamp = session.stamp(project)
    dest = session.folder(project, key)
    current = dest.parent / 'current.json'
    previous = digest(current) if current.exists() else None
    inputs = {name: digest(project / name) for name in ('input.mp4', 'tracking.npz')}
    config = dict(options=request['options'])
    config['options'].pop('finger_smoothing', None)
    revision = None
    source_id = key
    placement = None
    actor = bool(session.read(project/'project.json').get('people_root'))
    with tempfile.TemporaryDirectory(prefix='rgb-soma-') as tmp:
        work = Path(tmp)
        if args.correct_only:
            info = session.saved(project)
            if not info or info['generation'] != request['base']:
                raise ValueError('Reopen the current SOMA-X result before applying correction')
            source_id = info['source']
            from mocap.flow_soma.jobs import source_metadata
            source, pair = source_metadata(project, info)
            placement = request.get('placement', pair.get('placement'))
            if 'placement' in request or placement is not None:
                from mocap.flow_soma.placement import camera_data
                camera_data(source, pair, info, 0.)
            if info['inputs'] != inputs:
                raise ValueError('Source video or tracking changed')
            edits, body, revision, warning = read_contact_edits(source, 'initial', session.context(pair))
            if warning or revision != request['revision']:
                raise ValueError(warning or 'Contact edits changed')
            config.update(ranges=edits, tracks=body)
        else:
            prepared = work / 'input'
            prepared.mkdir()
            state = session.read(project / 'project.json')
            # The prepared clip already contains just one actor. Never inherit
            # a different body or camera choice from a parent of the scratch dir.
            state.pop('_shared_camera', None)
            state['manual_lens'] = flow.get('manual_lens')
            if actor:
                from mocap.flow_soma.shared import prepare
                from flow_soma_static import moving_camera
                prepare(project, state, flow, key, work, moving_camera)
            state.pop('people_root', None)
            state['flow_options'] = flow
            atomic_json(prepared / 'project.json', state)
            for name in inputs:
                shutil.copyfile(project / name, prepared / name)
            run(argparse.Namespace(output=work / 'prediction', project=[prepared], fresh_sam=True,
                                   seed=0, preview=False, align_limbs=False, fbx=False), check, seen)
            source = work / 'prediction/000'
            if any(session.read(source / 'receipt.json')['inputs'][k] != v for k, v in inputs.items()):
                raise ValueError('Source changed while copying')
        print('Computing SOMA-X motion correction and skeleton exports', flush=True)
        build_pair(source, work / 'pair', config, check, placement=placement, actor=actor)
        check()
        if session.stamp(project) != stamp or any(digest(project / k) != v for k, v in inputs.items()):
            raise ValueError('Source changed during reconstruction')
        dest.mkdir(parents=True, exist_ok=False)
        if not args.correct_only:
            shutil.copytree(source, dest / 'source')
        shutil.copytree(work / 'pair', dest / 'pair')
        info = dict(version=1, previous=previous, generation=key, source=source_id, revision=revision,
                    inputs=inputs, stamp=stamp, sha256=digest(work / 'pair/comparison.json'),
                    flow_options=flow if not args.correct_only else info['flow_options'])
        _, _, built = session.resolve(project, info)
        info['rebuild'] = {k: built.get(k) for k in ('source_id','fps','frames','options','placement')}
        atomic_json(dest / 'ready.json', info)


if __name__ == '__main__':
    main()
