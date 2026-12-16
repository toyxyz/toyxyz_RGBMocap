"""Build original/corrected FlowHMR SOMA-X previews from a verified take."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flow_soma_static import digest, isolate


@contextmanager
def _surface(folder):
    import numpy as np
    from mocap.gemx_result import MESH
    array = np.load(folder / MESH, mmap_mode='r', allow_pickle=False)
    try:
        yield array
    finally:
        array._mmap.close()


def build_pair(source, output, config, check, *, placement=None, actor=False):
    from mocap.flow_soma.placement import normalized, place
    placement = normalized(placement)
    metadata = {} if placement is None else {'placement': placement}
    import numpy as np
    from mocap.flow_soma import contacts
    from mocap.flow_soma.assets import HASHES
    from mocap.flow_soma.output import write_take
    from mocap.flow_soma.surface import fit_surface, SURFACE_ASSETS
    from mocap.flow_soma.selection import variants
    from mocap.paths import MODELS, PROJECTS
    from mocap.storage import atomic_json

    source, output = source.resolve(), output.resolve()
    if output.exists() or any(output.is_relative_to(p.resolve()) for p in (source, PROJECTS, MODELS)):
        raise ValueError('Use a new output folder outside projects, models and the input take')
    receipt = source / 'receipt.json'
    identity = digest(receipt)
    record = json.loads(receipt.read_text('utf8'))
    fps, count = record['fps'], record['frames']
    if (record['version'] != 1 or record['body_model'] != 'soma_x' or record['camera'] not in ('static','vggt_omega','vggt_commercial')
            or record.get('variant') or record['calibration'] != HASHES or not 1 <= fps <= 240 or count < 2):
        raise ValueError('Use a current SOMA-X inference take with two or more frames')

    def verify():
        if (digest(receipt) != identity or any(digest(source / f) != record['outputs'][f]
                                             for f in ('raw.npz', 'native77.npz'))):
            raise ValueError('Changed source motion or contact predictions')
        check()

    verify()
    options, edits, tracks = contacts.settings(config, count)
    with np.load(source / 'native77.npz', allow_pickle=False) as z:
        pose = dict(z)
    with np.load(source / 'raw.npz', allow_pickle=False) as z:
        scores = z['foot_contacts']
    if pose['positions'].shape != (count, 77, 3) or scores.shape != (count, 4):
        raise ValueError('Source time base mismatch')
    assets = MODELS / 'gemx'
    fitted = fit_surface(pose['bind'], assets)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.soma-') as temporary:
        work = Path(temporary) / 'pair'
        work.mkdir()
        results = {}

        def bake(key, motion):
            folder = work / key
            folder.mkdir()
            np.savez(folder / 'native77.npz', **motion)
            version = write_take(folder, motion, fps, assets, align_limbs=True, preview=True, fbx=True)
            data = dict(record, **metadata, variant=key, source_id=identity, preview='soma-lbs-v1',
                        limb_alignment=version, models={**record['models'], **SURFACE_ASSETS},
                        outputs={p.name: digest(p) for p in folder.iterdir()})
            atomic_json(folder / 'receipt.json', data)
            results[key] = digest(folder / 'receipt.json')
            return folder

        if actor and options['auto_floor']:
            # Measure the actor's actual skinned contact plane once in source
            # space. Translate both variants before solving contacts on Y=0.
            probe = work.parent / 'probe'
            probe.mkdir()
            write_take(probe, pose, fps, assets, align_limbs=True, preview=True, fbx=False)
            with _surface(probe) as surface:
                _, estimate, _, _ = contacts.solve(pose, scores, fps, fitted, surface, config)
            shift = -float(estimate['floor'])
            if not np.isfinite(shift):
                raise ValueError('Invalid shared ground plane')
            pose = dict(pose, positions=pose['positions'].copy())
            pose['positions'][:,:,1] += shift
            metadata['floor_shift'] = shift
        # Manual scene transforms are relative to the floor-aligned preview.
        pose = place(pose, placement)
        initial = bake('initial', pose)
        with _surface(initial) as surface:
            motion, report, before, groups = contacts.solve(pose, scores, fps, fitted, surface, config)
        corrected = bake('corrected', motion)
        with _surface(corrected) as surface:
            contacts.measure(report, before, groups, surface, fps)
        json.dumps(report, allow_nan=False)
        atomic_json(work / 'correction.json', report)
        atomic_json(work / 'comparison.json', dict(version=1, source_id=identity, fps=fps,
                    frames=count, results=results, options=options, ranges=edits, tracks=tracks,
                    solver=contacts.VERSION, report=digest(work / 'correction.json'), **metadata))
        variants(work)
        verify()
        work.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('take', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path, help='Optional JSON with options, ranges and tracks')
    args = parser.parse_args()
    check, _ = isolate()
    config = json.loads(args.config.read_text('utf-8-sig')) if args.config else {}
    report = build_pair(args.take, args.output, config, check)
    print('Completed', report['frames'], 'frames, foot contacts', report['contacts'], report['warning'])


if __name__ == '__main__':
    main()
