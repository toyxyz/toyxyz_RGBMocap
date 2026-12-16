"""Developer Blender entry for an explicit FlowHMR SOMA comparison variant.

Run with -b --factory-startup --disable-autoexec --python-exit-code 1.
Only use character assets imported locally by the RGB MoCap application.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(args):
    import bpy
    if not bpy.app.background or bpy.context.preferences.filepaths.use_scripts_auto_execute:
        raise RuntimeError('Use background Blender with --disable-autoexec')
    from mocap.flow_soma.selection import VARIANTS, variants
    from mocap.retarget.blender_io import main as export, preview
    from mocap.retarget.blender_soma import bake
    from mocap.storage import sha256, atomic_json
    from mocap.paths import MODELS, PROJECTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair', type=Path)
    parser.add_argument('asset', type=Path)
    parser.add_argument('--result', choices=VARIANTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--experimental-ik', action='store_true',
                        help='Also check PMX foot IK and retain any pose warnings')
    opts = parser.parse_args(args)
    root, asset, out = (p.resolve() for p in (opts.pair, opts.asset, opts.output))
    if (out.exists() or any(out.is_relative_to(p.resolve()) for p in (root, asset, PROJECTS, MODELS))):
        raise ValueError('Choose a new independent output folder')
    pair = variants(root)
    if pair is None:
        raise ValueError('Expected a SOMA correction comparison')
    folder = root / opts.result
    record = json.loads((folder / 'receipt.json').read_text('utf8'))
    if (record['body_model'] != 'soma_x' or record['limb_alignment'] != 'soma-surface-v3'
            or record['preview'] != 'soma-lbs-v1'):
        raise ValueError('Regenerate the aligned FlowHMR comparison')
    kind = json.loads((asset / 'import.json').read_text('utf8'))['kind']
    if kind not in ('mixamo', 'pmx'):
        raise ValueError('Expected a Mixamo or PMX character asset')
    if opts.experimental_ik and kind != 'pmx':
        raise ValueError('Foot IK is only available for PMX')

    def verify():
        if variants(root) != pair or any(
            sha256(folder / name) != record['outputs'][name]
            for name in ('soma-rig.npz', 'soma-world.npy', 'soma-vertices.npy', 'limb-axes.npz')
        ):
            raise ValueError('The selected take changed')

    verify()
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.retarget-') as tmp:
        work = Path(tmp) / 'character'
        work.mkdir()
        files = ['import.json', kind+'-rest.blend', kind+'-canonical.npz',
                 kind+'-rig.json', kind+'-contact-geometry.npz']
        hashes = {}
        for name in files:
            shutil.copyfile(asset / name, work / name)
            hashes[name] = sha256(work / name)
        arm, keyed = bake(work, kind, folder, flow_fps=pair['fps'])
        preview(work, arm, keyed, pair['frames'])
        atomic_json(work / 'bake.json', dict(keyed_bones=keyed, frames=pair['frames'],
                                             object_animation_channels=0))
        jobs = [('character.fbx', dict(format='fbx', include_mesh=True))]
        if kind == 'pmx':
            jobs = [('fk.vmd', dict(format='vmd', vmd_foot_ik=False))]
            if opts.experimental_ik:
                jobs.append(('experimental-ik.vmd', dict(format='vmd', vmd_foot_ik=True, vmd_root_bone='auto')))
        messages = {}
        for name, settings in jobs:
            log = io.StringIO()
            try:
                with contextlib.redirect_stdout(log):
                    export(['export', str(work), str(work), str(work / name), 'null', 'SOMA_X', json.dumps(settings)])
            finally:
                messages[name] = [s for s in log.getvalue().splitlines() if s.startswith('CHARACTER:')]
                print(log.getvalue(), flush=True)
        verify()
        if any(sha256(asset / name) != value for name, value in hashes.items()):
            raise ValueError('Character asset changed')
        atomic_json(work / 'retarget.json', dict(version=1, source=pair['results'][opts.result],
                    variant=opts.result, character=hashes, fps=pair['fps'], frames=pair['frames'], messages=messages,
                    outputs={name: sha256(work / name) for name, _ in jobs}))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        work.rename(out)


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--') + 1:])
