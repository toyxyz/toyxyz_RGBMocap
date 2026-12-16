"""Shared, generation-checked jobs for the GUI, CLI and batch queue."""
import json
import uuid

from . import session
from ..paths import ROOT
from ..storage import sha256


def source_metadata(project, info):
    # A broken derived mesh/rig must not prevent repairing that same generation.
    source = session.folder(project, info['source']) / 'source'
    path = session.folder(project, info['generation']) / 'pair' / 'comparison.json'
    if path.is_file():
        if sha256(path) != info['sha256']:
            raise ValueError('SOMA-X comparison changed. Reopen or reconstruct the take.')
        pair = session.read(path)
    else:
        pair = info.get('rebuild')
        if not pair:
            raise ValueError('Missing legacy correction settings. Reconstruct the take.')
    if (pair['source_id'] != sha256(source / 'receipt.json') or pair['frames'] != info['stamp']['frames']
            or abs(pair['fps'] - info['stamp']['fps']) > 1e-5):
        raise ValueError('SOMA-X source changed. Reconstruct the take.')
    return source, pair


def rebuild(project, *, options=None):
    info = session.saved(project)
    if not info:
        raise ValueError('Reconstruct SOMA-X first.')
    source, pair = source_metadata(project, info)
    revision = session.timing.contact_revision(source, 'initial')
    if options is None and revision != info['revision']:
        raise ValueError('Apply pending SOMA-X contact edits before rebuilding the preview.')
    return dict(base=info['generation'], revision=revision, flow_options=info['flow_options'],
                options=pair['options'] if options is None else options, repair=True)


def command(project, key, request, correct):
    session.stamp(project)
    return [str(ROOT/'runtime/python.exe'), '-I', '-B', '-u', '-X', 'utf8',
            str(ROOT/'tools/flow_soma_job.py'), '--project', str(project),
            '--generation', key, '--options', json.dumps(request),
            *(['--correct-only'] if correct else [])]


def execute(project, request, env, report, *, key=None):
    from ..cli_runner import run_process
    key = key or uuid.uuid4().hex
    run_process(command(project, key, request, 'base' in request), 'flow_soma', env, report,
                env['RGB_MOCAP_RESOURCE_SAFETY'] == '1')
    session.publish(project, key)


def export_source(project, kind):
    from .character import reference, resolve_take
    info = session.saved(project)
    if not info:
        raise ValueError('Reconstruct SOMA-X first.')
    _, _, pair = session.resolve(project, info)
    ref = reference(info, pair, kind)
    folder, _, _ = resolve_take(project, kind, ref)
    source = folder / 'motion.bvh'
    if sha256(source) != session.read(folder / 'receipt.json')['outputs']['motion.bvh']:
        raise ValueError('SOMA-X skeleton changed. Prepare Preview again.')
    return source, ref
