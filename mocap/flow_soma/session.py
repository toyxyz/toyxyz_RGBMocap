"""Project-local static Native77 results, independent of legacy FlowHMR files."""
import json
import re
from pathlib import Path

from .. import foot_contacts as timing
from ..storage import atomic_json, sha256
from .selection import variants


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def folder(project, key=None):
    base = Path(project).resolve() / 'flow_soma'
    if key is not None:
        if not isinstance(key, str) or not re.fullmatch('[0-9a-f]{32}', key):
            raise ValueError('Invalid SOMA-X generation')
        base /= key
    if base.resolve() != base:
        raise ValueError('Unexpected linked SOMA-X folder')
    return base


def stamp(project):
    state = read(project / 'project.json')
    if state.get('people_root'):
        from ..people_store import root_for
        root = root_for(project, state)
        if not (root / 'people.json').is_file() or 'person_id' not in state:
            raise ValueError('Invalid FlowHMR actor take')
    if (state.get('pipeline', {}).get('model') != 'flowhmr'
            or (project / 'people.json').exists() or state['frames'] < 2):
        raise ValueError('SOMA-X requires a single tracked FlowHMR clip')
    data = {k: state.get(k) for k in ('width', 'height', 'frames', 'fps', 'start', 'end')}
    for key in ('input.mp4', 'tracking.npz'):
        stat = (project / key).stat()
        data[key] = [stat.st_size, stat.st_mtime_ns]
    return data


def saved(project):
    path = folder(project) / 'current.json'
    if not path.exists():
        return None
    info = read(path)
    if info['version'] != 1 or info['stamp'] != stamp(project):
        raise ValueError('The tracked clip changed. Reconstruct SOMA-X again.')
    return info


def resolve(project, info):
    root = folder(project, info['generation']) / 'pair'
    source = folder(project, info['source']) / 'source'
    pair = variants(root)
    if (not pair or sha256(root / 'comparison.json') != info['sha256']
            or pair['source_id'] != sha256(source / 'receipt.json')
            or pair['frames'] != info['stamp']['frames']
            or abs(pair['fps'] - info['stamp']['fps']) > 1e-5
            or pair['report'] != sha256(root / 'correction.json')):
        raise ValueError('Inconsistent SOMA-X result. Reconstruct again.')
    return source, root, pair


def context(pair):
    return dict(frames=pair['frames'], fps=pair['fps'], sources={'source_id': pair['source_id']})


def track(source, pair, report, applied):
    from ..body_contact_overlay import track_from_report
    ctx = context(pair)
    edits, body, revision, warning = timing.read_contact_edits(source, 'initial', ctx)
    hand = report['hand_lock']
    feet = report['segments']
    generated = timing.segment_ranges(feet) + timing.segment_ranges(hand['segments'])
    automatic = report['automatic_ranges'] + hand['automatic']
    lanes = timing.timeline_timing(report, ctx['frames'], generated, automatic, edits, body, revision, applied)
    levels = [[[s['start'], s['end'], s['anchor'][1]] for s in feet if s['foot'] == side] for side in range(2)]
    return dict(**lanes, context=ctx, revision=revision, applied_revision=applied,
                warning=warning or report.get('warning', ''), mode=report['mode'], levels=levels,
                body_contacts=track_from_report(report),
                level_starts=[[start for start, _, _ in side] for side in levels])


def publish(project, key):
    # The GUI commits only after a successful, non-cancelled worker exit.
    info = read(folder(project, key) / 'ready.json')
    if info['generation'] != key or info['stamp'] != stamp(project):
        raise ValueError('The SOMA-X input changed during processing')
    source, root, pair = resolve(project, info)
    if timing.contact_revision(source, 'initial') != info['revision']:
        raise ValueError('The SOMA-X contact timing changed during processing')
    current = folder(project) / 'current.json'
    if (sha256(current) if current.exists() else None) != info['previous']:
        raise ValueError('Another SOMA-X job finished first')
    atomic_json(current, info)
