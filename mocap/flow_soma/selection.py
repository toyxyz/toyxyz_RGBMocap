"""Immutable paired previews. The viewer's selected variant is also the export source."""
import json
from pathlib import Path
import shutil

from ..storage import sha256

VARIANTS = ('initial', 'corrected')


def variants(root):
    bundle = root / 'comparison.json'
    if not bundle.exists():
        return None
    pair = json.loads(bundle.read_text('utf8'))
    if pair['version'] != 1 or set(pair['results']) != set(VARIANTS):
        raise ValueError('Invalid correction comparison')
    for key in VARIANTS:
        path = root / key / 'receipt.json'
        if sha256(path) != pair['results'][key]:
            raise ValueError('Correction result changed')
        record = json.loads(path.read_text('utf8'))
        if (record.get('placement') != pair.get('placement')
                or record['variant'] != key or record['source_id'] != pair['source_id']
                or record['fps'] != pair['fps'] or record['frames'] != pair['frames']):
            raise ValueError('Mismatched correction result')
    return pair


def export_selected(root, pair, selected, destination):
    """Only copy the exact file belonging to the currently displayed result."""
    suffix = destination.suffix.lower()
    if selected not in VARIANTS or suffix not in ('.fbx', '.bvh') or pair is None:
        raise ValueError('Choose FBX or BVH from the active comparison')
    if variants(root) != pair:
        raise ValueError('Reopen the changed comparison')
    folder = root / selected
    name = 'motion' + suffix
    record = json.loads((folder / 'receipt.json').read_text('utf8'))
    source = folder / name
    expected = record['outputs'][name]
    if sha256(source) != expected:
        raise ValueError('The selected export changed on disk')
    with source.open('rb') as stream, destination.open('xb') as output:
        try:
            shutil.copyfileobj(stream, output)
            output.flush()
            if sha256(destination) != expected:
                raise ValueError('Export verification failed')
        except BaseException:
            output.close()
            destination.unlink(missing_ok=True)
            raise
