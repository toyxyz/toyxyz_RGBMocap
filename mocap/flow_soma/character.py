"""Bind a character bake to a single committed FlowHMR Native77 take."""
from ..project_storage import resolve_reference
from ..storage import sha256
from . import session

RESULTS = {'initial': 'initial', 'corrected_initial': 'corrected'}
INPUTS = ('soma-rig.npz', 'soma-world.npy', 'soma-vertices.npy', 'limb-axes.npz')


def reference(info, pair, result):
    variant = RESULTS[result]
    return dict(source=info['source'], variant=variant, receipt=pair['results'][variant])


def resolve_take(project, result, ref):
    info = session.saved(project)
    if not info or result not in RESULTS:
        raise ValueError('No matching FlowHMR SOMA-X motion.')
    source, root, pair = session.resolve(project, info)
    if reference(info, pair, result) != ref:
        raise ValueError('SOMA-X selection changed. Retarget the current result.')
    if result == 'corrected_initial' and session.timing.contact_revision(source, 'initial') != info['revision']:
        raise ValueError('Apply SOMA-X contact changes before retargeting.')
    folder = root / RESULTS[result]
    record = session.read(folder / 'receipt.json')
    if (record['body_model'] != 'soma_x' or record['limb_alignment'] != 'soma-surface-v3'
            or record['preview'] != 'soma-lbs-v1'):
        raise ValueError('Reconstruct the aligned SOMA-X result first.')
    files = [session.folder(project) / 'current.json', folder / 'receipt.json']
    for name in INPUTS:
        path = folder / name
        if sha256(path) != record['outputs'][name]:
            raise ValueError('Damaged SOMA-X character input: ' + name)
        files.append(path)
    return folder, pair, files


def refresh_plans(characters, project, info, pair):
    """Refresh either variant when its receipt changes. Never rebind to a different actor."""
    plans, stale = [], set()
    for character in characters:
        takes = character.get('takes', [])
        if len(takes) != 1 or 'flow_soma' not in takes[0]:
            continue
        take = takes[0]
        if resolve_reference(project, take['source']).resolve() != project.resolve():
            continue
        result = character.get('result')
        ref = take['flow_soma']
        if (result not in RESULTS or not isinstance(ref, dict) or ref.get('source') != info['source']
                or ref.get('variant') != RESULTS[result]):
            stale.add(character['id'])
            continue
        current = reference(info, pair, result)
        if ref == current and not character.get('needs_retarget'):
            continue
        plans.append(dict(id=character['id'], result=result, source_name=character['source_name'],
                          takes=[dict(project=str(project), start=take['start'],
                                      transform=take.get('transform'), flow_soma=current)]))
    return plans, stale
