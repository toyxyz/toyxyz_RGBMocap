"""Read only committed SOMA-X actor takes. No legacy body or scene files."""

import numpy as np
from . import session
from .view import open_take
from ..people_store import load_people, safe_child
from ..preview_data import LoadCancelled
from ..scene_data import PeopleScene, SceneTake


class JointTrack:
    def __init__(self, points):
        self.points = points
        self.shape = points.shape

    def __getitem__(self, key):
        return self.points[key]

    def __len__(self):
        return len(self.points)

    def release_windows(self):
        pass


def load_scene(root, kind, cancelled):
    state = load_people(root)
    scene = PeopleScene(root, dict(floor=0.))
    variant = 'corrected' if kind == 'corrected_initial' else 'initial'
    rows = [(p['id'], t['project']) for p in state['people'] for t in p.get('takes', [])]
    if len(rows) > 4096:
        raise ValueError('Too many actor takes')
    try:
        for ident, relative in rows:
            if cancelled():
                raise LoadCancelled()
            project = safe_child(root, relative)
            info = session.saved(project)
            if not info:
                continue
            source, folder, pair = session.resolve(project, info)
            manifest = session.read(project / 'project.json')
            if manifest.get('person_id') != ident:
                raise ValueError('Actor selection changed')
            report = session.read(folder / 'correction.json')
            track = session.track(source, pair, report, info['revision'])
            data, fps = open_take(folder / variant)
            try:
                if abs(fps - manifest['fps']) > 1e-5:
                    raise ValueError('SOMA-X actor timing changed')
                joints = JointTrack(data.arrays['initial_joints'])
                arrays = dict(joints=joints, raw_joints=joints, rig=data.arrays['initial_rig'],
                              native=data.arrays['initial_native'])
                take = SceneTake(ident, project, manifest, np.eye(4), arrays,
                                 data.summaries['initial_joints'], None)
                from .character import reference
                take.flow_soma = reference(info, pair, kind)
                take.native_required = True
                take.target_asset = data.target_assets['initial']
                take.raw_asset = take.target_asset
                take.set_contacts(track['ranges'][:4])
                take.contact_revision = track['revision']
                take.contact_track = track
                if variant == 'corrected':
                    take.body_contacts = track.get('body_contacts')
                scene.takes.setdefault(ident, []).append(take)
                scene.reference.setdefault('anchor', relative)
                data.arrays.clear()  # SceneTake now owns the mapped frames.
            finally:
                data.close()
        scene.finish()
        return scene
    except Exception:
        scene.close()
        raise
