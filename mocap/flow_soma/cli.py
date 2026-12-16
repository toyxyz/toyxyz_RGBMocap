"""FlowHMR Native77 CLI adapter. Uses the same worker and receipts as Qt."""
import uuid

from . import session, jobs
from ..storage import atomic_json


def native(args):
    return getattr(args, 'body_model', None) == 'soma_x'


def configure(args, flow):
    camera = getattr(args, 'camera_model', None) or flow.get('camera_model', 'vggt_omega')
    flow.update(body_model='soma_x' if native(args) else 'smplh', camera_model=camera)


def missing(flow, tracked=True, *, correction=False):
    from ..models import BY_KEY, ready
    from .assets import calibration_issue, required_models, runtime_issue
    camera = 'static' if flow['camera_interval'] == -1 else flow['camera_model']
    keys = ['gemx_soma_neutral','gemx_soma_rig'] if correction else list(required_models(camera, tracked=tracked))
    if not correction and flow.get('hamer'):
        from ..flow_hamer import MODEL_KEYS
        keys += list(MODEL_KEYS)
    issues = [BY_KEY[k].name for k in keys if not ready(BY_KEY[k])]
    issues += [x for x in (calibration_issue(), runtime_issue(correct_only=correction,
               fast=flow.get('fast_sam',True) or flow.get('hamer',False))) if x]
    return issues


def remember(project, flow, options, enabled):
    file = session.folder(project) / 'settings.json'
    prefs = session.read(file) if file.exists() else {}
    prefs.update(body_model='soma_x', camera_model=flow['camera_model'], flow_options=flow,
                 correction=options, enabled=enabled)
    atomic_json(file, prefs)


def reconstruct(projects, flow, options, enabled, env, report):
    key = uuid.uuid4().hex
    for project in projects:
        jobs.execute(project, dict(flow_options=flow, options=options, enabled=enabled), env, report, key=key)
        remember(project, flow, options, enabled)


def rebuild(args, root, rows, report, *, correct=False):
    from ..cli_workflows import chosen_settings, environment, manifest
    queue = []
    for _, path, _ in rows:
        info = session.saved(path)
        if not info:
            raise ValueError(f'{path}: reconstruct SOMA-X first.')
        _, pair = jobs.source_metadata(path, info)
        options, compute = None, 'auto'
        if correct:
            _, options, compute = chosen_settings(args, manifest(path), pair['options'], result='corrected_initial')
        request = jobs.rebuild(path, options=options)
        queue.append((path, request, compute))
    if not args.dry_run:
        for path, request, compute in queue:
            jobs.execute(path, request, environment(compute), report)
            if correct:
                remember(path, request['flow_options'], request['options'], True)
    return dict(project=str(root), dry_run=args.dry_run, body_model='soma_x',
                rig_jobs=[str(p) for p, _, _ in queue],
                correction={str(p): r['options'] for p, r, _ in queue})


def kind(path, override):
    if override:
        if override not in ('initial', 'corrected_initial'):
            raise ValueError('FlowHMR supports initial and corrected_initial.')
        return override
    file = session.folder(path) / 'settings.json'
    enabled = session.read(file).get('enabled', True) if file.exists() else True
    return 'corrected_initial' if enabled else 'initial'
