"""Recently opened projects remembered in the Resource Safety config/local.json."""

from pathlib import Path

KEY = 'recent_projects'
LIMIT = 10


def recent():
    from .local_choices import saved
    return [p for p in (saved(KEY) or []) if isinstance(p, str)]


def record(project):
    if project is None:return
    from .resource_safety import update
    try:
        project = str(Path(project).resolve())
        rows = [p for p in recent() if p != project]
        update({KEY: [project, *rows[:LIMIT - 1]]})
    except (OSError, ValueError):
        pass
