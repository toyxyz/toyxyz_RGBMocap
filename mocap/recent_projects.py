"""Recently opened projects remembered in the Resource Safety config/local.json."""

from pathlib import Path

KEY = 'recent_projects'
LIMIT = 10


def recent():
    from .local_choices import saved
    rows = saved(KEY)
    if not isinstance(rows, list):
        return []
    return [p for p in rows if isinstance(p, str) and p][:LIMIT]


def available_projects():
    from .project_workspace import model_project, read

    projects = []
    for path in recent():
        try:
            root = Path(path).resolve()
            state = read(root)
            model_project(root, state['active_model'], state)
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            continue
        projects.append(root)
    return projects


def record(project):
    if project is None:return
    from .resource_safety import update
    try:
        project = str(Path(project).resolve())
        rows = [p for p in recent() if p != project]
        update({KEY: [project, *rows[:LIMIT - 1]]})
    except (OSError, ValueError):
        pass
