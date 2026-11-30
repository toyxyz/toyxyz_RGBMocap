"""Helpers for rocm/spike.sh. Throwaway spike code, not part of the installer."""
import hashlib
import importlib.metadata as metadata
import json
import os
import shutil
import sys
from pathlib import Path


def remove_dist(site, names):
    """Delete the named distributions' recorded files from one site-packages folder."""
    site = Path(site).resolve()
    wanted = {name.lower().replace('_', '-') for name in names}
    for dist in list(metadata.distributions(path=[str(site)])):
        name = dist.metadata['Name'].lower().replace('_', '-')
        if name not in wanted:
            continue
        version = dist.version  # read before the metadata is deleted
        folders = set()
        for entry in dist.files or []:
            path = Path(dist.locate_file(entry)).resolve()
            if not path.is_relative_to(site):
                continue  # console scripts outside site-packages are left alone
            if path.is_file() or path.is_symlink():
                path.unlink()
            folders.update(parent for parent in path.parents if parent != site and parent.is_relative_to(site))
        info = Path(getattr(dist, '_path', site)).resolve()
        if info != site and info.is_relative_to(site) and info.name.endswith('.dist-info'):
            shutil.rmtree(info, ignore_errors=True)  # INSTALLER/REQUESTED may not be in RECORD
        for folder in sorted(folders, key=lambda p: len(p.parts), reverse=True):
            try:
                folder.rmdir()  # only succeeds when empty
            except OSError:
                pass
        print(f'removed {name} {version}')


def sync_state(original, target, registry):
    """Write the install state with the registry hash of the patched registry file."""
    state = json.loads(Path(original).read_text(encoding='utf8'))
    state['registry_sha256'] = hashlib.sha256(Path(registry).read_bytes()).hexdigest()
    temp = Path(str(target) + '.partial')
    temp.write_text(json.dumps(state, indent=2), encoding='utf8')
    os.replace(temp, target)


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'remove-dist':
        remove_dist(args[0], args[1:])
    elif command == 'sync-state':
        sync_state(*args)
    else:
        raise SystemExit('Unknown command: ' + command)
