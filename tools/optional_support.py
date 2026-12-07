"""Prepare independent capabilities after the base installation has committed."""
from pathlib import Path
import json
import os


def prepare(root):
    from tools.setup_camera_alignment import prepare as alignment
    from tools.setup_fastcam import repair_if_configured
    path = Path(root) / '.setup/git-components.json'
    rows = {}

    def record():
        temp = path.with_suffix('.partial')
        temp.write_text(json.dumps(dict(version=1, components=rows), indent=2), encoding='utf8')
        os.replace(temp, path)

    name = 'Camera alignment'
    if os.name != 'nt':
        # Camera alignment and FastCam build against CUDA; neither is ported yet.
        rows[name] = dict(status='unavailable', error='Not ported to this platform yet.')
        record()
    else:
        rows[name] = dict(status='preparing')
        record()
        try:
            alignment()
        except Exception as exc:
            rows[name] = dict(status='unavailable', error=str(exc)[-1500:])
            print(name + ' support unavailable: ' + str(exc), flush=True)
        else:
            rows[name] = dict(status='ready')
        record()
        try:
            if repair_if_configured(Path(root)):
                rows['FastCam'] = dict(status='ready')
        except Exception as exc:
            rows['FastCam'] = dict(status='unavailable', error=str(exc)[-1500:])
            print('FastCam support unavailable: ' + str(exc), flush=True)
        record()
    failures = [name for name, row in rows.items() if row['status'] != 'ready']
    if failures and os.name != 'nt':
        print('Installation complete. Camera alignment (MAMMA gravity) is not ported to this platform yet.', flush=True)
    elif failures:
        print('Installation complete with warnings. The base app is ready. Unavailable: '
              + ', '.join(failures) + '. Rerun install.cmd to retry; see .setup/git-components.json. '
              'Use Setup_FastCam.cmd if FastCam asks for setup or license review.', flush=True)
    else:
        print('Installation complete. Existing models and projects were retained.', flush=True)
    return rows
