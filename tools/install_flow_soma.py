"""Import a local calibration folder or verify the selected SOMA-X model files."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Local folder with all five matching calibration files')
    parser.add_argument('--check', choices=('static', 'vggt_commercial', 'vggt_omega'),
                        help='Check required model receipts and pinned hashes for this camera')
    args = parser.parse_args()
    if not args.source and not args.check:
        parser.error('Specify --source or --check')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mocap.flow_soma import assets
    if args.source:
        print('Verified calibration:', assets.install_calibration(args.source))
    if args.check:
        from mocap.models import BY_KEY, ready
        from mocap.storage import sha256
        keys = assets.required_models(args.check)
        issue = assets.calibration_issue()
        print(issue or f'Calibration OK: {assets.BASE}')
        runtime = assets.runtime_issue()
        print(runtime or 'Required Windows runtime files present')
        failed = bool(issue or runtime)
        for key in keys:
            model = BY_KEY[key]
            valid = ready(model) and (not model.expected_sha256 or sha256(model.path) == model.expected_sha256)
            print(key, 'OK' if valid else 'Missing or invalid. Check Model Manager.')
            failed |= not valid
        if failed:
            return 1
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
