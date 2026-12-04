"""Lightweight GEM-X settings; safe to import in the editor process."""

DEFAULTS = {'smoothing': 'off'}
SMOOTHING = {'off': 'Off', 'weak': 'Weak', 'normal': 'Normal', 'strong': 'Strong'}
SMOOTHING_HELP = ('Reduce frame-to-frame jitter in GEM-X body motion, mainly shaking legs and feet. Legs, pelvis and '
                  'horizontal root travel follow slow motion closely and fast motion lightly; arms and spine get a light '
                  'filter. Root height is kept. Off keeps the unsmoothed result. Applies next time you run Reconstruct 3D.')


def options(value=None):
    if value is None:
        return dict(DEFAULTS)
    if not isinstance(value, dict):
        raise ValueError('Invalid GEM-X settings')
    smoothing = value.get('smoothing', DEFAULTS['smoothing'])
    if not isinstance(smoothing, str) or smoothing not in SMOOTHING:
        raise ValueError('Invalid GEM-X settings')
    return {'smoothing': smoothing}
