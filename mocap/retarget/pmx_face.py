"""Retarget tracked face coefficients to a PMX character's existing vertex morphs."""
import unicodedata

import numpy as np

from .blender_face import key_name


def native_key(name):
    return unicodedata.normalize('NFKC', name).strip().casefold()


def vertex_morph_names(objects):
    return dict.fromkeys(
        block.name for obj in objects if obj.type == 'MESH'
        if (keys := obj.data.shape_keys) is not None and keys.use_relative
        for block in keys.key_blocks[1:]
    )


def remap(channels, weights, names):
    """Return native morph names and per-frame weights in the same order."""
    wanted = {name.casefold(): i for i, name in enumerate(channels)}
    direct = {key_name(name) for name in names} & wanted.keys()
    result = {name: weights[:, wanted[key_name(name)]] for name in names if key_name(name) in direct}
    aliases = {}
    for name in names:
        aliases.setdefault(native_key(name), []).append(name)
    zero = np.zeros(len(weights), dtype=np.float32)

    def signal(name):
        channel = wanted.get(name.casefold())
        return zero if channel is None or name.casefold() in direct else weights[:, channel]

    def find(*choices):
        for choice in choices:
            if choice in names:
                return choice
            variants = aliases.get(native_key(choice), ())
            if len(variants) == 1:
                return variants[0]
        return None

    def put(name, value):
        if name is not None and name not in result:
            result[name] = value

    left, right = signal('eyeBlinkLeft'), signal('eyeBlinkRight')
    both = find('まばたき', '瞬き', '瞬目', 'Blink')
    wink_l = find('ウィンク２', 'ウィンク２左', '左目閉じ', 'ウィンク', 'ウインク左', 'Blink_L')
    wink_r = find('ウィンク２右', 'ウィンク右２', '右目閉じ', 'ウィンク右', 'ウインク右', 'Blink_R')
    has_direct_eye = {'eyeblinkleft', 'eyeblinkright'} & direct
    if not has_direct_eye and both:
        shared = np.minimum(left, right) if wink_l or wink_r else (left + right) * .5
        put(both, shared)
        left, right = left - shared, right - shared
    if 'eyeblinkleft' not in direct:
        put(wink_l, left)
    if 'eyeblinkright' not in direct:
        put(wink_r, right)

    jaw = signal('jawOpen')
    mouth_a = find('あ', 'あ２', '口開け', 'Mouth_A')
    if mouth_a and 'jawopen' not in direct:
        # These slots share one opening budget so different vowels do not
        # stack and pull the stylized lips or teeth too far apart.
        mouth_o = find('お', 'お２', 'Mouth_O')
        mouth_u = find('う', 'Mouth_U')
        mouth_i = find('い', 'Mouth_I')
        funnel = signal('mouthFunnel')
        rounding = np.maximum(funnel, signal('mouthPucker') * .65)
        spread = (signal('mouthStretchLeft') + signal('mouthStretchRight')) * .5
        o = jaw * rounding * (.35 + .65 * jaw) if mouth_o else zero
        u = jaw * rounding * (1. - jaw) * .65 if mouth_u else zero
        i = jaw * spread * (1. - rounding) * .65 if mouth_i else zero
        put(mouth_a, np.maximum(jaw - o - u - i, 0.))
        put(mouth_o, o)
        put(mouth_u, u)
        put(mouth_i, i)

    def paired(left, right, left_target, right_target, both_target, input_l, input_r):
        if left_target and input_l not in direct:
            put(left_target, left)
        if right_target and input_r not in direct:
            put(right_target, right)
        if not (left_target or right_target or input_l in direct or input_r in direct):
            put(both_target, (left + right) * .5)

    paired(signal('mouthSmileLeft'), signal('mouthSmileRight'),
           find('左口角上げ', '口角上げ左', 'Smile_L'), find('右口角上げ', '口角上げ右', 'Smile_R'),
           find('口角上げ', 'にやり', 'ワ', 'Smile'), 'mouthsmileleft', 'mouthsmileright')
    raise_inner = signal('browInnerUp')
    paired(np.maximum(raise_inner, signal('browOuterUpLeft')), np.maximum(raise_inner, signal('browOuterUpRight')),
           find('上L', '上左', '眉上左'), find('上R', '上右', '眉上右'), find('上', '眉上'),
           'browouterupleft', 'browouterupright')
    paired(signal('browDownLeft'), signal('browDownRight'),
           find('下L', '下左', '眉下左'), find('下R', '下右', '眉下右'), find('下', '眉下'),
           'browdownleft', 'browdownright')
    if not ({'eyewideleft', 'eyewideright'} & direct):
        put(find('目見開き', 'びっくり', '驚き'), np.minimum(signal('eyeWideLeft'), signal('eyeWideRight')))
    return list(result), (np.ascontiguousarray(np.column_stack(list(result.values())), dtype=np.float32)
                          if result else np.empty((len(weights), 0), dtype=np.float32))


def sample_vmd_weights(weights, fps, count):
    """Sample face morphs at the same times as the VMD body keys."""
    position = np.minimum(len(weights) - 1, np.arange(count) * fps / 30.)
    lower = position.astype(int)
    upper = np.minimum(lower + 1, len(weights) - 1)
    fraction = (position - lower).astype(np.float32)[:, None]
    return weights[lower] + (weights[upper] - weights[lower]) * fraction
