"""Exact source-only compatibility for already committed target previews.

Both hashes must match a reviewed pair. Future math changes therefore cannot
reuse this exception simply because an old preview has the same version.
"""
from functools import lru_cache
from .result_artifacts import file_stat
from .storage import sha256

# Child storage metadata and the shared observation publisher changed.
# Default detection and tracking math remain identical.
DISCOVERY_STORAGE_COMPAT = {
    '096f62724e78996b2c944db45a2a3151e03a5a72d92ea7aad2ae000c796e2135': 'fc7db0d237d87776f0f65388b615e9c00968f1b06c988f332ca91558e7d0fd2d',
    'bde10530aaa842d5fa67751b08796c5065d2d24ab8aecb4b3509f40f2006d928': '39f6422998f9d77a501cd4ac88c2a62cf312cf2be0f01129e9c0e7b8a0dd2b5f',
}


def discovery_identity(path):
    digest=sha256(path)
    return DISCOVERY_STORAGE_COMPAT.get(digest,digest)

COMPATIBLE_CODE = {
    'flow_export.py': {
        # The SMPL-H receipt still records the exact array names.
        'c45358ee2277c2eadd8effea503a6b12d47fa14ed93ca12a3561ef003316c128': '312cdc3d71ab496596c145d989dbcd420d613d993a8be86688d56c9da8c20939',
        'e2af2c1ab04f09af16e15be5b5c8238c4950ea16fafef2e4f9be5580b02cde8c': '312cdc3d71ab496596c145d989dbcd420d613d993a8be86688d56c9da8c20939',
    },
    # Opt-in camera placement has its own result signature. Unadjusted take
    # previews produced by these exact previous implementations remain valid.
    'correction.py': {
        '7b25e1eb57ed810bdf995a918d7b7633e7e558c25f982ba273f7d64783105ec3': 'af842335ab58b275103d7ebc8d01bfe33a2c983b2f9c3a1731bb57a7f8942a8a',
    },
    # Shared BVH channel writer extraction leaves the legacy 52-bone bytes identical.
    'source_bvh.py': {'8a46d9ba006cc897315e0229ea2fb4bf87fdb26bf549429836d1ed25d1f45578': '32b4a9e017196efe67d538aa38670921d134d5a088ce4a0f7af5e2c3ec7afc21'},
    'source_surface.py': {'2dc605a8d8381e11439200ed3885ab3d7208e76790c394ecd693b16963bab0fc': 'fbe6b1dd944e63b337d683a738e9a5a5be7e14a4c48718dde0820f1d37e7dfbb'},
    'mixamo_data.py': {
        # Shorter generated paths only. The receipt identifies each array.
        '73cd3c7178d0c1cf514d0f4d10d9a4325095689646df4e404f4a9c79aa931735': '779cd61a332072c592b0ff0bf98910d9097998e26b31fb38845f2065c2ae1ebc',
        'a6d8e9a4dfd89d9b4f9103b23be2ad558e55e1831094954a6e2a03cb0f62940a': '779cd61a332072c592b0ff0bf98910d9097998e26b31fb38845f2065c2ae1ebc',
        # Opt-in finger smoothing; with it off the export math is unchanged.
        '6293c315aa11ab0bee8481d004bb77e0ffc1d05a193b40b29c2dd342ae511529': '779cd61a332072c592b0ff0bf98910d9097998e26b31fb38845f2065c2ae1ebc',
        '9dca043851da4059ab6c7026bec94b7ec9518bf4728acbc052d491546613876b': '779cd61a332072c592b0ff0bf98910d9097998e26b31fb38845f2065c2ae1ebc',
        # Project relocation changes path resolution only; fitting is unchanged.
        'e256fdca2b356c1002d011f85942529e6af16d84631985d9b303c3c938196eb6': 'fa10d8fbd61e8a6946038491abe23409ee34ffda0efbe0d5a093275de44dbd40',
        '92e16a81406a5ea8a9453db53a3dbc38eb8869e0b8ac294704d0f1252c510be5': '707e3e2e86c55aa5f468b0801ce02af637dbafec0fc0638f5c3771cadda42549',
        # FlowHMR adds a metadata-selected model key and native vertex count;
        # defaults retain the exact GVHMR loading, fitting and export math.
        '0f3d28c977ca5c7ee910e5f7647a223feaef0071db7177e9ef1ef404bf283bd1': '707e3e2e86c55aa5f468b0801ce02af637dbafec0fc0638f5c3771cadda42549',
        # Only the SMPL-H raw topology cache key was made shareable on GPU.
        '5b19f3e14986fbbb97b69e757d301c5e803f5ca45a5a35f98f9d8401c4c31338': '707e3e2e86c55aa5f468b0801ce02af637dbafec0fc0638f5c3771cadda42549',
        '8e039845858b9980690e5e864a8a36c3410dafb325b097e223507cf6c60293b0': '707e3e2e86c55aa5f468b0801ce02af637dbafec0fc0638f5c3771cadda42549',
        # HandFlow adds a full-finger branch. Legacy source tensors have no
        # 45-D hand fields, so their complete body/finger math is unchanged.
        'e83ef02aedfdf09fafa6bbb4d4d318fb6d3206ddb42325fc36ab8fa5b84ec659': '707e3e2e86c55aa5f468b0801ce02af637dbafec0fc0638f5c3771cadda42549',
    },
    'correction_settings.py': {
        'bb049095a7188ddc31b5d5ab6133aaefb761c180f8e01c7b7dda36d7fb086c02': '11e4f3b25391a661dc50411f50d509548d08019b39b000a03930ca52834c2a8d',
        'e7011b3bff42b904a8f4afadbb8bb3d8fb6ce49cdc101cef6d5b355228644981': '11e4f3b25391a661dc50411f50d509548d08019b39b000a03930ca52834c2a8d',
    },
}


@lru_cache(maxsize=16)
def _digest(path, stamp):
    return sha256(path)


def code_stats_current(record):
    from .paths import ROOT
    stamps=record.get('code_stats',{})
    if not stamps:return False
    for name,old_stat in stamps.items():
        if '/' in name or '\\' in name:return False
        # The first smoothing release listed this dependency even when disabled.
        if name == 'finger_smoothing.py' and not (record.get('correction') or {}).get('finger_smoothing_sigma_frames'):
            continue
        path=ROOT/'mocap'/name
        try:
            stamp=file_stat(path)
        except OSError:
            return False
        if stamp==old_stat:continue
        approved=COMPATIBLE_CODE.get(name,{}).get(record.get('code',{}).get(name))
        if approved is None or _digest(path,tuple(stamp))!=approved:return False
    return True
