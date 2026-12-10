"""Cache aliases for reviewed policy/logging-only changes.

Match complete file bytes: later numerical edits automatically invalidate caches.
Do not add aliases for changed inference algorithms or settings.
"""
from .storage import sha256

POLICY_ONLY = {
    "6d2702884592ca28a6fba2875b24dc2afd7ef149f8bfb24ac11acb95d9c60f0f": "8e5e7e5e2c6f677299d4a6081f20c5e7c2fb0fe17f18c0e0a4e5599bb01f8b1a",
    "61da72ab4b9ea248ee5c79eefee6282b91c7dc1773fcf72e9186d382893c4f04": "8e5e7e5e2c6f677299d4a6081f20c5e7c2fb0fe17f18c0e0a4e5599bb01f8b1a",
    "a0fa66d293dde00400c3367fc68cb6b9faeae591c87cabeeb8e06a0bf9f5feaa": "d0d32032fad3470cc4801134d4bf4fafdf8bfc5bc805228ece5cc8dabe4f370e",
    "0b479a3a33a4f4df3804ee57e233f314dd5554044c1af6a274317878241fc972": "6c1de70d9628ae41528a4494de39034764e0b938982d61c7470e631a371f4435",
    "f47c0da4b7f7671931174e2aaf8ed09a7d1fde1047fd3c07d96065b8cc14425b": "3125b5a360d71c229a958a553548af0f03c82b58698f1b758a14f2048a2f7e92",
    "7cf59b6f095e76bbaf372664659a0fe4810a499473e06db64056cf4865bdd4d6": "8e5e7e5e2c6f677299d4a6081f20c5e7c2fb0fe17f18c0e0a4e5599bb01f8b1a",
    "951f52af4e4820ab63cda224dbda7b6e3d464a3d893a81759d89b99226546e1e": "6c1de70d9628ae41528a4494de39034764e0b938982d61c7470e631a371f4435",
    "a2fb18686236d6852df13f03b95890860e961b63072d809eeaf5cd3331edd6bc": "3125b5a360d71c229a958a553548af0f03c82b58698f1b758a14f2048a2f7e92",
    "3d166c1b0807397328f82f973b7617118b3c35d6435f4f85036bd8be2925268a": "d0d32032fad3470cc4801134d4bf4fafdf8bfc5bc805228ece5cc8dabe4f370e",
    "86e0f23ca7a6d06bf177436bf8d2a8462577a8f151d3bdc7380c63dcdef016a3": "8e5e7e5e2c6f677299d4a6081f20c5e7c2fb0fe17f18c0e0a4e5599bb01f8b1a"
}


# UTF-8 log streams change no SAM features. Complete-byte matching means
# any subsequent numerical edit still invalidates the affected cache.
LOGGING_ONLY = {
    "17aa8fe0702554071c70b348eb3caea421c16dfd2051de52e30ade4be14138cf": "883d9dde808cf27c86611cb85f0e28ffcb3541639d417d2f68c4c7e1b2d00855",
    "db6fd57ca78c6dfab27142b9e99db207fcc1021933f1c4cfeb599c5fdad321ed": "c1abd10ec3143cfa7d7b97283a461fa858b73f55338cde7d7842cf030eff0b95",
    "141809da55236c2cbbf3f26f9e925362bcac6197d3883406347fa6b3ac7b7174": "319f211033a21d0fa1a83dd01a45676844df93cf95680e0d9fb7242883e3ba42"
}


# Download callback plumbing changes no MAMMA inference inputs.
# These aliases match complete reviewed bytes, never arbitrary later edits.
DOWNLOAD_PROGRESS_ONLY = {
    "c3b12bed270ffea56272e750b234e06c6c49ce7eea980d0520dd0c8180c517aa": "e98a7df6d9396ee5d8ef9411b76cf899497f6c873955812b18b7439376da2e0d",
    "8252ef60d906f1c36a8d3b832fbdf9da8204bedf66d3adecb55de52580121413": "5c90318cfc520bfad4f84d0239a47bdc38b95be14f2f3fc79baf9d9c7e9f32ba"
}


# Cross-platform plumbing (interpreter paths, process/link helpers, platform
# suffixes) changes no inference inputs; Windows retains its exact behavior.
# Complete-byte matching: any later numerical edit still invalidates caches.
PLATFORM_ONLY = {
    "d6048ba28236db0409c745b37891bc2202184fc16ef06ff26f10343764d9413a": "35be7304c000c4ee9eb68b6f8d9538134cd8a40f33583ab4c336c70f056fa6d5",  # worker.py
    "265ce5d00be9604af5b20973907b97e2fb3853aa7d01ae9f71c64b6a9776192f": "74512a9b2fb87f4fafb9f0bc963f5b5887e4069ffc59c24f656f984b9c8066fd",  # engines.py
    "5778672fd17a5acf37b4487dc7c27d66b99c7ea05d251ac79823b6948374fbac": "3b0f5f8442e605654d0817d1d1cb56df371121f9c16778d331a2010db4af0f51",  # correction.py
    "be56d480fea45073d250b5235254bcb8825a8807baaf5b2ca4bc4a292f1fa598": "7d1061f7f56e6c47a7a9660979616fb751dd8da36f39f0f4ed72a3b81135e04d",  # handflow_engine.py
    "775f9d2dc8e6f10b29466a55979d9e4ecca6cb12c4e1570e8e6d80946896f453": "b24ced5c67edee03d9801b7b680465187730d669c6cddba16e0cd90bded3e559",  # handflow.py
    "35090769ee088242c98f2b582a8e2eff84f279d5897d42575a130e9fb5f2b1ca": "77c7162093f5bbf9b4dba46287f6542d5069cd3aef24444f531eac94335bd82f",  # exmr_backend.py
    "20639a5a1b5d1e6ae23d0dc15d8a5da82e12dbe75bf8ccdddb1ec67ac9b38c42": "77c7162093f5bbf9b4dba46287f6542d5069cd3aef24444f531eac94335bd82f",  # exmr_backend.py: SimpleVO lens measured on macOS only
    "78f07fab4ece77ba8d6b9a0f887bcd65f7d9943a2b6001ee138cb3c85aea9f9b": "6fa25021e9772fd7affe95e07d6157d8c5037a17d9c888d664db9b99ead2253b",  # exmr_camera.py: SimpleVO lens argument, 24 mm by default
    "c851aa0b51b55b72840f2d4bf9afa9d2c50f2549a16802d4ebbb01e28eafca11": "b82861ea8496949c3b7d914a4b6eecf6400e61dcc008a188e2b7504c317a3012",  # flow_hamer.py
    "814c81a5eea47e31dd35409b13da971b1c36b018559a1aa9dbe350aa7d468b4e": "8f7d660c54c1d44c29a75f2b3b288997d38564eceb3cf090d090a7bffbd6b974",  # flow_correction.py
    "97aad245e37c7ffa7792f777c39d9423aa75f62aac00254733e25be3cc58baef": "2e4533bdd021f57cc01baeb4c36ffe396d68ca512b743a5fd4d2cad158af65e7",  # gvhmr_preprocess.py
    "18f5faf8331aa7e7bb68b81a2aa9a73cd02e251114cbc3752ec40aa4b7cb90b6": "303a40d96c7d6ec12e583ea27f8bf5eda9fea01f27731435aef50a8e4444edab",  # mamma_pipeline.py
    "987f04420b65cf946dd220f629eeaa0699827c28123f372b21111f43e87fbd3e": "68ae06b6c230612066591c2380506dae6886b2ccb779d79c938ff14cb9894b0d",  # runtime_registry.py
    "e85a1419df9abae71ffcf905754ab10eb85a3f2b7a2aa143fc26284e44d5249c": "b11435d96fdd7257667f8c46a04e7475813f783b349a6c583c060541cafcb7fa",  # ExMR smoothing.py: SO(3) projection on the CPU under MPS only
    "9f0518fae3b3bafe25d8a87125c6964f460273fbaf987d0ff7978fcbcb5b87be": "6300b9920d7981218791e9dd580a5ff61ff6472bb4cf54bc28ab3f774484ec5d",  # flow_backend adapter: flow_camera
    "7dc1aaaf7fa56b777c9c0059b6fe9854f3666af09692cd4c9472d3338183f669": "6300b9920d7981218791e9dd580a5ff61ff6472bb4cf54bc28ab3f774484ec5d",  # flow_backend adapter: flow_camera, camera fitted to Apple GPU budget
    "3ea4a9f384ef069acb2e92290597b10782ae020638b3eb419f7314b2056a3771": "85cc5b407499303cb92ff36077d403691a8176c0324086466c5a9c18ed3f7ee6",  # flow_backend adapter: flow_features
    "48f3dcaca1b19019d423140dabf143b7441fc2673e07c6f484ee2196633f30ac": "8164ae89a8ee83c9ee81e6e3fc2a64aa69b4df95f44695e2efec69483476174a",  # flow_backend adapter: flowhmr
}


# Model locations (in-place import flag, registry body-model paths) change no
# inference or correction inputs. Complete-byte matching, as above.
MODEL_LOCATION_ONLY = {
    "354b6c01c65d4f75ca63c3618b82c2beddf351423e0ec3dc544e5156413ed9a8": "e41e6309b1118dc8e16f9ab60a30caaff0bda3afd699f0cdf74f46788119c0de",  # scene_floor.py
}


# RIFE opts into a separate MAMMA identity. The original FFmpeg command is unchanged.
DEFAULT_VIDEO_PREPARATION = {
    '8787f0a0f4542a45509f6af5215767ec4929b3430144643aa953f3261765627d':
    '8252ef60d906f1c36a8d3b832fbdf9da8204bedf66d3adecb55de52580121413',
}


# Camera adjustment is opt-in. Adjusted artifacts validate their transform separately.
CAMERA_ALIGNMENT_COMPAT = {
    "3bc1645352b6210898ff91eba2ac2936f19dac7323ea8f8dde4f4f0d0c8ca8e7": "6fb33f433ece03ef19099a86d803a31a2b67ac23c70aa95a892906afc20e4d7a",  # flow_correction.py
    "af842335ab58b275103d7ebc8d01bfe33a2c983b2f9c3a1731bb57a7f8942a8a": "7b25e1eb57ed810bdf995a918d7b7633e7e558c25f982ba273f7d64783105ec3",  # correction.py
    "5eb2b7e0dd378767aab348bb318dfaf7a6ab198f1ef92ee63189e93c88d4d923": "feec558f7957911972a548ac104d45bee277ef91fe998486dc19d9c4f65df8d3",  # mesh_data.py
}


def alias(digest):
    """Identity value of reviewed source bytes; any other digest is its own identity."""
    return MODEL_LOCATION_ONLY.get(digest,PLATFORM_ONLY.get(digest,DOWNLOAD_PROGRESS_ONLY.get(digest,LOGGING_ONLY.get(digest,POLICY_ONLY.get(digest,digest)))))


def code_hash(path):
    actual=sha256(path)
    actual=CAMERA_ALIGNMENT_COMPAT.get(actual,actual)
    return alias(DEFAULT_VIDEO_PREPARATION.get(actual,actual))
