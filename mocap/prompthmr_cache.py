"""Persistent PromptHMR downloads; inference intermediates stay per generation."""
from pathlib import Path
import itertools
import json
import os
import shutil
import uuid

from .paths import HOME
from .result_artifacts import file_stat
from .storage import atomic_json, sha256

# The installed torchvision DEFAULT weights (the hash prefix is in its URL).
DEEPLAB = 'deeplabv3_resnet50_coco-cd0a2569.pth'
DEEPLAB_BYTES = 168312152
DEEPLAB_SHA256 = 'cd0a25694c4a0f7106b38f4938bf90a874f2f241cc410b8f63c7024399538f06'

# Only these reviewed fixed-camera-equivalent revisions reuse the preceding
# identity. Moving-camera preparation explicitly uses the actual code hashes.
# Any future pipeline edit invalidates normally until separately reviewed.
PIPELINE_CACHE_ONLY = {
    '062f3d4f4e79fb8b4998257f73bf69a916a31c4138b31622774c5b64d791ad85':
    'b3098bbc038f9f5e25c9b9e96c9ec4fa2116226f74c645089bd328014f024e7d',
    'd1075279956f9443c3ff80694a9388fc9e1f2d74b3af5f9dab0714c50c2a7687':
    'b3098bbc038f9f5e25c9b9e96c9ec4fa2116226f74c645089bd328014f024e7d',
    # Resource Safety wording only; no fixed-camera inference changes.
    '82b1d570030f4858683064d10a214be1ded4b1d93de190d8971ad0847ac5314e':
    'b3098bbc038f9f5e25c9b9e96c9ec4fa2116226f74c645089bd328014f024e7d',
}


# The opted-out video command is byte-for-byte unchanged by the optional RIFE branch.
DEFAULT_VIDEO_PREPARATION = {
    'c10d084216bf4313650407d8ad416de8aa02f809b398cef75849e7c30f3d883d':
    '82b1d570030f4858683064d10a214be1ded4b1d93de190d8971ad0847ac5314e',
}


# FastCam routing and reusable intermediates preserve the prior RIFE pipeline.
FASTCAM_BASELINE = {
    # The added Original FPS route uses its own actual source fingerprints.
    '73b7277877ebc11aa64bf72a33b30769ca690bbd95ae06e7cbb913f62afdbd43':
    'c10d084216bf4313650407d8ad416de8aa02f809b398cef75849e7c30f3d883d',
    '443697253bbe9512f15e004ea9848465a1d0dc58d6dad459f41c0ba9b2c32a3f':
    'c10d084216bf4313650407d8ad416de8aa02f809b398cef75849e7c30f3d883d',
    '489b0a8a470941b9802c7b933a459cbe3d0251e6b4cbfd5b9c5862051ab4ff59':
    'c10d084216bf4313650407d8ad416de8aa02f809b398cef75849e7c30f3d883d',
    'e737a47bdd5b568bc444b94c00415362c69d52898ac33575f6e3da70cc6a5d71':
    'c10d084216bf4313650407d8ad416de8aa02f809b398cef75849e7c30f3d883d',
}


def rife_video_code_hash(path):
    digest = sha256(path)
    return FASTCAM_BASELINE.get(digest, digest) if path.name == 'prompthmr_pipeline.py' else digest


def default_video_code_hash(path):
    digest = rife_video_code_hash(path)
    return DEFAULT_VIDEO_PREPARATION.get(digest, digest) if path.name == 'prompthmr_pipeline.py' else digest


def inference_code_hash(path):
    digest = default_video_code_hash(path)
    return PIPELINE_CACHE_ONLY.get(digest, digest) if path.name == 'prompthmr_pipeline.py' else digest


POSE_FILES = ('input.mp4', 'media.json', 'camera-motion.pkl')


def write_pose_receipt(work, pose_key):
    stamps = {name: file_stat(work / name) for name in POSE_FILES}
    atomic_json(work / 'pose-ready.json', dict(key=pose_key, outputs=stamps))


def verified_pose(work, pose_key):
    try:
        receipt = work / 'pose-ready.json'
        if receipt.resolve().parent != work.resolve() or receipt.stat().st_size > 4096:
            return False
        stamps = {}
        for name in POSE_FILES:
            path = work / name
            if path.resolve().parent != work.resolve():
                return False
            stamps[name] = file_stat(path)
        return json.loads(receipt.read_text(encoding='utf-8')) == dict(key=pose_key, outputs=stamps)
    except (OSError, ValueError):
        return False


def reuse_pose(work, pose_key):
    if verified_pose(work, pose_key):
        return True
    for source in child_directories(work.parent, 512):
        if source == work or not source.name.startswith(pose_key) or not verified_pose(source, pose_key):
            continue
        stamps = {name: file_stat(source / name) for name in POSE_FILES}
        for name in POSE_FILES:
            target = work / name
            temporary = target.with_name(f'{target.name}.{uuid.uuid4().hex}.tmp')
            try:
                try:
                    os.link(source / name, temporary)
                except OSError:
                    shutil.copy2(source / name, temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        if not verified_pose(source, pose_key) or any(file_stat(work / k) != v for k, v in stamps.items()):
            raise ValueError('Cached PromptHMR pose changed during reuse. Previous motion was preserved.')
        write_pose_receipt(work, pose_key)
        return True
    return False


def valid_deeplab(path):
    try:
        return path.is_file() and path.stat().st_size == DEEPLAB_BYTES and sha256(path) == DEEPLAB_SHA256
    except OSError:
        return False


def child_directories(parent, limit):
    try:
        with os.scandir(parent) as entries:
            for entry in itertools.islice(entries, limit):
                try:
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False) and path.resolve().is_relative_to(parent.resolve()):
                        yield path
                except OSError:
                    continue
    except OSError:
        return


def legacy_checkpoints(work, home):
    """Bound the search to known generation layouts, never walk project payloads."""
    yield work / 'torch-cache/hub/checkpoints' / DEEPLAB
    parents = [work.parent]
    projects = home / 'projects'
    parents.extend(project / 'prompthmr/inference' for project in child_directories(projects, 512))
    remaining = 512
    seen = set()
    for parent in parents:
        parent = parent.resolve()
        if parent in seen or not parent.is_dir():
            continue
        seen.add(parent)
        for generation in child_directories(parent, remaining):
            if remaining <= 0:
                return
            remaining -= 1
            yield generation / 'torch-cache/hub/checkpoints' / DEEPLAB


def configure_downloads(work, *, home=HOME):
    """Reuse validated old weights without moving/deleting any project files."""
    import torch
    work, home = Path(work).resolve(), Path(home).resolve()
    cache = home / 'cache/prompthmr'
    torch_home = cache / 'torch'
    hub = torch_home / 'hub'
    target = hub / 'checkpoints' / DEEPLAB
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not valid_deeplab(target):
            raise ValueError('PromptHMR shared DeepLab cache failed SHA-256 verification: ' + str(target))
    else:
        remaining_checks = 4  # Bound legacy hashing to about 642 MiB.
        for source in legacy_checkpoints(work, home):
            try:
                if source.stat().st_size != DEEPLAB_BYTES:
                    continue
            except OSError:
                continue
            if remaining_checks == 0:
                break
            remaining_checks -= 1
            if not valid_deeplab(source):
                continue
            temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.tmp')
            try:
                try:
                    os.link(source, temporary)
                except OSError:
                    shutil.copy2(source, temporary)
                if not valid_deeplab(temporary):
                    continue
                # Another worker may have populated the shared cache meanwhile.
                if target.exists():
                    if not valid_deeplab(target):
                        raise ValueError('PromptHMR shared DeepLab cache changed during reuse.')
                else:
                    os.replace(temporary, target)
                print('PromptHMR: reused SHA-256 verified DeepLab weights from an existing project.', flush=True)
                break
            finally:
                temporary.unlink(missing_ok=True)
    os.environ.update(TORCH_HOME=str(torch_home), HF_HOME=str(cache / 'hf'))
    # Override any previously initialized torch.hub directory as well as env.
    torch.hub.set_dir(str(hub))
    print('PromptHMR: shared model download cache: ' + str(hub), flush=True)
    return hub
