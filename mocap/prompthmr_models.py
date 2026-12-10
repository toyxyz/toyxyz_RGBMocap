"""Pinned PromptHMR files; existing licensed body assets are shared."""

CAMCALIB_KEY = 'phmr_camcalib_sa_biased_l2'
SPEC_ARCHIVE_NAME = 'spec-github-data.zip'
SPEC_ARCHIVE_ENTRY = 'data/camcalib/checkpoints/camcalib_sa_biased_l2.ckpt'
SPEC_ARCHIVE_PAGE = 'https://drive.google.com/file/d/1o4-ilb3GF7CqH0LWI6RE7fRWQ6qEyDzE/view'
# Released by SPEC in scripts/prepare_data.sh. Pin the ZIP and the model it contains.
SPEC_ARCHIVE = {
    'url': 'https://drive.usercontent.google.com/download?id=1o4-ilb3GF7CqH0LWI6RE7fRWQ6qEyDzE&export=download&confirm=t',
    'bytes': 996842779,
    'sha256': '19fd70cada96c3f69f7047f21ca079425a4d1f50ccedaa25174267bb5fd70bb5',
}

ASSETS = ({'key': 'phmr_checkpoint',
  'name': 'Image Motion / PromptHMR',
  'relative': 'prompthmr/pretrain/phmr/checkpoint.ckpt',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1uQwMCkkqtyQIwuBeWwE83XcOlISKbTHB',
  'minimum_bytes': 2298622395,
  'expected_sha256': 'a3ef04ef8a12c3068682b03c62c95f8959cd8554424e105c63bf97f6c8e97e99'},
 {'key': 'phmr_config',
  'name': 'PromptHMR Image Configuration',
  'relative': 'prompthmr/pretrain/phmr/config.yaml',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1P3EEmBDeRRORhBkUhwPZclZxd7U3Z-yo',
  'minimum_bytes': 346,
  'expected_sha256': '31142aaac12a7ef60adba77c85addffad1ea466a6555717b24c3fbed079a2447'},
 {'key': 'phmr_video',
  'name': 'Video Motion / PromptHMR',
  'relative': 'prompthmr/pretrain/phmr_vid/prhmr_release_002.ckpt',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1ArARc4hMpxSSZc0r6JIpXPFkzR6c8uEB',
  'minimum_bytes': 165618162,
  'expected_sha256': 'e40f6318073becc10238f2fdaed7b2523d0b90e45d4f1ffe078e8fcc8d765785'},
 {'key': 'phmr_video_config',
  'name': 'PromptHMR Video Configuration',
  'relative': 'prompthmr/pretrain/phmr_vid/prhmr_release_002.yaml',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1t282bZ_VmTSmB4GnivJRyVhLIsvhyscx',
  'minimum_bytes': 1854,
  'expected_sha256': '58cd9c28907e31cd1757c9282e5b75ceb00a6ac54facadee03dae5a4a0725fd9'},
 {'key': 'phmr_keypoint_rcnn_5ad38f',
  'name': 'PromptHMR / keypoint_rcnn_5ad38f.pkl',
  'relative': 'prompthmr/pretrain/keypoint_rcnn_5ad38f.pkl',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1KyOwvTE51wel2t-eKnBKdUGju_jHaMpN',
  'minimum_bytes': 490574901,
  'expected_sha256': 'e6118384ba2858dfabae1239f8036d13a46a37bc72d4647f598bd7241ba0840d'},
 {'key': 'phmr_sam2_hiera_tiny',
  'name': 'PromptHMR / sam2_hiera_tiny.pt',
  'relative': 'prompthmr/pretrain/sam2_hiera_tiny.pt',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1WndLgBhxrB3JIo9Zp2hZqqEUEedJ8VSe',
  'minimum_bytes': 155906050,
  'expected_sha256': '65b50056e05bcb13694174f51bb6da89c894b57b75ccdf0ba6352c597c5d1125'},
 {'key': 'phmr_J_regressor_h36m',
  'name': 'PromptHMR / J_regressor_h36m.npy',
  'relative': 'prompthmr/body_models/J_regressor_h36m.npy',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1gfJohwV63O9cvCo9oHWtQgilEqoBBsg1',
  'minimum_bytes': 937168,
  'expected_sha256': 'c655cd7013d7829eb9acbebf0e43f952a3fa0305a53c35880e39192bfb6444a0'},
 {'key': 'phmr_smpl_mean_params',
  'name': 'PromptHMR / smpl_mean_params.npz',
  'relative': 'prompthmr/body_models/smpl_mean_params.npz',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1O1--UkEFxCH8IwsYecdFuhjSVH0LlA7x',
  'minimum_bytes': 1310,
  'expected_sha256': '6fd6dd687800da946d0a0492383f973b92ec20f166a0b829775882868c35fcdd'},
 {'key': 'phmr_smplx2smpl_joints',
  'name': 'PromptHMR / smplx2smpl_joints.npy',
  'relative': 'prompthmr/body_models/smplx2smpl_joints.npy',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '14wB62zX-OMF98xQegYsKEEi84W8gA9D0',
  'minimum_bytes': 1382828,
  'expected_sha256': '49864006d20c5205d7b30697db01744f3a56faf787c1cea748b25895e4b16ab2'},
 {'key': 'phmr_smplx2smpl',
  'name': 'PromptHMR / smplx2smpl.pkl',
  'relative': 'prompthmr/body_models/smplx2smpl.pkl',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1B9LtDH_mMWJZn5P2QnG_3PeQtHSIKOPg',
  'minimum_bytes': 578019251,
  'expected_sha256': 'c1d912d121ad98132e4492d8e7a0f1a8cf4412811e14a7ef8cb337bb48eef99e'},
 {'key': CAMCALIB_KEY,
  'name': 'PromptHMR / camcalib_sa_biased_l2.ckpt',
  'relative': 'prompthmr/pretrain/camcalib_sa_biased_l2.ckpt',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1t4tO0OM5s8XDvAzPW-5HaOkQuV3dHBdO',
  'minimum_bytes': 301310109,
  'expected_sha256': 'e4480cdd546ff8322978ef76e93c7a70a7d5e82c1390cbdd7a95473ac4595b48'},
 {'key': 'phmr_vitpose_h_coco_25',
  'name': 'PromptHMR / vitpose-h-coco_25.pth',
  'relative': 'prompthmr/pretrain/vitpose-h-coco_25.pth',
  'url': 'https://github.com/yufu-wang/PromptHMR',
  'drive_id': '1ZprPoNXe_f9a9flr0RhS3XCJBfqhFSeE',
  'minimum_bytes': 2549009242,
  'expected_sha256': '72dbd9d9a7b708dfc3acb004ae3c44145cc94378a0693d64e6c86ba57c3afb2f'})
LINKS = {'phmr_checkpoint': 'data/pretrain/phmr/checkpoint.ckpt',
 'phmr_config': 'data/pretrain/phmr/config.yaml',
 'phmr_keypoint_rcnn_5ad38f': 'data/pretrain/sam2_ckpts/keypoint_rcnn_5ad38f.pkl',
 'phmr_sam2_hiera_tiny': 'data/pretrain/sam2_ckpts/sam2_hiera_tiny.pt',
 'phmr_J_regressor_h36m': 'data/body_models/J_regressor_h36m.npy',
 'phmr_smpl_mean_params': 'data/body_models/smpl_mean_params.npz',
 'phmr_smplx2smpl_joints': 'data/body_models/smplx2smpl_joints.npy',
 'phmr_smplx2smpl': 'data/body_models/smplx2smpl.pkl',
 CAMCALIB_KEY: 'data/pretrain/camcalib_sa_biased_l2.ckpt',
 'phmr_vitpose_h_coco_25': 'data/pretrain/vitpose-h-coco_25.pth',
 'smplx': 'data/body_models/smplx/SMPLX_NEUTRAL.npz',
 'smpl': 'data/body_models/smpl/SMPL_NEUTRAL.pkl',
 'phmr_video': 'data/pretrain/phmr_vid/prhmr_release_002.ckpt',
 'phmr_video_config': 'data/pretrain/phmr_vid/prhmr_release_002.yaml'}
KEYS = tuple(LINKS)
GEO_CALIB_KEY = 'pear_geocalib'
CAMERA_ASSETS = (
 dict(key='phmr_droidcalib',name='Moving Camera / DroidCalib',relative='prompthmr/pretrain/droidcalib.pth',
      url='https://github.com/boschresearch/DroidCalib',minimum_bytes=16049525,
      download_url='https://raw.githubusercontent.com/boschresearch/DroidCalib/9a7174ae66c4dc4be4abdb5f6a819f1c0586a90d/droidcalib.pth',
      expected_sha256='67c5b78f727fb5ea7a6bf31fafe2f20c8982a56ca0b4f880ab46769a244b0a6f'),
 dict(key='phmr_metric3d',name='Moving Camera / Metric3D ViT-Large',relative='prompthmr/pretrain/metric_depth_vit_large_800k.pth',
      url='https://huggingface.co/JUGGHM/Metric3D',minimum_bytes=1647972663,
      download_url='https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_large_800k.pth',
      expected_sha256='15328ffc42b528b95f188687418f6f03b3f123eb34ccdbd686c112abbea6d972'),
)
CAMERA_LINKS={'phmr_droidcalib':'data/pretrain/droidcalib.pth'}
CAMERA_KEYS=tuple(a['key'] for a in CAMERA_ASSETS)
ASSETS += CAMERA_ASSETS


def required_keys(options):
    keys = KEYS
    if options.get('gravity') == 'geocalib':
        keys = tuple(key for key in keys if key != CAMCALIB_KEY) + (GEO_CALIB_KEY,)
    if options.get('camera') == 'moving':
        keys += CAMERA_KEYS
    return keys


INSTRUCTIONS = {a["key"]: "Review the official PromptHMR non-commercial license. Download the exact file from the official source, then Import it into this row. Google Drive may require a manual browser download." for a in ASSETS}
INSTRUCTIONS.update({key:'Optional: required only for Moving Camera (DroidCalib + Metric3D). Run Setup_PromptHMR.cmd and choose camera support. Download/Import the exact verified file. Fixed Camera does not require it.' for key in CAMERA_KEYS})
INSTRUCTIONS[CAMCALIB_KEY] = (
    '1. Try the original PromptHMR Google Drive link for the checkpoint.\n'
    '2. If access fails, download spec-github-data.zip from the official SPEC archive link. '
    'Open the ZIP and extract the checkpoint at the path shown below.\n'
    '3. Click Import in this row and select the .ckpt file.\n'
    'Required for the SPEC camera choices. GeoCalib camera choices use Scene Gravity / GeoCalib.\n'
    'Review the PromptHMR and SPEC license terms before using the checkpoint.'
)


def receive_camcalib_from_spec(model, part, progress):
    """Extract the verified checkpoint from SPEC's official ZIP."""
    import shutil
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    from tools.pinned_download import download
    from .paths import HOME
    from .storage import sha256

    if progress:
        progress('progress', current=0, total=0,
                 message='PromptHMR download failed. Trying the official SPEC ZIP.')
    archive = download(HOME / 'cache/prompthmr-downloads', 'spec-github-data', SPEC_ARCHIVE,
                       filename=SPEC_ARCHIVE_NAME, allowed_hosts={'drive.usercontent.google.com'})
    with ZipFile(archive) as data, TemporaryDirectory(dir=part.parent) as folder:
        entries = [entry for entry in data.infolist() if entry.filename == SPEC_ARCHIVE_ENTRY]
        if len(entries) != 1 or entries[0].file_size != model.minimum_bytes:
            raise ValueError('The official SPEC ZIP does not contain the expected CamCalib checkpoint.')
        if progress:
            progress('progress', current=0, total=0, message='Extracting ' + model.path.name)
        extracted = Path(folder) / model.path.name
        with data.open(entries[0]) as source, extracted.open('xb') as output:
            shutil.copyfileobj(source, output, 1024**2)
        checksum = sha256(extracted)
        if checksum != model.expected_sha256:
            raise ValueError('The SPEC CamCalib checkpoint checksum does not match.')
        extracted.replace(part)
    archive.unlink(missing_ok=True)
    return SPEC_ARCHIVE['url'], checksum
