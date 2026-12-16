"""Camera-only inference for the pinned VGGT-1B-Commercial safetensors file.

Single-scene, fixed square input. Keep only the last pair of camera tokens.
No VGGT source checkout or depth, point or tracking heads required.
"""
import numpy as np

SIZE = 518
VERSION = 'commercial-pad518-v1'


def input_geometry(width, height):
    if min(width, height) < 1:
        raise ValueError('Invalid video resolution')
    ratio = 37 / max(width, height)
    w, h = (max(1, round(d * ratio)) * 14 for d in (width, height))
    x, y = (SIZE-w)//2, (SIZE-h)//2
    undo = np.array([[width/w, 0, -x*width/w], [0, height/h, -y*height/h], [0, 0, 1]])
    return (w, h), (x, y), undo


def sample(path, state, indices):
    import cv2
    import io
    from PIL import Image
    import torch
    wh = state['width'], state['height']
    size, offset, undo = input_geometry(*wh)
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        for i in range(state['frames']):
            if not cap.grab():
                raise ValueError(f'Cannot read camera frame {i+1}')
            if i != indices[len(frames)]:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame.shape[:2] != wh[::-1]:
                raise ValueError('Camera frame resolution changed')
            # Match the FlowHMR JPEG sampling convention without writing frames.
            ok, encoded = cv2.imencode('.jpg', frame)
            if not ok:
                raise ValueError('Cannot encode camera frame')
            with Image.open(io.BytesIO(encoded.tobytes())) as im:
                square = Image.new('RGB', (SIZE, SIZE), 'white')
                square.paste(im.convert('RGB').resize(size, Image.Resampling.BICUBIC), offset)
                frames.append(torch.from_numpy(np.array(square)).permute(2, 0, 1))
    finally:
        cap.release()
    return torch.stack(frames), undo


def predict(images, path, low):
    """Stream transformer weights one block at a time in Low Memory mode."""
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    n = len(images)
    weights = {}
    with safe_open(str(path), framework='pt', device='cpu') as src:
        for key in src.keys():
            if key.startswith(('aggregator.', 'camera_head.')):
                v = src.get_tensor(key)
                if key.startswith('aggregator.') and (v.ndim in (2, 4) and key.endswith('.weight')
                        or key.endswith(('.qkv.bias', '.proj.bias', '.fc1.bias', '.fc2.bias'))):
                    v = v.to(dtype)
                weights[key] = v if low else v.cuda()

    def get(key):
        return weights[key].cuda()

    def linear(x, key):
        return F.linear(x, get(key+'.weight'), get(key+'.bias'))

    def norm(x, key, eps=1e-5):
        return F.layer_norm(x, (x.size(-1),), get(key+'.weight'), get(key+'.bias'), eps)

    def mlp(x, key):
        return linear(F.gelu(linear(x, key+'.fc1')), key+'.fc2')

    # Two independent 32-channel rotary embeddings per head, with zero
    # coordinates reserved for the camera token and the four registers.
    axis = torch.arange(1, 38, device='cuda')
    grid = torch.cartesian_prod(axis, axis)
    coords = F.pad(grid, (0, 0, 5, 0))
    rates = 1 / (100 ** (torch.arange(16, device='cuda').float() / 16))
    phase = (coords[..., None] * rates).repeat(1, 1, 2).flatten(1)
    cosine, sine = phase.cos(), phase.sin()

    def rotate(x):
        shaped = x.reshape(1, 16, n, len(coords), 64) if x.size(0) == 1 else x
        a, b = shaped.unflatten(-1, (2, 32)).chunk(2, -1)
        turned = torch.cat((-b, a), -1).flatten(-2)
        return (shaped*cosine + turned*sine).reshape_as(x)

    def block(x, key, eps=1e-5, rotary=False):
        batch, seq, width = x.shape
        qkv = linear(norm(x, key+'.norm1', eps), key+'.attn.qkv')
        q, k, v = qkv.view(batch, seq, 3, 16, width//16).permute(2, 0, 3, 1, 4).unbind()
        if rotary:
            q = rotate(norm(q, key+'.attn.q_norm'))
            k = rotate(norm(k, key+'.attn.k_norm'))
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + linear(attn, key+'.attn.proj') * get(key+'.ls1.gamma')
        return x + mlp(norm(x, key+'.norm2', eps), key+'.mlp') * get(key+'.ls2.gamma')

    x = images.cuda().float() / 255.
    x = (x-x.new_tensor([.485, .456, .406])[:, None, None])/x.new_tensor([.229, .224, .225])[:, None, None]
    p = 'aggregator.patch_embed.'
    with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32, cache_enabled=False):
        x = F.conv2d(x, get(p+'patch_embed.proj.weight'), get(p+'patch_embed.proj.bias'), stride=14)
        x = torch.cat([get(p+'cls_token').expand(n, -1, -1), x.flatten(2).transpose(1, 2)], 1)
        x = x + get(p+'pos_embed')
        x = torch.cat([x[:, :1], get(p+'register_tokens').expand(n, -1, -1), x[:, 1:]], 1)
        for i in range(24):
            x = block(x, p+'blocks.'+str(i), eps=1e-6)
        x = norm(x, p+'norm', 1e-6)[:, 5:]
        prompt = torch.cat([get('aggregator.camera_token'), get('aggregator.register_token')], 2)[0]
        x = torch.cat([torch.cat([prompt[:1], prompt[1:].expand(n-1, -1, -1)]), x], 1)
        for i in range(24):
            x = block(x, f'aggregator.frame_blocks.{i}', rotary=True)
            if i == 23:
                last = x[:, 0].clone()
            x = block(x.flatten(0, 1)[None], f'aggregator.global_blocks.{i}', rotary=True).reshape_as(x)

    head = 'camera_head.'
    tokens = norm(torch.cat([last, x[:, 0]], -1)[None].float(), head+'token_norm')
    del x
    base = F.layer_norm(tokens, (2048,), eps=1e-6)
    pose = get(head+'empty_pose_tokens').expand(1, n, 9)
    for step in range(4):
        embedded = F.silu(linear(pose, head+'embed_pose'))
        shift, scale, gate = linear(embedded, head+'poseLN_modulation.1').chunk(3, -1)
        x = tokens + gate * (base*(1+scale)+shift)
        for i in range(4):
            x = block(x, head+'trunk.'+str(i))
        change = mlp(norm(x, head+'trunk_norm'), head+'pose_branch')
        pose = change if not step else pose + change
    return pose[0].cpu().numpy()


def decode(pose, undo, indices, frames):
    from scipy.spatial.transform import Rotation, Slerp
    if (pose.shape != (len(indices), 9) or not np.isfinite(pose).all()
            or np.any(pose[:, 7:] <= 0) or np.any(pose[:, 7:] >= np.pi)
            or np.any(np.linalg.norm(pose[:, 3:7], axis=1) < 1e-6)):
        raise ValueError('Invalid VGGT Commercial camera predictions')
    r = Rotation.from_quat(pose[:, 3:7])
    t = np.arange(frames)
    rt = np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1))
    rt[:, :3, :3] = (Slerp(indices, r)(t) if len(indices)>1 else r).as_matrix()
    for j in range(3):
        rt[:, j, 3] = np.interp(t, indices, pose[:, j])
    k = np.tile(np.eye(3), (frames, 1, 1))
    for j in range(2):
        k[:, j, 2] = SIZE / 2
        k[:, j, j] = np.interp(t, indices, SIZE / 2 / np.tan(pose[:, 8-j]/2))
    return rt, (undo @ k).astype(np.float32)


def estimate(project, state, interval, path, emit):
    import torch
    from .memory_mode import run
    n = state['frames']
    indices = np.unique(np.r_[np.arange(0, n, interval), n-1])
    images, undo = sample(project/'input.mp4', state, indices)
    with torch.inference_mode():
        pose = run('FlowHMR VGGT-1B-Commercial', lambda low: predict(images, path, low),
                   4.5 + .06*len(indices), emit)
    rt, k = decode(pose, undo, indices, n)
    return dict(camera_RT=rt, RT=rt, RT_vggt=rt, K=k,
                camera_RT_yup=rt @ np.diag([1, -1, -1, 1]).astype(np.float32),
                image_size_hw=[state['height'], state['width']], camera_sampling_interval=interval,
                camera_sample_indices=indices, k_space='original_frame', camera_policy_version=VERSION)
