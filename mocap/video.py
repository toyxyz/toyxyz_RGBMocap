from __future__ import annotations

import json
import math
from bisect import bisect_left
import shutil
import subprocess
import os
from fractions import Fraction
from pathlib import Path

from .storage import atomic_json, project_key, sha256
from .paths import PROJECTS, ROOT
from .motion_fps import DEFAULT, ORIGINAL, original_unavailable, rate_fields, saved_rate


def executable(name: str) -> str:
    bundled = ROOT / "tools" / "bin" / f"{name}.exe"
    found = str(bundled) if bundled.exists() else shutil.which(name)
    if not found:
        raise RuntimeError("Video tools are missing. Check the app installation.")
    return found


def _probe_frames(path, rate, timeout):
    command = [executable('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_frames',
               '-show_entries', 'frame=best_effort_timestamp_time,duration_time,pkt_duration_time',
               '-of', 'json', str(path)]
    result = subprocess.run(command, check=True, capture_output=True, encoding='utf-8',
                            creationflags=0x08000000, timeout=timeout)
    frames = json.loads(result.stdout)['frames']
    if not frames:
        raise ValueError('The video has no readable frames.')
    points = [float(frame['best_effort_timestamp_time']) for frame in frames]
    if not all(math.isfinite(point) for point in points) or any(b < a for a, b in zip(points, points[1:])):
        raise ValueError('Cannot determine the video frame timestamps.')
    last = frames[-1]
    step = next((float(last[key]) for key in ('duration_time','pkt_duration_time')
                 if last.get(key) not in (None,'N/A')), 1 / rate)
    if not math.isfinite(step) or step <= 0:
        step = 1 / rate
    origin = points[0]
    return origin, [point - origin for point in points], points[-1] - origin + step


def _probe_header(path, timeout):
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    proc = subprocess.run([executable("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                          check=True, capture_output=True, encoding="utf-8", creationflags=0x08000000,
                          timeout=timeout)
    raw = json.loads(proc.stdout)
    stream = next((s for s in raw["streams"] if s["codec_type"] == "video"), None)
    if stream is None:
        raise ValueError("The selected file has no video track.")
    return stream, raw['format']


def _video_seek_offset(video_start, container):
    container_start = container.get('start_time')
    return video_start - float(container_start) if container_start not in (None, 'N/A') else 0.


def video_start_offset(path, *, timeout=None):
    """Read the video start without decoding frames when playback begins."""
    stream, container = _probe_header(path, timeout)
    start = stream.get('start_time')
    return _video_seek_offset(float(start), container) if start not in (None, 'N/A') else 0.


def probe(path: Path, *, include_seek_offset: bool = False, include_rate: bool = False,
          include_frame_times: bool = False, timeout: float | None = None) -> dict:
    stream, container = _probe_header(path, timeout)
    nominal = Fraction(stream.get('r_frame_rate', '0/1').replace('0/0', '0/1'))
    rate = Fraction(stream.get('avg_frame_rate', '0/1').replace('0/0', '0/1')) or nominal
    if rate <= 0:
        raise ValueError('Cannot determine the video frame rate.')
    duration = float(stream['duration']) if stream.get('duration') not in (None,'N/A') else 0.
    count = int(stream['nb_frames']) if stream.get('nb_frames') not in (None,'N/A') else 0
    video_start = float(stream['start_time']) if stream.get('start_time') not in (None,'N/A') else 0.
    points = None
    has_duration = math.isfinite(duration) and duration > 0
    if count <= 0 or not has_duration or (include_frame_times and rate != nominal):
        try:
            video_start, points, duration = _probe_frames(path, float(rate), timeout)
        except subprocess.TimeoutExpired:
            if not has_duration:
                raise
            count = count or round(duration * rate)
        else:
            count = len(points)
    info = {"path": str(path.resolve()), "width": int(stream["width"]), "height": int(stream["height"]),
            "fps": float(rate), "duration": duration, "frames": count,
            "codec": stream["codec_name"], "bytes": path.stat().st_size}
    if include_seek_offset:
        info["seek_offset"] = _video_seek_offset(video_start, container)
    if include_rate:
        info['rate'] = rate
        info['time_base'] = Fraction(stream['time_base'])
    if include_frame_times and points is not None:
        info['frame_times'] = points
    return info


def trim_video_filter(start, end, filters):
    """Trim on the video clock, then start the working clip at zero."""
    return f'setpts=PTS-STARTPTS,trim=start={start:.9f}:end={end:.9f},setpts=PTS-STARTPTS,{filters}'


def frame_time(info, index):
    points = info.get('frame_times')
    if points is not None:
        return points[index] if index < len(points) else info['duration']
    return index / info['fps']


def frame_at_time(info, seconds):
    points = info.get('frame_times')
    if points is None:
        return round(seconds * info['fps'])
    key = bisect_left(points, seconds)
    previous = points[key - 1] if key else 0.
    following = points[key] if key < len(points) else info['duration']
    return key - 1 if key and seconds - previous < following - seconds else key


def original_timing(source, model):
    """Check decoded timestamps on a single CFR lattice, allowing container rounding."""
    info = probe(source, include_rate=True)
    rate = info['rate']
    reason = original_unavailable(model, rate)
    if reason:
        raise ValueError(reason)
    period = 1 / (rate * info['time_base'])
    command = [executable('ffprobe'), '-v', 'error', '-select_streams', 'v:0',
               '-show_frames', '-show_entries', 'frame=best_effort_timestamp',
               '-of', 'compact=p=1:nk=0', str(source)]
    count = 0
    first = previous = 0
    low = high = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding='utf-8',
                          creationflags=0x08000000) as process:
        try:
            for line in process.stdout:
                if not line.startswith('frame|'):
                    continue
                value = line.split('|', 2)[1].partition('=')[2].strip()
                if not value.lstrip('-').isdigit():
                    raise ValueError('Original FPS requires video frame timestamps.')
                pts = int(value)
                if count == 0:
                    first = pts
                drift = (pts-first)*period.denominator-count*period.numerator
                low, high = min(low, drift), max(high, drift)
                if (count and pts <= previous) or high-low > period.denominator:
                    raise ValueError('Original FPS requires constant frame rate video. Select 30 fps (Default) for this clip.')
                previous = pts
                count += 1
            if process.wait() or count < 4:
                raise ValueError('Could not verify Original FPS or the video contains fewer than four frames.')
        finally:
            if process.poll() is None:
                process.kill()
    return rate, count


def original_frames(rate, frames, start, end):
    # Choose the nearest source frame edge when transferring a trim from another grid.
    first = max(0, round(start*rate))
    last = min(frames, round(end*rate))
    if last-first < 4:
        raise ValueError('Select a range containing at least four source frames.')
    return first, last


def write_original_clip(source, target, rate, first, last, cancelled=None):
    count = last-first
    command = [executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-i', str(source),
               '-map', '0:v:0', '-an', '-vf',
               f'trim=start_frame={first}:end_frame={last},settb=expr={1/rate},setpts=N,scale=trunc(iw/2)*2:trunc(ih/2)*2',
               '-frames:v', str(count), '-enc_time_base', str(1/rate), '-r', str(rate), '-fps_mode', 'cfr',
               '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-y', str(target)]
    run_video_command(command, cancelled)
    info = probe(target, include_rate=True)
    if info['frames'] != count or info['rate'] != rate:
        raise ValueError('The prepared video does not match the Original FPS frame grid.')
    return info


def select_preview(project: Path) -> Path:
    source = project / "input.mp4"
    metadata = project / "preview.json"
    target = project / "preview.mp4"
    if target.exists() and metadata.exists():
        try:
            record = json.loads(metadata.read_text(encoding="utf-8"))
            stat = source.stat()
            if record.get("version") == 1 and record.get("source") == [stat.st_size, stat.st_mtime_ns]:
                return target
        except (OSError, ValueError):
            pass
    return source


def run_video_command(command, cancelled=None):
    if cancelled is None:
        return subprocess.run(command, check=True, capture_output=True, creationflags=0x08000000)
    import time
    # File-backed stderr bounds memory for a long encode and avoids pipe stalls.
    import tempfile
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors, creationflags=0x08000000) as process:
            try:
                while process.poll() is None:
                    if cancelled():
                        from .project_save import SaveCancelled
                        raise SaveCancelled('Project save cancelled. The current project was kept.')
                    time.sleep(.05)
                if process.returncode:
                    errors.seek(0)
                    raise ValueError('Could not prepare the project video: '+errors.read(4096).decode('utf-8',errors='replace'))
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()


def ensure_preview(project: Path, cancelled=None) -> Path:
    """Prepare a short-GOP preview during explicit project preparation only.

    Playback itself never starts an encoder. Analysis still uses input.mp4.
    """
    source = project / "input.mp4"
    existing = select_preview(project)
    if existing != source:
        return existing
    info = probe(source)
    if info["width"] <= 1280 and info["height"] <= 720:
        return source
    temporary = project / f"preview.{os.getpid()}.partial.mp4"
    try:
        run_video_command([executable("ffmpeg"), "-hide_banner", "-loglevel", "error", "-i", str(source),
            "-map", "0:v:0", "-an", "-vf", "scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "fastdecode", "-crf", "26",
            "-g", "12", "-keyint_min", "12", "-sc_threshold", "0", "-bf", "0", "-threads", "2",
            "-pix_fmt", "yuv420p", "-y", str(temporary)], cancelled)
        preview = probe(temporary)
        if preview["frames"] != info["frames"] or abs(preview["fps"] - info["fps"]) > .001:
            raise ValueError("Preview frame timing does not match the analysis video")
        temporary.replace(project / "preview.mp4")
        stat = source.stat()
        atomic_json(project / "preview.json", {"version": 1, "source": [stat.st_size, stat.st_mtime_ns],
            "frames": preview["frames"], "fps": preview["fps"], "width": preview["width"], "height": preview["height"],
            "keyframe_interval": 12, "analysis_video_unchanged": True})
    finally:
        temporary.unlink(missing_ok=True)
    return project / "preview.mp4"


def prepare(source: Path, start: float = 0.0, end: float | None = None, motion_tool='gvhmr',
            project=None, cancelled=None, *, rife=False, emit=None, fps_mode=DEFAULT) -> Path:
    from .motion_tools import require_supported_tool
    tool=require_supported_tool(motion_tool)
    if tool.input_setup_only:
        raise ValueError('MAMMA input setup is available, but multi-view reconstruction is not integrated yet.')
    if fps_mode not in (DEFAULT, ORIGINAL):
        raise ValueError('Unknown motion FPS mode.')
    info = probe(source, include_seek_offset=True, include_frame_times=True)
    points = info.pop('frame_times', None)
    corrected_timing = abs(info.pop('seek_offset')) > 1e-6 or bool(points)
    from . import project_workspace as workspace
    if project is None:
        saved_root=PROJECTS/f'{source.stem}_{project_key(source,0,info["duration"])}_project'
        workspace.create(saved_root,source,info,motion_tool)
    elif not (Path(project)/'project.json').exists():
        saved_root=workspace.create(project,source,info,motion_tool)
    else:
        saved_root=workspace.root_for(project)
        if saved_root is None:raise ValueError('Open a model-folder project before reconstructing.')
    saved=workspace.read(saved_root)
    offset=float(saved.get('time_offset',0.))
    end = info['duration']+offset if end is None else min(end, info['duration']+offset)
    if start < offset or end <= start:
        raise ValueError("Check the start and end of the processing range.")
    from .rife_video import recipe
    interpolation = recipe(rife, info['fps']) if fps_mode == DEFAULT else ''
    source_hash = None
    if fps_mode == ORIGINAL:
        rate, source_frames = original_timing(source, motion_tool)
        first, last = original_frames(rate, source_frames, start-offset, end-offset)
        start, end = offset+float(first/rate), offset+float(last/rate)
        source_hash = sha256(source)
        key = workspace.range_key(start, end, rate=rate, frames=(first,last), source_hash=source_hash)
        root = saved_root / motion_tool / 'original' / key
    else:
        rate = Fraction(30)
        root=workspace.model_project(saved_root,motion_tool,saved,fps_mode=DEFAULT)
    if fps_mode == DEFAULT and corrected_timing:
        key = workspace.range_key(start, end)
        suffix = f'-{interpolation}' if interpolation else ''
        root = saved_root / motion_tool / 'clips' / f'{key}-video-clock{suffix}'
    if fps_mode == DEFAULT and (root/'project.json').exists():
        from .people_store import root_for
        root=root_for(root)
        workspace.child(saved_root,root.relative_to(saved_root),motion_tool)
        old=json.loads((root/'project.json').read_text(encoding='utf-8'))
        if old.get('interpolation', '') != interpolation:
            root = saved_root / motion_tool
    if fps_mode == DEFAULT and (interpolation or (root/'project.json').exists()):
        old = json.loads((root/'project.json').read_text(encoding='utf-8')) if (root/'project.json').exists() else {}
        if (old.get('interpolation', '') != interpolation
                or abs(old.get('start', start)-start)>1e-6 or abs(old.get('end', end)-end)>1e-6):
            key = workspace.range_key(start, end)
            suffix = '-video-clock' if corrected_timing else ''
            root = saved_root / motion_tool / 'clips' / (f'{key}{suffix}-{interpolation}' if interpolation else f'{key}{suffix}')
    if motion_tool == 'gemx':
        # Never publish a People group into an existing Native77 result.
        gemx_frames = round((end-start)*30)
        if fps_mode != DEFAULT or not 4 <= gemx_frames <= 1800 or end-start > 60.001:
            raise ValueError('GEM-X requires 4–1,800 frames at 30 fps.')
        key = workspace.range_key(start, end)
        source_hash = sha256(source)
        name = f'{key}-{source_hash[:16]}-{interpolation or "30"}-{gemx_frames}f'
        root = workspace.child(saved_root, f'gemx/discovery/{name}', 'gemx')
    root.mkdir(parents=True, exist_ok=True)
    video = root / "input.mp4"
    manifest_path = root / "project.json"
    if manifest_path.exists():
        from .motion_tools import require_supported_project
        if require_supported_project(root).key != motion_tool:
            raise ValueError('The existing project belongs to a different motion model. Prepare a new project.')
    if video.exists() and manifest_path.exists():
        ensure_preview(root, cancelled)
        workspace.set_active(saved_root,motion_tool,root)
        return root
    temporary = root / "input.partial.mp4"
    resample='fps=30:start_time=0' if motion_tool in ('flowhmr','gemx') else 'fps=30'
    filters = trim_video_filter(start-offset, end-offset, resample+",scale=trunc(iw/2)*2:trunc(ih/2)*2")
    command = [executable("ffmpeg"), "-hide_banner", "-loglevel", "error", "-i", str(source),
               "-map", "0:v:0", "-an", "-vf", filters,
               # FFmpeg can round a half frame up when GEM-X rounds it down.
               *(["-frames:v", str(gemx_frames)] if motion_tool == 'gemx' else []),
               "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-y", str(temporary)]
    if fps_mode == ORIGINAL:
        try:
            output = write_original_clip(source, temporary, rate, first, last, cancelled)
            temporary.replace(video)
        finally:
            temporary.unlink(missing_ok=True)
    elif interpolation:
        from .rife_video import convert
        frames = round((end - start) * 30)
        if frames < 4:
            raise ValueError("Select a range containing at least four frames.")
        convert(source, temporary, start - offset, frames, emit=emit, cancelled=cancelled)
    else:
        run_video_command(command, cancelled)
    if fps_mode == DEFAULT:
        output = probe(temporary)
        if output["frames"] < 4:
            raise ValueError("Select a range containing at least four frames.")
        temporary.replace(video)
    fps = float(rate) if fps_mode == ORIGINAL else 30
    timeline = {"start": start, "step": 1 / fps, "frames": output["frames"]}
    atomic_json(manifest_path, {"version": 1, "source": saved['source'],
        "source_sha256": source_hash or sha256(source), "start": start,
        "end": end, "fps": fps, "frames": output["frames"], "width": output["width"], "height": output["height"],
        "camera": "static", "stages": {}, "pipeline": {"model": motion_tool}, "timeline": timeline,
        **({'gemx_discovery': True} if motion_tool == 'gemx' else {}),
        'workspace_root':os.path.relpath(saved_root,root),
        **({'interpolation': interpolation} if interpolation else {}),
        **(rate_fields(rate) if fps_mode == ORIGINAL else {}),
        **({"original_times": [start + i / fps for i in range(output["frames"])]} if output["frames"] <= 18000 else {})})
    ensure_preview(root, cancelled)
    workspace.set_active(saved_root,motion_tool,root)
    return root


def prepare_people_clip(project: Path, first: int, end: int) -> Path:
    """Slice the scene's prepared frame grid once, shared by every actor.

    Re-decoding the original at its native frame rate can drop a frame and
    desynchronise observations, camera slices and motion at take boundaries.
    """
    from .motion_tools import require_supported_project
    project = Path(project)
    tool = require_supported_project(project).key
    state = json.loads((project / 'project.json').read_text(encoding='utf-8'))
    if not 0 <= first < end <= state['frames']:
        raise ValueError('Invalid person take frame range')
    if first == 0 and end == state['frames']:
        return project
    source = project / 'input.mp4'
    stamp = source.stat()
    identity = dict(version=1, input=[stamp.st_size, stamp.st_mtime_ns],
                    first=first, end=end, model=tool, fps=state['fps'])
    target = project / 'people_media' / f'{first:09d}_{end:09d}'
    video = target / 'input.mp4'
    receipt = target / 'media.json'
    manifest = target / 'project.json'
    if manifest.exists():
        if require_supported_project(target).key != tool:
            raise ValueError('Person take media belongs to a different motion model; its files were preserved.')
    try:
        record = json.loads(receipt.read_text(encoding='utf-8'))
        output = video.stat()
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        if (record['identity'] == identity and record['output'] == [output.st_size, output.st_mtime_ns]
                and saved['frames'] == end-first):
            ensure_preview(target)
            return target
    except (OSError, ValueError, KeyError):
        pass
    target.mkdir(parents=True, exist_ok=True)
    temporary = target / 'input.partial.mp4'
    try:
        if state.get('fps_mode') == ORIGINAL:
            info = write_original_clip(source, temporary, saved_rate(state), first, end)
        else:
            subprocess.run([executable('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-i', str(source),
            '-map', '0:v:0', '-an', '-vf', f'trim=start_frame={first}:end_frame={end},setpts=N/({state["fps"]}*TB)',
            '-frames:v', str(end-first), '-r', str(state['fps']), '-fps_mode', 'cfr', '-c:v', 'libx264', '-preset', 'fast',
            '-crf', '18', '-pix_fmt', 'yuv420p', '-threads', '2', '-y', str(temporary)],
                check=True, capture_output=True, creationflags=0x08000000)
            info = probe(temporary)
        if info['frames'] != end-first or abs(info['fps']-state['fps']) > .001:
            raise ValueError('Person take media does not match its scene frame range')
        temporary.replace(video)
        start = state['start']+first/state['fps']
        child = {**state, 'start': start, 'end': state['start']+end/state['fps'], 'frames': end-first,
                 'stages': {}, 'pipeline': {'model': tool},
                 'timeline': {'start': start, 'step': 1/state['fps'], 'frames': end-first}}
        for key in ('people_root', 'person_id', 'person_preview', 'person_frames'):
            child.pop(key, None)
        from .project_storage import inherit_storage
        inherit_storage(project,target,child)
        child.pop('original_times', None)
        if end-first <= 18000:
            child['original_times'] = [start+i/state['fps'] for i in range(end-first)]
        atomic_json(manifest, child)
        output = video.stat()
        atomic_json(receipt, dict(identity=identity, output=[output.st_size, output.st_mtime_ns]))
        ensure_preview(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
