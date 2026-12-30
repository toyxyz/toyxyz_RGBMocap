"""Optional face reader for Track Face: Google's GNM Head models (GLR landmarks and the GMR mesh regressor, v4)."""
from functools import lru_cache
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .face_data import CHANNELS
from .gnm_to_arkit import arkit, share_lids
from .paths import HOME, ROOT

LOCK = ROOT / 'installer/face-gnm-windows.lock'
# LiteRT reaches the graphics card through Direct3D 12 and needs Microsoft's shader compiler for it. Google's Windows
# package does not contain the two files, so they come from Microsoft's own release.
COMPILER = ('https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/dxc_2026_11_26.zip',
            'c3a3a2ae487b80907671eb2b141749a875fe316f50de228d1bf20eb96374f113')
COMPILER_FILES = ('dxcompiler.dll', 'dxil.dll')
# The landmark model always answers. Above this sigma (a share of its crop) it did not see a face.
UNSURE = .04
# Two frames are of one shot when tiny grey copies of them correlate at least this much. Cuts give .3 and less, fast pans .85 and more.
SAME_SHOT = .5


@lru_cache(maxsize=1)
def tables():
    with np.load(Path(__file__).with_suffix('.npz'), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def missing_models():
    from .models import BY_KEY, GNM_KEYS, ready
    return [BY_KEY[key] for key in GNM_KEYS if not ready(BY_KEY[key])]


def setup(emit):
    """Add the pinned LiteRT runtime to this worker, downloading it the first time."""
    import sys

    from . import face_runtime
    base = HOME / 'cache/face_runtime'
    cache = base / ('gnm-'+face_runtime.sha(LOCK.read_bytes())[:16])
    if not (cache/'packages/ai_edge_litert').is_dir():
        emit('progress', current=0, total=0, message='Preparing the optional GNM face runtime')
        base.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='prepare-', dir=base) as term:
            staging = Path(term)/'runtime'
            staging.mkdir()
            face_runtime.install(LOCK, staging/'packages', '--no-deps')
            with urlopen(COMPILER[0], timeout=60) as response:
                data = response.read(64*1024**2)
            if face_runtime.sha(data) != COMPILER[1]:
                raise ValueError('Shader compiler verification failed.')
            with ZipFile(io.BytesIO(data)) as archive:
                for name in COMPILER_FILES:
                    (staging/'packages/ai_edge_litert'/name).write_bytes(archive.read('bin/x64/'+name))
            try:
                staging.rename(cache)
            except OSError:
                if not (cache/'packages/ai_edge_litert').is_dir():
                    raise
    # After the packages of Face Landmarker, whose numpy and OpenCV stay in use.
    sys.path.append(str(cache/'packages'))


def square(points, more):
    low, high = points.min(0), points.max(0)
    side = float((high-low).max())*(1+more)
    return np.r_[(low+high)/2-side/2, side]


def cut(image, box, size, border, cv2):
    """The square box (left, top, side) of an image, as RGB at size x size. border says what lies outside the image."""
    left, top, side = box
    scale = size/side
    steps = int(1/(2*scale))
    if steps > 1:
        # Average whole blocks first: bilinear sampling skips pixels when the face is far larger than the model's input.
        x, y = max(0, int(left)-steps), max(0, int(top)-steps)
        part = image[y:max(0, int(top+side)+2*steps), x:max(0, int(left+side)+2*steps)]
        height, width = part.shape[0]//steps, part.shape[1]//steps
        if not height or not width:
            return np.zeros((size, size, 3), np.uint8)
        image = cv2.resize(part[:height*steps, :width*steps], (width, height), interpolation=cv2.INTER_AREA)
        left, top, scale = (left-x+.5)/steps-.5, (top-y+.5)/steps-.5, scale*steps
    matrix = np.array([[scale, 0, -left*scale], [0, scale, -top*scale]])
    patch = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=border)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


class Model:
    """One signature of a LiteRT model: numpy arrays in, numpy arrays out."""
    def __init__(self, path, signature, gpu, lite):
        self.model = lite.CompiledModel.from_file(str(path), options=lite.Options(
            hardware_accelerators=lite.HardwareAccelerator.GPU if gpu else lite.HardwareAccelerator.CPU,
            gpu_options=lite.GpuOptions(enforce_f32=True) if gpu else None,
            cpu_options=None if gpu else lite.CpuOptions(num_threads=max(1, min(8, (os.cpu_count() or 2)//2)))))
        self.signature = signature
        self.input = self.model.get_input_tensor_details(signature)
        self.output = self.model.get_output_tensor_details(signature)
        self.inputs = {key: self.model.create_input_buffer_by_name(signature, key) for key in self.input}
        self.outputs = {key: self.model.create_output_buffer_by_name(signature, key) for key in self.output}

    def __call__(self, **arrays):
        for key, array in arrays.items():
            self.inputs[key].write(np.ascontiguousarray(array, np.dtype(self.input[key]['dtype'])))
        self.model.run_by_name(self.signature, self.inputs, self.outputs)
        return {key: buffer.read(int(np.prod(self.output[key]['shape'])), np.dtype(self.output[key]['dtype']))
                .reshape(self.output[key]['shape']) for key, buffer in self.outputs.items()}


class Reader:
    shot, glance = 0, None

    def __init__(self, landmarks, regressor, gpu, lite, cv2):
        self.cv2 = cv2
        self.landmarks = Model(landmarks, 'serving_default', gpu, lite)
        self.regressor = Model(regressor, 'inference_with_camera_to_image', gpu, lite)

    def look(self, image, box):
        """All landmarks in image pixels, and the model's mean sigma as a share of the box."""
        found = self.landmarks(image=cut(image, box, 448, self.cv2.BORDER_CONSTANT, self.cv2)[None])
        points = found['landmarks_pixel'][0].astype(float)*box[2]/448+box[:2]
        spread = found['landmarks_variances']
        return points, float(np.sqrt(np.maximum(spread, 0)).mean())/448

    def locate(self, image, box):
        """The face in a square of the image: MediaPipe's 468 landmarks where GNM sees them, and the face's own square."""
        points, unsure = self.look(image, box)
        for _ in range(2):
            if not np.isfinite(points).all() or np.ptp(points, axis=0).max() < 4:
                return None
            points, unsure = self.look(image, square(points, .2))
        if not np.isfinite(points).all() or np.ptp(points, axis=0).max() < 4 or not unsure <= UNSURE:
            return None
        return points[tables()['landmarks']], square(points, .2)

    def read(self, image, box):
        """GMR's numbers for the face in its square."""
        height, width = image.shape[:2]
        focal = np.hypot(width, height)/2/np.tan(np.radians(30))    # GNM's own guess for an unknown lens
        scale = 252/box[2]
        camera = np.array([[focal*scale, 0, (width/2-box[0])*scale], [0, focal*scale, (height/2-box[1])*scale], [0, 0, 1]], np.float32)
        head = self.regressor(color_image=cut(image, box, 252, self.cv2.BORDER_REPLICATE, self.cv2)[None], camera_to_image=camera[None])
        return np.concatenate([head[name][0].ravel() for name in
                               ('expression.coefficients', 'identity.coefficients', 'rotations.rotmats')])

    def shot_of(self, image):
        """The number of the camera shot this frame belongs to. Call it once for every frame, in order."""
        glance = self.cv2.resize(self.cv2.cvtColor(image, self.cv2.COLOR_BGR2GRAY), (64, 36), interpolation=self.cv2.INTER_AREA).astype(float)
        glance -= glance.mean()
        glance /= max(np.linalg.norm(glance), 1e-6)
        if self.glance is not None and (glance*self.glance).sum() < SAME_SHOT:
            self.shot += 1
        self.glance = glance
        return self.shot

    def find(self, image, previous):
        """The face of a clip without saved person boxes: near the last one, else anywhere in the frame."""
        if previous is not None:
            nose, size = previous
            result = self.locate(image, np.r_[nose-1.1*size, 2.2*size])
            if result is not None and np.linalg.norm(result[0][1]-nose) < max(55, 1.3*size):
                return result
        height, width = image.shape[:2]
        side = max(height, width)
        return self.locate(image, np.array([(width-side)/2, (height-side)/2, side], float))

    def read_clip(self, media, squares, valid, shots, fps, emit):
        """GMR's numbers for every face found. The squares are steadied first: a square that jumps shakes the face read from it."""
        numbers = np.full((*valid.shape, 383+253+36), np.nan, np.float32)
        calm = np.zeros((*valid.shape, 3))
        for slot, mask in enumerate(valid):
            calm[slot, mask] = steady_squares(squares[slot, mask], np.flatnonzero(mask), shots[mask], fps)
        video = self.cv2.VideoCapture(str(media))
        try:
            for frame in range(valid.shape[1]):
                success, image = video.read()
                if not success:
                    raise ValueError(f'Could not decode face tracking frame {frame+1} of {valid.shape[1]}.')
                for slot in np.flatnonzero(valid[:, frame]):
                    numbers[slot, frame] = self.read(image, calm[slot, frame])
                if frame % 15 == 0 or frame == valid.shape[1]-1:
                    emit('progress', current=frame+1, total=valid.shape[1], message='Reading faces')
        finally:
            video.release()
        return numbers


def open_reader(emit, cv2):
    from .models import BY_KEY, GNM_KEYS
    missing = missing_models()
    if missing:
        raise ValueError('Download these models in Model Manager, or set Face Reader to MediaPipe: '
                         +', '.join(model.name for model in missing))
    setup(emit)
    from ai_edge_litert import compiled_model as lite
    emit('progress', current=0, total=0, message='Loading the GNM face models')
    paths = [BY_KEY[key].path for key in GNM_KEYS]
    try:
        reader = Reader(*paths, True, lite, cv2)
        for step in (reader.locate, reader.read):
            step(np.zeros((64, 64, 3), np.uint8), np.array([0., 0., 64.]))
        return reader
    except Exception as error:
        emit('info', message=f'GNM cannot use the graphics card ({error}); reading faces on the processor.')
        return Reader(*paths, False, lite, cv2)


def geometry(expression):
    """The app's contour points on GNM's head at rest with each expression, in MediaPipe's axes."""
    t = tables()
    points = t['rest']+np.einsum('fk,kpc->fpc', expression, t['expression'].astype(np.float32))
    return (points*[1., -1., -1.]).astype(np.float32)


def steady(series, frames, shots, fps, seconds, alike=None, reach=2):
    """GNM reads every frame alone. Average each frame with its neighbours in the same shot, the less the further away they are.
    With alike, a neighbour also counts the less the more its value differs, so that a blink one frame long stays whole."""
    total, weight = series.astype(np.float64), np.ones_like(series, np.float64)
    for apart in range(1, min(reach+1, len(series))):
        beside = (frames[apart:]-frames[:-apart] == apart) & (shots[apart:] == shots[:-apart])
        share = (beside*np.exp(-apart/(fps*seconds))).reshape(-1, *[1]*(series.ndim-1))
        if alike is not None:
            share = share*np.exp(-((series[apart:]-series[:-apart])/alike)**2)
        total[apart:] += share*series[:-apart]
        total[:-apart] += share*series[apart:]
        weight[apart:] += share
        weight[:-apart] += share
    return (total/weight).astype(series.dtype)


def steady_lids(lids, frames, shots, fps):
    """On a blurred or shaking face the lids are read anew on every frame and flicker. Where they turn back and forth all the time they
    follow a slow line, on which a blink that stands alone keeps its shape. Elsewhere, also through many blinks in a row, they are only
    averaged lightly. Columns: eyeBlinkLeft, eyeBlinkRight, then eyeWideLeft, eyeWideRight if wanted: those hold longer than a blink,
    so that whatever is shorter is noise."""
    calm = steady(lids, frames, shots, fps, .1, alike=.25)
    wide = np.array(lids[:, 2:], np.float64)
    size, half = 2*max(1, round(.1*fps))+1, max(5, round(.5*fps))
    near, aside = round(.4*fps), max(1, round(.3*fps))
    for run in np.split(np.arange(len(lids)), np.flatnonzero((np.diff(frames) != 1) | (np.diff(shots) != 0))+1):
        if len(run) < 3:
            continue
        here, place = lids[run].astype(np.float64), (frames[run], shots[run], fps)
        padded = np.pad(here, ((size//2, size//2), (0, 0)), 'edge')
        middle = np.median([padded[i:i+len(run)] for i in range(size)], axis=0)
        wide[run] = middle[:, 2:]
        step = np.diff(here[:, :2].mean(1), prepend=here[:1, :2].mean())
        turns = np.zeros(len(run))
        turns[:-1] = (step[:-1]*step[1:] < 0) & (np.minimum(abs(step[:-1]), abs(step[1:])) > .015)
        share = np.array([turns[max(0, i-half):i+half+1].mean() for i in range(len(run))])
        # Three frames in a row that all turn back a long way are no blink either, however short the burst.
        leap = np.r_[False, (step[:-1]*step[1:] < 0) & (np.minimum(abs(step[:-1]), abs(step[1:])) > .1), False, False]
        burst = np.flatnonzero(leap[:-3] & leap[1:-2] & leap[2:-1])
        near_burst = np.array([(abs(burst-i) <= round(.17*fps)).any() for i in range(len(run))])
        restless = np.maximum(np.clip((share-.2)/.1, 0., 1.), near_burst)[:, None]
        if not restless.any():
            continue
        slow = steady(middle, *place, .1, reach=aside)
        over = (here-slow)[:, :2].min(1)
        alone = np.zeros((len(run), 1))
        edges = np.flatnonzero(np.diff(np.r_[0, over > .1, 0]))
        for start, stop in edges.reshape(-1, 2):
            beside = abs(np.r_[step[max(0, start-near):max(0, start-1)], step[stop+2:stop+1+near]])*fps
            if stop-start <= max(1, .5*fps) and over[start:stop].max() > .2 and len(beside) >= .25*fps and beside.mean() < 1.2:
                alone[max(0, start-1):stop+1] = 1.
        calm[run] += steady(restless, *place, .15, reach=aside)*(slow+(here-slow)*alone-calm[run])
    calm[:, 2:] = np.clip(steady(wide, frames, shots, fps, .05)-1.5*np.clip(calm[:, :2]-.15, 0., 1.)[:, :wide.shape[1]], 0., 1.)
    return calm


def steady_squares(squares, frames, shots, fps):
    middle, side = squares[:, :2]+squares[:, 2:]/2, squares[:, 2:]
    middle, side = (steady(series, frames, shots, fps, .1, reach=max(1, round(.3*fps))) for series in (middle, side))
    return np.concatenate((middle-side/2, side), 1)


def expressions(numbers, frames, shots, fps):
    """GMR's numbers on one person's frames -> (contour points, the 52 values)."""
    expression, identity, rotations = np.split(numbers, (383, 383+253), axis=1)
    points, values = geometry(expression), arkit(expression, identity, rotations, shots=shots).astype(np.float32)
    lids = [i for i, name in enumerate(CHANNELS) if name.startswith(('eyeBlink', 'eyeWide'))]
    blinks = steady_lids(values[:, lids], frames, shots, fps)
    values = steady(values, frames, shots, fps, .05)
    values[:, lids] = blinks
    return steady(points, frames, shots, fps, .05), share_lids(values)
