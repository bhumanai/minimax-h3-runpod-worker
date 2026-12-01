"""Shot profiles: pick carrier footage shot the same way as the person's own recording.

Don (2026-12-01): a close handheld selfie should go onto a close handheld selfie, a desk shot onto a desk shot.
Every clip gets a profile measured the same way (face size in frame, where the face sits, head angles and how much
they move, camera shake, which side the light comes from), carriers are ranked by distance to the person's clip
(their own clip may be mirrored), and the best carrier's stretch whose head moves line up with the person's is found.
"""
from __future__ import annotations

import json, pathlib, subprocess
from dataclasses import dataclass, asdict

import numpy as np

from .rhythm import MP_MODEL_URL

MODEL_DIR = pathlib.Path.home() / '.cache/bhuman-swap'


def _landmarker(video_mode=True):
    import urllib.request
    from mediapipe.tasks.python import BaseOptions, vision
    model = MODEL_DIR / 'face_landmarker_v1.task'
    if not model.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MP_MODEL_URL, model)
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE, num_faces=1,
        output_facial_transformation_matrixes=True, min_face_detection_confidence=0.3, min_tracking_confidence=0.3))


def size_of(video):
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                      'stream=width,height', '-of', 'json', video], capture_output=True, text=True).stdout)
    return info['streams'][0]['width'], info['streams'][0]['height']


def track(video: str, fps: int = 30, width: int = 480, cache: pathlib.Path | None = None, mirror: bool = False) -> dict:
    """Per-frame face landmarks (normalised 0-1), head pose (yaw, pitch, roll in degrees), the face's left/right
    light balance and the camera's frame-to-frame shift. Cached as .npz next to `cache` when given."""
    if cache and pathlib.Path(cache).exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    import cv2, mediapipe as mp
    W, H = size_of(video)
    h = int(round(H * width / W / 2) * 2)
    vf = f'fps={fps},scale={width}:{h}' + (',hflip' if mirror else '')
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', video, '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         stdout=subprocess.PIPE)
    lm = _landmarker()
    pts, pose, light, shift, prev, i = [], [], [], [], None, 0
    while True:
        raw = p.stdout.read(width * h * 3)
        if len(raw) < width * h * 3:
            break
        img = np.frombuffer(raw, np.uint8).reshape(h, width, 3)
        grey = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (160, int(160 * h / width))).astype(np.float32)
        shift.append(float(np.hypot(*cv2.phaseCorrelate(prev, grey)[0])) / 160 if prev is not None else 0.0)
        prev = grey
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), int(i * 1000 / fps))
        if r.face_landmarks:
            q = np.array([[a.x, a.y, a.z] for a in r.face_landmarks[0]], np.float32)
            R = np.array(r.facial_transformation_matrixes[0])[:3, :3]
            pose.append([np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))), np.degrees(np.arctan2(R[2, 1], R[2, 2])),
                         np.degrees(np.arctan2(R[1, 0], R[0, 0]))])
            pts.append(q)
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
            def patch(k):
                x, y = int(q[k, 0] * width), int(q[k, 1] * h)
                s = max(2, int(abs(q[152, 1] - q[10, 1]) * h * 0.06))
                return float(lab[max(0, y - s):y + s, max(0, x - s):x + s].mean()) if 0 <= x < width and 0 <= y < h else np.nan
            left, right = patch(50), patch(280)       # left and right cheek (image sides)
            light.append((right - left) / max(1.0, right + left))
        else:
            pts.append(np.full((478, 3), np.nan, np.float32)); pose.append([np.nan] * 3); light.append(np.nan)
        i += 1
    out = {'pts': np.stack(pts), 'pose': np.array(pose, np.float32), 'light': np.array(light, np.float32),
           'shift': np.array(shift, np.float32), 'fps': np.array(fps), 'size': np.array([W, H])}
    if cache:
        np.savez(cache, **out)
    return out


@dataclass
class Profile:
    face_size: float      # face height / frame height (forehead to chin)
    face_x: float         # face centre, 0-1
    face_y: float
    yaw: float            # median head angles, degrees
    pitch: float
    yaw_spread: float     # how much the head turns (std, degrees)
    shake: float          # median camera shift per frame (share of frame width): handheld > tripod
    light: float          # face light balance: + means lit from the image's right
    found: float          # share of frames with a face
    kind: str             # close-selfie / desk-or-webcam / wide

    def mirrored(self) -> 'Profile':
        return Profile(self.face_size, 1 - self.face_x, self.face_y, -self.yaw, self.pitch, self.yaw_spread,
                       self.shake, -self.light, self.found, self.kind)


def kind_of(face_size, shake):
    if face_size >= 0.24:
        return 'close-selfie' if shake >= 0.002 else 'close-tripod'
    if face_size >= 0.12:
        return 'desk-or-webcam'
    return 'wide'


def profile(t: dict) -> Profile:
    pts, pose = t['pts'], t['pose']
    ok = ~np.isnan(pose[:, 0])
    if ok.sum() < 5:
        return Profile(0, 0.5, 0.5, 0, 0, 0, 0, 0, float(ok.mean()), 'no-face')
    p = pts[ok]
    face = np.abs(p[:, 152, 1] - p[:, 10, 1])
    fs = float(np.median(face))
    shake = float(np.median(t['shift'][1:])) if len(t['shift']) > 1 else 0.0
    return Profile(face_size=round(fs, 3), face_x=round(float(np.median(p[:, :, 0].mean(1))), 3),
                   face_y=round(float(np.median(p[:, :, 1].mean(1))), 3),
                   yaw=round(float(np.median(pose[ok, 0])), 1), pitch=round(float(np.median(pose[ok, 1])), 1),
                   yaw_spread=round(float(np.std(pose[ok, 0])), 1), shake=round(shake, 4),
                   light=round(float(np.nanmedian(t['light'][ok])), 3), found=round(float(ok.mean()), 2),
                   kind=kind_of(fs, shake))


def distance(a: Profile, b: Profile) -> float:
    """How differently two clips were shot. 0 = same framing, angle, camera and light."""
    if 'no-face' in (a.kind, b.kind):
        return 99.0
    d = 3.0 * abs(np.log(a.face_size / b.face_size))
    d += abs(a.yaw - b.yaw) / 15 + abs(a.pitch - b.pitch) / 15 + abs(a.yaw_spread - b.yaw_spread) / 20
    d += 2.0 * abs(a.face_x - b.face_x) + 2.0 * abs(a.face_y - b.face_y)
    d += 0.5 * abs(np.log((a.shake + 1e-3) / (b.shake + 1e-3)))
    d += 2.0 * abs(a.light - b.light)
    d += 1.0 if a.kind != b.kind else 0.0
    return round(float(d), 2)


def rank(person: Profile, carriers: dict[str, Profile]):
    """Carriers ordered by how close their shot is to the person's (person's clip may be mirrored)."""
    rows = []
    for name, c in carriers.items():
        straight, flipped = distance(person, c), distance(person.mirrored(), c)
        rows.append((min(straight, flipped), name, flipped < straight))
    return sorted(rows)


def best_window(person: dict, carrier: dict, seconds: float, step: int = 3):
    """The person's stretch and the carrier's stretch whose head yaw/pitch line up best, frame by frame (same fps).
    Returns (cost, person_start_s, carrier_start_s, mean_deg, worst_deg)."""
    fps = int(person['fps'])
    n = int(seconds * fps)
    pp, pc = person['pose'][:, :2].copy(), carrier['pose'][:, :2].copy()
    pp[np.isnan(pp)] = 999; pc[np.isnan(pc)] = -999
    if len(pp) < n or len(pc) < n:
        raise RuntimeError('a clip is shorter than the requested stretch')
    k = 5
    pad = lambda x: np.stack([np.convolve(np.pad(x[:, j], k // 2, mode='edge'), np.ones(k) / k, 'valid') for j in range(2)], 1)
    pp, pc = pad(pp), pad(pc)
    idx = np.arange(len(pp) - n + 1)[:, None] + np.arange(n)[None, :]
    windows = pp[idx]
    best = None
    for cs in range(0, len(pc) - n + 1, step):
        err = np.sqrt(((windows - pc[cs:cs + n][None]) ** 2).sum(-1))
        cost = err.mean(1) + 0.5 * np.percentile(err, 90, axis=1)
        ps = int(cost.argmin())
        if best is None or cost[ps] < best[0]:
            best = (float(cost[ps]), ps / fps, cs / fps, float(err[ps].mean()), float(err[ps].max()))
    return best


def profiles_table(rows):
    return '\n'.join(f"{name:28s} {asdict(p)}" for name, p in rows)
