"""Identity packs: everything the system needs about one person, built once and reused for every swap.

From a video it picks the sharpest front, left-turned and right-turned frames and crops them head and
shoulders (face large in frame). From photos it crops each around the face. A vision model writes the
appearance description used in the swap prompt (falls back to a description you pass in)."""
from __future__ import annotations

import base64, json, os, pathlib, subprocess, urllib.request

import cv2
import numpy as np

YUNET_URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
DESCRIBE_MODELS = ('google/gemini-omni-1.2-flash', 'openai/gpt-6.2-astra')   # the first thinks before answering


def _detector(w, h, cache=pathlib.Path.home() / '.cache/bhuman-swap'):
    cache.mkdir(parents=True, exist_ok=True)
    model = cache / 'yunet.onnx'
    if not model.exists():
        urllib.request.urlretrieve(YUNET_URL, model)
    return cv2.FaceDetectorYN.create(str(model), '', (w, h), 0.7, 0.3, 5000)


def _face_crop(img, box):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    half = 1.6 * h
    x0, y0 = int(max(0, cx - 0.8 * half)), int(max(0, cy - 0.9 * half))
    x1, y1 = int(min(img.shape[1], cx + 0.8 * half)), int(min(img.shape[0], cy + 1.1 * half))
    return img[y0:y1, x0:x1]


def pick_from_video(path, skip_seconds=0.0):
    """Returns {'front'|'left'|'right': (crop, seconds, sharpness, yaw)} for the sharpest frame of each pose."""
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    det, rows, i = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % 5 == 0 and i / fps >= skip_seconds:
            if det is None:
                det = _detector(f.shape[1], f.shape[0])
            _, faces = det.detect(f)
            if faces is not None and len(faces):
                b = max(faces, key=lambda r: r[-1])
                x, y, w, h = b[:4].astype(int)
                face = f[max(0, y):y + h, max(0, x):x + w]
                if face.size:
                    sharp = cv2.Laplacian(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                    le, re, nose = b[4:6], b[6:8], b[8:10]
                    yaw = ((nose[0] - le[0]) - (re[0] - nose[0])) / w
                    rows.append((i, i / fps, sharp, yaw, (x, y, w, h)))
        i += 1
    bands = {'front': (-0.03, 0.03), 'left': (-0.3, -0.07), 'right': (0.07, 0.3)}
    picks = {}
    for name, (lo, hi) in bands.items():
        c = [r for r in rows if lo <= r[3] <= hi]
        if c:
            picks[name] = max(c, key=lambda r: r[2])
    out = {}
    cap = cv2.VideoCapture(str(path))
    for name, (idx, t, sharp, yaw, box) in picks.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            out[name] = (_face_crop(f, box), t, sharp, yaw)
    return out


def crop_photo(path):
    img = cv2.imread(str(path))
    _, faces = _detector(img.shape[1], img.shape[0]).detect(img)
    if faces is None or not len(faces):
        raise ValueError(f'no face found in {path}')
    b = max(faces, key=lambda r: r[-1])
    return _face_crop(img, b[:4].astype(int))


def openrouter_key():
    if os.environ.get('OPENROUTER_API_KEY'):
        return os.environ['OPENROUTER_API_KEY']
    r = subprocess.run(['gcloud', 'secrets', 'versions', 'access', 'latest', '--secret', 'openrouter-api-key',
                        '--project', 'marine-balm-367219'], capture_output=True, text=True)
    if r.stdout.strip():
        return r.stdout.strip()
    # The gcloud login expires; the Speakeasy env file carries the same account's key (2026-12-02).
    env = pathlib.Path.home() / 'BHuman/Speakeasy/.env.local'
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith('OPENROUTER_API_KEY='):
            return line.split('=', 1)[1].strip().strip('"\'') or None
    return None


def describe(image_path, models=DESCRIBE_MODELS):
    key = openrouter_key()
    if not key:
        return None
    b64 = base64.b64encode(pathlib.Path(image_path).read_bytes()).decode()
    prompt = ('Describe this person for a video character swap, as one noun phrase that completes '
              '"<Subject 1> is the ...". Include apparent age range, gender presentation, hair (length, texture, colour), facial '
              'hair, skin tone, eye colour if visible, distinctive features, and clothing. No names, no opinions, no background. '
              'Example: "woman in her mid-30s with long wavy light-brown hair, light skin, hazel eyes, wearing a cream knit sweater". '
              'Reply with the phrase only.')
    for model in models:
        body = {'model': model, 'max_tokens': 1500, 'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}}]}]}
        req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                text = (json.loads(r.read())['choices'][0]['message'].get('content') or '').strip().strip('".')
        except Exception:
            continue
        for article in ('a ', 'an ', 'the '):
            if text.lower().startswith(article):
                text = text[len(article):]
        if text:
            return text[0].lower() + text[1:]
    return None


def build(name, out_dir, video=None, photos=(), description=None, voice_id=None, skip_seconds=0.0):
    out = pathlib.Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    refs, source = [], {}
    if video:
        for pose, (crop, t, sharp, yaw) in pick_from_video(video, skip_seconds).items():
            p = out / f'{pose}.png'; cv2.imwrite(str(p), crop); refs.append(p.name)
            source[pose] = {'video': str(video), 'seconds': round(t, 2), 'sharpness': round(sharp), 'yaw': round(yaw, 3)}
    for k, ph in enumerate(photos):
        p = out / f'photo{k}.png'; cv2.imwrite(str(p), crop_photo(ph)); refs.append(p.name)
        source[p.stem] = {'photo': str(ph)}
    if not refs:
        raise ValueError('no usable face in the given video or photos')
    refs.sort(key=lambda n: {'front.png': 0, 'left.png': 1, 'right.png': 2}.get(n, 3))
    desc = description or describe(out / refs[0])
    if not desc:
        raise ValueError('no description: pass one, or make the OpenRouter key available')
    pack = {'name': name, 'refs': refs, 'description': desc, 'voice_id': voice_id, 'source': source}
    (out / 'identity.json').write_text(json.dumps(pack, indent=2))
    return pack
