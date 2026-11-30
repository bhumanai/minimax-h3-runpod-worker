"""Blind realism judge: which of two swaps of the same case looks more like real camera footage.

Frames at the same moments are shown side by side with left/right shuffled; a vision model picks the more
real-looking side for each pair. Face-likeness and lip sync are measured by the gates; this answers the
question they cannot: does it look AI-made."""
from __future__ import annotations

import base64, json, pathlib, random, subprocess, urllib.request

import cv2
import numpy as np

from .identity import _detector, _face_crop, openrouter_key

JUDGE_MODELS = ('openai/gpt-6.2-astra', 'google/gemini-omni-1.2-flash')
QUESTION = ('These are two close crops (head and shoulders) from two AI-edited versions of the same short phone video, side by side. '
            'Judge only realism: which side looks more like real, unedited camera footage of a real person? Look at '
            'skin texture (pores, natural variation, no waxy smoothness), how light falls on the face, hair detail, '
            'teeth and mouth, eyes, and any smeared or synthetic-looking areas in the scene. Ignore who the person is. '
            'Answer with JSON only: {"more_real": "left" or "right", "confidence": 1-5, "reason": "one short sentence"}')


def _face(img):
    """Head-and-shoulders crop, so a background artefact cannot decide a skin-realism vote."""
    _, faces = _detector(img.shape[1], img.shape[0]).detect(img)
    if faces is None or not len(faces):
        return img
    b = max(faces, key=lambda r: r[-1])
    crop = _face_crop(img, b[:4].astype(int))
    return cv2.resize(crop, (int(crop.shape[1] * 640 / crop.shape[0]), 640))


def _frames(video: pathlib.Path, n: int):
    dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(video)],
                               capture_output=True, text=True).stdout.strip())
    out = []
    for t in np.linspace(0.15, 0.85, n) * dur:
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.2f}', '-i', str(video), '-frames:v', '1', '-vf',
                              'scale=704:-2', '-f', 'image2pipe', '-vcodec', 'png', '-'], capture_output=True).stdout
        out.append(_face(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)))
    return out


def _ask(img, key):
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    b64 = base64.b64encode(buf.tobytes()).decode()
    for model in JUDGE_MODELS:
        body = {'model': model, 'max_tokens': 1500, 'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': QUESTION}, {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}}]}]}
        req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                text = json.loads(r.read())['choices'][0]['message'].get('content') or ''
            text = text[text.find('{'):text.rfind('}') + 1]
            d = json.loads(text)
            if d.get('more_real') in ('left', 'right'):
                return d, model
        except Exception:
            continue
    return None, None


def judge(a_dir: pathlib.Path, b_dir: pathlib.Path, n: int = 4, seed: int = 7):
    """a_dir/b_dir: case output folders holding final.mp4. Returns votes and the share of pairs where B won."""
    key = openrouter_key()
    if not key:
        raise RuntimeError('no OpenRouter key')
    fa, fb = _frames(a_dir / 'final.mp4', n), _frames(b_dir / 'final.mp4', n)
    rng = random.Random(seed)
    votes = []
    for k, (x, y) in enumerate(zip(fa, fb)):
        h = min(x.shape[0], y.shape[0])
        x, y = cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h)), cv2.resize(y, (int(y.shape[1] * h / y.shape[0]), h))
        b_left = rng.random() < 0.5
        pair = np.hstack([y, np.full((h, 12, 3), 255, np.uint8), x] if b_left else [x, np.full((h, 12, 3), 255, np.uint8), y])
        d, model = _ask(pair, key)
        if d is None:
            votes.append({'pair': k, 'error': 'no answer'})
            continue
        winner = 'b' if (d['more_real'] == 'left') == b_left else 'a'
        votes.append({'pair': k, 'winner': winner, 'confidence': d.get('confidence'), 'reason': d.get('reason'), 'model': model})
    counted = [v for v in votes if 'winner' in v]
    return {'a': str(a_dir), 'b': str(b_dir), 'b_wins': sum(v['winner'] == 'b' for v in counted), 'pairs': len(counted), 'votes': votes}
