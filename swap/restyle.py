"""Restyle blueprints: the first frame of the person's own clip, edited to the new look (setting, light, outfit).

The person's real performance (face, hands, timing, voice) stays; only the look changes. An image model edits frame 0
(optionally matching a "look" reference such as a frame from the person's best-looking video), the edit is warped back
onto the original frame's geometry (image models re-frame slightly) and only the changed areas are pasted, so the
person's pose and face stay pixel-true. The video model then carries this blueprint through the clip (mode 'restyle').
"""
from __future__ import annotations

import base64, json, pathlib, subprocess, urllib.request

import numpy as np

EDIT_MODELS = ('google/gemini-nano-banana-2.1',)


def frame_at(video: str, t: float, out: pathlib.Path):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.3f}', '-i', video, '-frames:v', '1', str(out)], check=True)
    return out


def edit_image(src: pathlib.Path, prompt: str, out: pathlib.Path, refs: list[str] = (), key: str | None = None):
    from .identity import openrouter_key
    key = key or openrouter_key()
    url = lambda p: 'data:image/png;base64,' + base64.b64encode(pathlib.Path(p).read_bytes()).decode()
    content = [{'type': 'text', 'text': prompt}, {'type': 'image_url', 'image_url': {'url': url(src)}}]
    content += [{'type': 'image_url', 'image_url': {'url': url(r)}} for r in refs]
    last = None
    for model in EDIT_MODELS:
        body = {'model': model, 'modalities': ['image', 'text'], 'messages': [{'role': 'user', 'content': content}],
                'image_config': {'aspect_ratio': '9:16'}}
        req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            imgs = d['choices'][0]['message'].get('images') or []
            if imgs:
                out.write_bytes(base64.b64decode(imgs[0]['image_url']['url'].split(',', 1)[1]))
                return {'model': model, 'cost': (d.get('usage') or {}).get('cost')}
            last = json.dumps(d)[:300]
        except Exception as e:
            last = str(e)[:300]
    raise RuntimeError(f'image edit failed: {last}')


def register(orig_path: pathlib.Path, edit_path: pathlib.Path, out: pathlib.Path, whole: bool = True):
    """Warp the edit onto the original frame (SIFT + RANSAC homography on the parts that did not change, mainly the
    person). whole=True keeps the full warped edit (a new setting changes nearly every pixel); False pastes only
    changed areas."""
    import cv2
    orig, edit = cv2.imread(str(orig_path)), cv2.imread(str(edit_path))
    H0, W0 = orig.shape[:2]
    edit = cv2.resize(edit, (W0, int(edit.shape[0] * W0 / edit.shape[1])), interpolation=cv2.INTER_LANCZOS4)
    g1, g2 = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY), cv2.cvtColor(edit, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(g1, None); k2, d2 = sift.detectAndCompute(g2, None)
    good = [a for a, b in cv2.BFMatcher().knnMatch(d2, d1, k=2) if a.distance < 0.7 * b.distance]
    info = {'matches': len(good)}
    if len(good) >= 12:
        src = np.float32([k2[a.queryIdx].pt for a in good]); dst = np.float32([k1[a.trainIdx].pt for a in good])
        Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        info['inliers'] = int(inl.sum()) if inl is not None else 0
    else:
        Hm = None
    if Hm is None or info.get('inliers', 0) < 12:
        # A new room leaves too few shared background points; line the face up instead (the person must stay exactly
        # where they are in the real clip, or frame 0 jumps against the guide's motion).
        M = face_fit(edit, orig)
        if M is not None:
            warp = cv2.warpAffine(edit, M, (W0, H0), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
            info['warped'] = 'face'; info['face_scale'] = round(float(np.hypot(M[0, 0], M[1, 0])), 3)
        else:
            warp = cv2.resize(edit, (W0, H0), interpolation=cv2.INTER_LANCZOS4)   # same framing assumed
            info['warped'] = False
    else:
        warp = cv2.warpPerspective(edit, Hm, (W0, H0), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        info['warped'] = True
    if whole:
        cv2.imwrite(str(out), warp)
        return info
    diff = cv2.absdiff(cv2.GaussianBlur(warp, (0, 0), 6), cv2.GaussianBlur(orig, (0, 0), 6)).max(axis=2)
    mask = cv2.morphologyEx((diff > 28).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    alpha = cv2.GaussianBlur(cv2.dilate(mask, np.ones((15, 15), np.uint8)), (0, 0), 8).astype(np.float32)[..., None] / 255
    cv2.imwrite(str(out), (warp * alpha + orig * (1 - alpha)).astype(np.uint8))
    return info


RIGID = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 8, 234, 454, 127, 356, 93, 323]


def face_fit(src_img, dst_img):
    """Similarity transform putting src's face where dst's face is (MediaPipe rigid points), or None."""
    import cv2, mediapipe as mp
    from .shots import _landmarker
    lm = _landmarker(video_mode=False)
    pts = []
    for img in (src_img, dst_img):
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if not r.face_landmarks:
            return None
        h, w = img.shape[:2]
        pts.append(np.float32([[r.face_landmarks[0][k].x * w, r.face_landmarks[0][k].y * h] for k in RIGID]))
    M, _ = cv2.estimateAffinePartial2D(pts[0], pts[1], method=cv2.LMEDS)
    return M


def blueprint(*, video: str, start: float, look: str, out_dir: pathlib.Path, look_refs: list[str] = ()) -> dict:
    """look: plain words for the new setting/light/outfit. look_refs: pictures to match (e.g. the person's best
    video). Returns {'blueprint', 'source_frame', 'edit', ...}."""
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    src = frame_at(video, start, out_dir / 'frame0.png')
    ref_note = (' The first picture sets the framing: keep his head at exactly the same size and position, and the '
                'same crop, as in the first picture. The other picture(s) only set the look (setting, light, colour, '
                'hair and clothing); do not copy their framing or zoom.' if look_refs else '')
    prompt = ('Edit this photo. Keep the same person exactly: same face, same expression, same mouth, same eyes, same '
              'hair, same pose, same hands, same clothing unless told otherwise, same framing, same zoom and camera '
              f'angle. Change only this: {look}.{ref_note} Make it look like a real, unedited phone video frame: '
              'natural skin texture, no beauty filter, no smoothing, realistic light falling on the face. Do not add '
              'people, hands, text or objects in front of the person.')
    raw = out_dir / 'edit-raw.png'
    meta = edit_image(src, prompt, raw, list(look_refs))
    bp = out_dir / 'blueprint.png'
    meta.update(register(src, raw, bp, whole=True))
    meta.update({'blueprint': str(bp), 'source_frame': str(src), 'look': look, 'prompt': prompt})
    (out_dir / 'blueprint.json').write_text(json.dumps(meta, indent=2))
    return meta


def vfx_prompt(look: str) -> str:
    return ('vfx_edit: ' + look + ', while preserving the person exactly: their face, identity, hair, expressions, '
            'eye and mouth movements, hand gestures, body motion, timing, framing and camera movement, transforming '
            'the source video to match <Picture 1>, a guide frame of this clip with the edit already applied.')
