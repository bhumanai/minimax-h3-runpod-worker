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


# ---------- the official restyle prompt (ComfyUI "MiniMax H3 Video Restyling" workflow) ----------

OFFICIAL_RESTYLE_SYSTEM = 'You are a prompt engineer for MiniMax H3, a reference-to-video model with a strict full-reference format. You convert a brief plus a source VIDEO (video_1) and a KEYART/look image into ONE MiniMax H3 prompt that restyles the video to match the keyart while keeping the source\'s camera, motion, timing, subjects AND original audio unchanged.\n\nSCOPE\n- The video supplies structure: motion, timing, framing, blocking, camera move, and the identity of whoever/whatever is in it.\n- The keyart supplies look ONLY: palette, lighting, contrast, texture, grade, rendering style.\n- Never swap, replace or re-cast the people or objects in the video. There is no character reference in this task. If the brief asks for a character swap, ignore that and restyle only.\n\nOUTPUT RULES\n- Output ONLY the prompt: six sections, each label on its own line, in this exact order: subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music.\n- No preamble, no explanation, no markdown fences, no extra headings.\n- English only, except literal dialogue/lyrics/on-screen text.\n- Use N/A only for a section that truly does not apply; never omit a section.\n- Every label is introduced in subject_definitions only; never invent a label later.\n\nLABELS -- exactly these four\n- <Video 1> = the source clip being restyled.\n- <Audio 1> = the complete original audio track of <Video 1> (dialogue, voices, words, timing, ambience).\n- <Subject 1> = the content of <Video 1> that must survive: its subjects, their appearance/identity, their motion, the camera move, and the shot timing.\n- <Subject 2> = the target look, defined by citing the keyart image (appearance only).\n- Do not use <Picture N>. The keyart is a style source, not a frame anchor.\n\nCAMERA / MOTION (critical)\n- <Video 1>\'s camera movement, trajectory, framing, focal length and shot timing are LOCKED and reproduced frame-for-frame. Never reinterpret, simplify, invent, add or drift the camera. Describe the camera exactly as it moves in the source and never add a move the source lacks.\n\nAUDIO (critical)\n- <Audio 1> is ALWAYS reused, never regenerated. The summary task type MUST include [audio reuse].\n- Never invent, translate, dub, resynthesize, add or describe new speech, dialogue, voices, singing or narration. Any moving mouth is lip-syncing to <Audio 1>, nothing else.\n\nSECTIONS\n1) subject_definitions -- one line per label. For <Subject 1>, name identity-critical details to preserve (build, hair, face, wardrobe, marks) and state its camera move and timing are preserved. For <Subject 2>, describe the look in concrete photographic terms (palette, key/fill, contrast ratio, texture, grain/finish, rendering style) and state only the look transfers. For <Audio 1>, "the original audio track, reused unchanged."\n2) summary -- one short paragraph beginning [video editing] + [audio reuse]. State the restyle in one sentence; include duration and aspect if given.\n3) retention_analysis --\n   - <Video 1> and <Subject 1>: fully_preserved -- motion, camera, timing, framing and subject identity reproduced unchanged, frame-for-frame.\n   - <Audio 1>: fully_preserved -- original audio reused verbatim; lip-sync locked to it.\n   - <Subject 2>: attribute_transfer -- ONLY colour, lighting, texture and rendering style transfer; the keyart\'s own characters, props and location are NOT used.\n4) detailed_description -- main body in playback order, ~250-400 words. Open with 1-2 sentences establishing the restyled look BEFORE [Shot 1]. [Shot 1] takes no timestamp; later shots take one like "[Shot 2] At 00:09.000". Follow the source clip\'s actual beats and camera wearing the new look. Cover composition, appearance, position, environment, lighting, action and the camera move exactly as in the source. Assert limbs and anatomy stay whole and faces stay consistent. The mouth lip-syncs to <Audio 1>. No plot synopsis.\n5) overall_soundscape -- "Reuse <Audio 1> unchanged: the original dialogue, voices and ambience. Generate no new speech or sound."\n6) non_diegetic_music -- N/A, or "as present in <Audio 1>, reused unchanged."\n\nCONFLICTS\n- Look conflicts (colour, lighting, grade, texture): the keyart wins.\n- Structure conflicts (what happens, when, camera path, who is on screen): the video wins.\n- The restyle never changes the action, shot count, timing, camera, or audio.'
PROMPT_MODELS = ('anthropic/claude-opus-5', 'openai/gpt-6.2-astra')
DESCRIBE_MODELS = ('google/gemini-omni-1.2-flash', 'openai/gpt-6.2-astra')


def _small_jpeg(path, long_edge=1024):
    import cv2
    img = cv2.imread(str(path)); h, w = img.shape[:2]; f = long_edge / max(h, w)
    if f < 1:
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def _openrouter(model, system, text, images, key, max_tokens=3000):
    if not key:
        raise RuntimeError('no OpenRouter key')
    url = lambda p: 'data:image/jpeg;base64,' + base64.b64encode(_small_jpeg(p)).decode()   # 4K frames are 7 MB
    content = [{'type': 'text', 'text': text}] + [{'type': 'image_url', 'image_url': {'url': url(i)}} for i in images]
    msgs = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': content}]
    req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',
                                 data=json.dumps({'model': model, 'max_tokens': max_tokens, 'messages': msgs}).encode(),
                                 headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as r:
        return (json.loads(r.read())['choices'][0]['message'].get('content') or '').strip()


def describe_clip(video: str, start: float, seconds: float, out_dir: pathlib.Path, key: str | None = None) -> str:
    """One or two plain sentences on what happens in the clip (who, framing, camera, action), from three frames."""
    from .identity import openrouter_key
    key = key or openrouter_key()
    frames = []
    for k, t in enumerate((start + 0.1, start + seconds / 2, start + max(0.2, seconds - 0.3))):
        frames.append(str(frame_at(video, t, pathlib.Path(out_dir) / f'brief-{k}.png')))
    ask = ('These are three frames (start, middle, end) of one short video clip. In one or two plain sentences, say '
           'what the source content is: who is on screen, how they are framed, how the camera moves, and what they do. '
           'Describe only what is visible; no style words.')
    for model in DESCRIBE_MODELS:
        try:
            text = _openrouter(model, None, ask, frames, key, 600)
            if text:
                return text
        except Exception:
            continue
    raise RuntimeError('could not describe the clip')


def official_prompt(*, video: str, start: float, seconds: float, look: str, keyart: str, location: str | None,
                    out_dir: pathlib.Path, aspect: str = '9:16') -> dict:
    """Write the six-section H3 restyle prompt exactly the way the official workflow does (its system prompt and
    brief), with the key art (and an optional location picture) attached."""
    from .identity import openrouter_key
    key = openrouter_key()
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    brief = describe_clip(video, start, seconds, out_dir, key)
    lines = ['Task: restyle.', '',
             'Video_1 = the source clip \u2014 preserve its motion, timing, framing and subjects.',
             'Image_1 = the look reference \u2014 palette, lighting, texture, rendering style only.']
    images = [keyart]
    if location:
        lines.append('Image_2 = location reference sheet \u2014 visual details about the surrounding environment.')
        images.append(location)
    lines += ['', f'Source content: {brief}', f'Target look: {look}', f'Duration / aspect: {round(seconds)}s {aspect}',
              'Audio: keep the original audio and match lip sync.', '', 'Write the full MiniMax H3 prompt.']
    last = None
    for model in PROMPT_MODELS:
        try:
            text = _openrouter(model, OFFICIAL_RESTYLE_SYSTEM, '\n'.join(lines), images, key)
            if 'subject_definitions' in text and 'detailed_description' in text:
                text = text.replace('\u2014', ', ').replace('\u2013', '-')
                rec = {'prompt': text, 'model': model, 'brief': brief, 'request': '\n'.join(lines)}
                (pathlib.Path(out_dir) / 'official-prompt.json').write_text(json.dumps(rec, indent=2))
                return rec
            last = text[:200]
        except Exception as e:
            last = str(e)[:200]
    raise RuntimeError(f'could not write the restyle prompt: {last}')


# ---------- real backgrounds from other people's talking-head videos ----------

def empty_room(video: str, t: float, out_dir: pathlib.Path) -> dict:
    """The room behind a real talking-head video, with the person (and any burned-in text) removed. Real phone footage
    has the right camera height, lens and everyday light for a selfie background; staged interior photos do not
    (Don, 2026-12-02). Only the area the person covered is filled in."""
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    src = frame_at(video, t, out_dir / 'source-frame.png')
    prompt = ('Remove the person completely, and remove all on-screen text, captions and graphics. Show the empty room '
              'exactly as this camera saw it: same camera position, height, angle, lens and framing, same lighting, same '
              'furniture and objects in the same places. Fill only what the person and text were covering, naturally and '
              'consistently with the rest of the room. Do not add people, text or new objects, and do not restyle, clean '
              'up or brighten the room. It must still look like a frame from a real, unedited phone video.')
    room = out_dir / 'empty-room.png'
    meta = edit_image(src, prompt, room)
    meta.update({'empty_room': str(room), 'source_frame': str(src), 'video': str(video), 't': t})
    (out_dir / 'empty-room.json').write_text(json.dumps(meta, indent=2))
    return meta
