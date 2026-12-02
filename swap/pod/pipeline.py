"""Runs on the GPU pod: analyse -> clean -> render windows with gates and retries -> assemble -> lip pass ->
final gates -> manifest. Usage: /opt/ls/bin/python -m swap.pod.pipeline job.json

job.json: {"case", "source", "start", "duration"?, "speech"?, "identity": {"name", "refs": [...], "description"},
           "seed", "out", "gpu_usd_per_hour"}
"""
from __future__ import annotations

import json, os, shutil, subprocess, sys, time, urllib.request, uuid
from pathlib import Path

import cv2
import numpy as np

from swap import gates, recipe, windows
from swap.prompt import build_prompt, build_head_prompt

COMFY = 'http://127.0.0.1:8188'
COMFY_IN, COMFY_OUT = Path('/comfyui/input'), Path('/comfyui/output')
LATENTSYNC = Path('/root/LatentSync')
LS_PY = '/opt/ls/bin/python'


def to_json(o):
    """numpy scalars/arrays (shot flags, sizes) become plain JSON values."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'{type(o).__name__} is not JSON serializable')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------- media io ----------
def probe(path):
    from swap.media import display_size        # displayed size: phone clips carry a rotation tag
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', path],
                         capture_output=True, text=True).stdout
    w, h = display_size(path)
    return w, h, float(json.loads(out)['format']['duration'])


def read_frames(path, start, dur, W, H, fps=recipe.FPS):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-t', str(dur), '-i', path, '-vf',
           f'fps={fps},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).copy())


def write_video(frames, path, audio=None, fps=recipe.FPS, crf=14):
    H, W = frames[0].shape[:2]
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-']
    if audio:
        cmd += ['-i', audio, '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '192k', '-shortest']
    cmd += ['-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path]
    subprocess.run(cmd, input=b''.join(f.tobytes() for f in frames), check=True)


def audio_slice(src, start, dur, path):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(max(0, start)), '-t', str(dur), '-i', src, '-af',
                    f'apad=whole_dur={dur}', '-ac', '1', '-ar', '44100', path], check=True)


# ---------- analysis ----------
class Faces:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    def all(self, img):
        return self.app.get(img)

    def main(self, img, prev_box=None):
        faces = self.all(img)
        if not faces:
            return None
        def rank(f):
            x0, y0, x1, y1 = f.bbox
            area = (x1 - x0) * (y1 - y0)
            bonus = 1.0
            if prev_box is not None:
                bonus += 2.0 * iou(f.bbox, prev_box)
            return area * f.det_score * bonus
        return max(faces, key=rank)

    def embedding(self, img):
        f = self.main(img)
        return None if f is None else f.normed_embedding


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def detect_shots(frames, threshold=0.55, min_len=6):
    hists = []
    for f in frames:
        hsv = cv2.cvtColor(cv2.resize(f, (160, 284)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hists.append(cv2.normalize(h, h).flatten())
    cuts = [0]
    for i in range(1, len(frames)):
        if cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_CORREL) < threshold and i - cuts[-1] >= min_len:
            cuts.append(i)
    cuts.append(len(frames))
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]


_RVM = None


def person_alpha(frames, downsample=0.25):
    global _RVM
    import torch
    if _RVM is None:
        _RVM = torch.hub.load(f'PeterL1n/RobustVideoMatting:{recipe.RVM_COMMIT}', 'mobilenetv3', trust_repo=True).eval().cuda()
    rec = [None] * 4
    out = []
    with torch.no_grad():
        for f in frames:
            src = torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().cuda() / 255
            fgr, pha, *rec = _RVM(src, *rec, downsample_ratio=downsample)
            out.append(pha[0, 0].cpu().numpy())
    return out


def cutout_ref(img):
    """Identity photo on plain grey: the reference must carry the person, never their room (a kitchen
    behind the reference photo leaked into the first second of a swap)."""
    a = person_alpha([img] * 4, downsample=min(1.0, 512 / max(img.shape[:2])))[-1][..., None]   # a few passes settle the matte
    grey = np.full_like(img, 128)
    return (img * a + grey * (1 - a)).astype(np.uint8)


_READER = None


def ocr():
    global _READER
    if _READER is None:
        import easyocr
        _READER = easyocr.Reader(['en'], gpu=True, verbose=False)
    return _READER


def text_masks(frames, step=2):
    reader = ocr()
    H, W = frames[0].shape[:2]
    boxes = {}
    for i in range(0, len(frames), step):
        horizontal, free = reader.detect(frames[i], min_size=12, text_threshold=0.6, low_text=0.35)
        bs = [tuple(int(v) for v in b) for b in (horizontal[0] if horizontal else [])]
        for poly in (free[0] if free else []):
            p = np.array(poly)
            bs.append((int(p[:, 0].min()), int(p[:, 0].max()), int(p[:, 1].min()), int(p[:, 1].max())))
        boxes[i] = bs
    masks = []
    for i in range(len(frames)):
        m = np.zeros((H, W), np.uint8)
        for j in {i - i % step, min(len(frames) - 1, i - i % step + step)}:
            for x0, x1, y0, y1 in boxes.get(j, []):
                cv2.rectangle(m, (max(0, x0 - 6), max(0, y0 - 6)), (min(W, x1 + 6), min(H, y1 + 6)), 255, -1)
        masks.append(m)
    return masks


def _snap(edges, x, y, w, h, reach=0.35):
    """Move each side outward to the strongest straight edge line within reach (the panel's real border):
    photos inside a card break its outline, so the raw contour often stops short."""
    H, W = edges.shape
    xs, xe, ys, ye = x + w // 10, x + w - w // 10, y + h // 10, y + h - h // 10
    def out(lines, base, sign):
        if not len(lines):
            return None
        k = int(np.argmax(lines))
        return base + sign * k if lines[k] > 0.45 else None
    b0 = y + h - 3; b = out(np.array([edges[r, xs:xe].mean() / 255 for r in range(b0, min(H, y + h + int(reach * h)))]), b0, 1)
    t0 = y + 3; t = out(np.array([edges[r, xs:xe].mean() / 255 for r in range(t0, max(-1, y - int(reach * h)), -1)]), t0, -1)
    r0 = x + w - 3; r = out(np.array([edges[ys:ye, c].mean() / 255 for c in range(r0, min(W, x + w + int(reach * w)))]), r0, 1)
    l0 = x + 3; l = out(np.array([edges[ys:ye, c].mean() / 255 for c in range(l0, max(-1, x - int(reach * w)), -1)]), l0, -1)
    nl, nt = (l if l is not None else x), (t if t is not None else y)
    nr, nb = (r if r is not None else x + w), (b if b is not None else y + h)
    return nl, nt, nr - nl, nb - nt


def find_cards(frame, text_mask, face_box, main_person):
    """On-screen cards: near-rectangular panels (1.5-45% of the frame) that contain detected text and are not the
    main person. Scene rectangles without text (cabinets, windows, frames) are left alone."""
    H, W = text_mask.shape
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(g, 40, 120), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    n, _, stats, cents = cv2.connectedComponentsWithStats(text_mask)
    text_pts = [cents[k] for k in range(1, n)]
    cards = np.zeros((H, W), np.uint8)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (0.015 < w * h / (W * H) < 0.45) or w < 40 or h < 40:
            continue
        if cv2.contourArea(cv2.convexHull(c)) / (w * h) < 0.85:
            continue
        x, y, w, h = _snap(edges, x, y, w, h)
        if not any(x <= px <= x + w and y <= py <= y + h for px, py in text_pts):
            continue
        if face_box is not None and iou((x, y, x + w, y + h), face_box) > 0.05:
            continue
        if main_person is not None and main_person[y:y + h, x:x + w].mean() > 0.3:
            continue
        cv2.rectangle(cards, (x, y), (x + w, y + h), 255, -1)
    return cards


def find_card_rects(frame, text_mask, face_box, main_person):
    m = find_cards(frame, text_mask, face_box, main_person)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    return [tuple(int(v) for v in stats[k][:4]) for k in range(1, n)]


def border_score(frame, rect):
    """Edge density along a rectangle's four sides: a card's frame stays visible even while its text animates."""
    x, y, w, h = rect
    H, W = frame.shape[:2]
    e = cv2.dilate(cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 40, 120), np.ones((5, 5), np.uint8))
    sides = []
    for (x0, y0, x1, y1) in ((x, y, x + w, y + 1), (x, y + h - 1, x + w, y + h), (x, y, x + 1, y + h), (x + w - 1, y, x + w, y + h)):
        x0, x1, y0, y1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
        if x1 > x0 and y1 > y0:
            seg = e[y0:y1, x0:x1]
            sides.append(seg.mean() / 255)
    return float(np.mean(sorted(sides)[1:])) if len(sides) == 4 else 0.0     # ignore the weakest side


def track_cards(frames, rects_per_frame, shots, min_border=0.35):
    """Extend every detected card forward and backward within its shot while its border is still there."""
    H, W = frames[0].shape[:2]
    masks = [np.zeros((H, W), np.uint8) for _ in frames]
    shot_of = {}
    for k, (s0, e0) in enumerate(shots):
        for i in range(s0, e0):
            shot_of[i] = (s0, e0)
    for i, rects in enumerate(rects_per_frame):
        s0, e0 = shot_of[i]
        for r in rects:
            x, y, w, h = r
            for step in (-1, 1):
                j = i
                while s0 <= j < e0:
                    if j != i and rects_per_frame[j] and any(iou((x, y, x + w, y + h), (a, b, a + c, b + d)) > 0.6 for a, b, c, d in rects_per_frame[j]):
                        cv2.rectangle(masks[j], (x, y), (x + w, y + h), 255, -1)   # detected there too; keep walking
                    elif j != i and border_score(frames[j], r) < min_border:
                        break
                    cv2.rectangle(masks[j], (x, y), (x + w, y + h), 255, -1)
                    j += step
    return masks


def main_person_mask(alpha, face_box):
    """The connected person region that holds the main face (people inside graphics are separate regions)."""
    m = (alpha > 0.5).astype(np.uint8)
    n, labels = cv2.connectedComponents(m)
    if n <= 1:
        return m.astype(bool)
    if face_box is not None:
        cx, cy = int((face_box[0] + face_box[2]) / 2), int((face_box[1] + face_box[3]) / 2)
        cx, cy = min(max(cx, 0), m.shape[1] - 1), min(max(cy, 0), m.shape[0] - 1)
        k = labels[cy, cx]
        if k:
            return labels == k
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    return labels == int(np.argmax(sizes))


def expand_to_card(frame, text_mask, face_box, person=None):
    """A text box sitting on a flat panel (a title card) grows to the whole panel; text on busy content
    (captions over a shirt) stays a tight box. Never grows over the main face or onto the person's body."""
    H, W = text_mask.shape
    out = text_mask.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(text_mask)
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        seed = (min(W - 1, x + w + 3), min(H - 1, y + h // 2))
        ff = np.zeros((H + 2, W + 2), np.uint8)
        cv2.floodFill(frame.copy(), ff, seed, (0, 0, 0), (12, 12, 12), (12, 12, 12),
                      cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))
        region = ff[1:-1, 1:-1]
        ry, rx = np.nonzero(region)
        if not len(rx):
            continue
        bx0, bx1, by0, by1 = rx.min(), rx.max(), ry.min(), ry.max()
        barea = (bx1 - bx0) * (by1 - by0)
        flat_share = region[by0:by1, bx0:bx1].mean() / 255 if barea else 0
        overlaps_face = face_box is not None and iou((bx0, by0, bx1, by1), face_box) > 0.05
        on_person = person is not None and person[by0:by1, bx0:bx1].mean() > 0.3
        if 0.015 * W * H < barea < 0.45 * W * H and flat_share > 0.45 and not overlaps_face and not on_person:
            cv2.rectangle(out, (int(bx0), int(by0)), (int(bx1), int(by1)), 255, -1)
    return out


def analyse(frames, faces: Faces):
    H, W = frames[0].shape[:2]
    shots = detect_shots(frames)
    log('shots', shots)
    main, prev = [], None
    for f in frames:
        m = faces.main(f, prev)
        main.append(m)
        prev = m.bbox if m is not None else prev
    min_w = 0.04 * W
    present = []
    for s, e in shots:
        seen = [main[i] is not None and (main[i].bbox[2] - main[i].bbox[0]) >= min_w for i in range(s, e)]
        present.append(bool(sum(seen) / len(seen) >= 0.5))
    embs = [m.normed_embedding for m in main if m is not None]
    performer = unit(np.mean(embs, axis=0)) if embs else None
    log('faces found in', len(embs), 'of', len(frames), 'frames; shots with subject', present)
    alphas = person_alpha(frames)
    texts = text_masks(frames)
    overlay, skin, mouth, card_rects, mains = [], [], [], [], []
    for i, f in enumerate(frames):
        fb = main[i].bbox if main[i] is not None else None
        mp = main_person_mask(alphas[i], fb)
        mains.append(mp)
        card_rects.append(find_card_rects(f, texts[i], fb, mp))
    cards_all = track_cards(frames, card_rects, shots)
    for i, f in enumerate(frames):
        fb = main[i].bbox if main[i] is not None else None
        o = texts[i] | cards_all[i]
        if fb is not None:                               # never erase inside the face itself
            x0, y0, x1, y1 = [int(v) for v in fb]
            o[max(0, y0):y1, max(0, x0):x1] = 0
        overlay.append(o)
        person = mains[i].astype(np.uint8) * 255
        ycc = cv2.cvtColor(f, cv2.COLOR_BGR2YCrCb)
        s = cv2.inRange(ycc, (40, 133, 77), (255, 180, 130)) & cv2.dilate(person, np.ones((15, 15), np.uint8))
        mo = np.zeros((H, W), np.uint8)
        if fb is not None:
            x0, y0, x1, y1 = fb
            w, h = x1 - x0, y1 - y0
            s[int(max(0, y0 - 0.2 * h)):int(min(H, y1 + 0.1 * h)), int(max(0, x0 - 0.15 * w)):int(min(W, x1 + 0.15 * w))] = 0
            cy0, cy1 = y0 + 0.48 * h, min(H, y0 + 1.15 * h)
            cv2.ellipse(mo, (int((x0 + x1) / 2), int((cy0 + cy1) / 2)), (int(0.48 * w), int((cy1 - cy0) / 2)), 0, 0, 360, 255, -1)
        s = cv2.morphologyEx(s, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        s = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8))   # fills tattoos inside the arm
        skin.append(cv2.dilate(s, np.ones((15, 15), np.uint8)))
        mouth.append(mo)
    return {'shots': shots, 'present': present, 'main': main, 'performer': performer, 'main_person': mains,
            'overlay': overlay, 'skin': skin, 'mouth': mouth, 'alpha': alphas}


def build_plate(source, clip_start, clip_dur, W, H, ref_frame, faces, context_s=20.0, max_frames=40):
    """Clean background for a still camera, from the rest of the shot: each pixel is the median of the moments
    when neither on-screen graphics nor the person covered it. Returns (plate, valid) or None when the camera
    moves or the shot is too short to see behind the graphics."""
    t0 = max(0.0, clip_start - context_s)
    ctx = read_frames(source, t0, clip_dur + 2 * context_s, W, H, fps=2)
    small = lambda f: cv2.cvtColor(cv2.resize(f, (176, 320)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = lambda f: cv2.normalize(cv2.calcHist([cv2.cvtColor(cv2.resize(f, (160, 284)), cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256]), None).flatten()
    r_small, r_hist = small(ref_frame), hsv(ref_frame)
    keep = []
    for f in ctx:
        shift = np.hypot(*cv2.phaseCorrelate(r_small, small(f))[0])
        same_shot = cv2.compareHist(r_hist, hsv(f), cv2.HISTCMP_CORREL) > 0.5
        if shift < 1.0 and same_shot:                 # same shot, camera has not moved (1 px at quarter scale)
            keep.append(f)
    if len(keep) < 6:
        return None
    keep = keep[:: max(1, len(keep) // max_frames)][:max_frames]
    alphas = person_alpha(keep)
    texts = text_masks(keep, step=1)
    stack = np.stack(keep).astype(np.float32)
    for k, f in enumerate(keep):
        m = faces.main(f)
        fb = m.bbox if m is not None else None
        cards = find_cards(f, texts[k], fb, main_person_mask(alphas[k], fb))
        person = cv2.dilate((alphas[k] > 0.2).astype(np.uint8) * 255, np.ones((31, 31), np.uint8))
        excl = cv2.dilate(texts[k] | cards | person, np.ones((9, 9), np.uint8)) > 0
        stack[k][excl] = np.nan
    count = np.sum(~np.isnan(stack[..., 0]), axis=0)
    plate = np.nan_to_num(np.nanmedian(stack, axis=0)).astype(np.uint8)
    valid = count >= 3
    return plate, valid, len(keep)


def erase(img, mask, plate=None, valid=None):
    """Remove graphics. Inside the mask nothing of the original survives (faint leftover letters were sharpened
    back into text by the swap). With a clean plate the real background goes there; elsewhere a soft smudge of
    the surrounding colours."""
    H, W = mask.shape
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    msmall = cv2.dilate(cv2.resize(mask, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, msmall, 9, cv2.INPAINT_TELEA)
    fill = cv2.GaussianBlur(cv2.resize(filled, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 0.02 * W + 4).astype(np.float32)
    if plate is not None:
        pv = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 3)[..., None]
        fill = plate.astype(np.float32) * pv + fill * (1 - pv)
    inside = mask.astype(np.float32) / 255
    feather = cv2.GaussianBlur(cv2.dilate(mask, np.ones((9, 9), np.uint8)).astype(np.float32) / 255, (0, 0), 0.015 * W + 2)
    mk = np.maximum(inside, feather)[..., None]
    return (img * (1 - mk) + fill * mk).astype(np.uint8)


def clean(frames, a, blur_mouth=True, blur_skin=True, plate=None):
    out = []
    for i, f in enumerate(frames):
        g = f
        if a['overlay'][i].any():
            g = erase(g, a['overlay'][i], *(plate[:2] if plate else (None, None)))
        m = a['main'][i]
        fw = (m.bbox[2] - m.bbox[0]) if m is not None else 0.2 * f.shape[1]
        for mask, on, sigma in ((a['mouth'][i], blur_mouth, max(8, 0.12 * fw)), (a['skin'][i], blur_skin, 0.034 * f.shape[1])):
            if on and mask.any():
                mk = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 0.06 * fw + 2)[..., None]
                g = (g * (1 - mk) + cv2.GaussianBlur(g, (0, 0), sigma) * mk).astype(np.uint8)
        out.append(g)
    return out


def storyboard(frames, cleaned, a, plan_items, path, n=8):
    H, W = frames[0].shape[:2]
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    rows = []
    for row in range(3):
        tiles = []
        for i in idx:
            if row == 0:
                t = frames[i].copy()
            elif row == 1:
                t = frames[i].copy()
                for mask, col in ((a['overlay'][i], (0, 0, 255)), (a['skin'][i], (255, 0, 0)), (a['mouth'][i], (0, 255, 0))):
                    t[mask > 0] = (0.5 * t[mask > 0] + 0.5 * np.array(col)).astype(np.uint8)
            else:
                t = cleaned[i]
            tiles.append(cv2.resize(t, (W // 4, H // 4)))
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), np.vstack(rows))


# ---------- rendering ----------
def comfy(path, body=None, timeout=60):
    req = urllib.request.Request(COMFY + path, data=json.dumps(body).encode() if body else None,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def render(graph, timeout=1800):
    r = comfy('/prompt', {'prompt': graph, 'client_id': 'swap'})
    pid = r['prompt_id']
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = comfy(f'/history/{pid}').get(pid)
        if h and h.get('status', {}).get('completed') is not None:
            if h['status'].get('status_str') != 'success':
                raise RuntimeError(json.dumps(h['status'].get('messages', []))[:800])
            for o in h.get('outputs', {}).values():
                for v in o.get('images', []) + o.get('videos', []):
                    if v.get('type') == 'output':
                        return COMFY_OUT / v.get('subfolder', '') / v['filename'], time.time() - t0
            raise RuntimeError('render finished without an output video')
        time.sleep(5)
    raise TimeoutError('render timed out')


def leftover_overlays(final_frames, overlay_union, faces, step=4):
    """Share of sampled frames where text or a non-main face shows up inside regions that held overlays."""
    if overlay_union is None or not overlay_union.any():
        return 0.0
    H, W = overlay_union.shape
    region = cv2.dilate(overlay_union, np.ones((9, 9), np.uint8)) > 0
    hits, n = 0, 0
    for f in final_frames[::step]:
        f = cv2.resize(f, (W, H)); n += 1
        horizontal, free = ocr().detect(f, min_size=12, text_threshold=0.6, low_text=0.35)
        boxes = [tuple(int(v) for v in b) for b in (horizontal[0] if horizontal else [])]
        found = any(region[min(H - 1, (y0 + y1) // 2), min(W - 1, (x0 + x1) // 2)] for x0, x1, y0, y1 in boxes)
        if not found:
            fs = faces.all(f)
            if len(fs) > 1:
                main_face = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                for x in fs:
                    if x is main_face:
                        continue
                    cx, cy = int((x.bbox[0] + x.bbox[2]) / 2), int((x.bbox[1] + x.bbox[3]) / 2)
                    if 0 <= cy < H and 0 <= cx < W and region[cy, cx]:
                        found = True
        hits += found
    return hits / n if n else 0.0


def score_frames(frames, faces, target, performer, step=2, guide=None, person=None):
    """guide/person (same length as frames): the cleaned source frames and the source person masks, used to
    measure how much the scene outside the person changed."""
    t, o, bg = [], [], []
    for k in range(0, len(frames), step):
        f = frames[k]
        e = faces.embedding(f)
        t.append(None if e is None else float(e @ target))
        o.append(None if (e is None or performer is None) else float(e @ performer))
        if guide is not None and person is not None:
            keep = cv2.resize((~cv2.dilate(person[k].astype(np.uint8) * 255, np.ones((41, 41), np.uint8)).astype(bool)).astype(np.uint8),
                              (88, 160), interpolation=cv2.INTER_NEAREST).astype(bool)
            a = cv2.resize(f, (88, 160), interpolation=cv2.INTER_AREA).astype(np.float32)
            b = cv2.resize(guide[k], (88, 160), interpolation=cv2.INTER_AREA).astype(np.float32)
            bg.append(float(np.abs(a - b).mean(axis=2)[keep].mean()) if keep.any() else 0.0)
    return gates.WindowScore(t, o, sample_step=step, background=bg)


def run(job):
    out = Path(job['out']); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time(); timings = {}
    src_w, src_h, src_dur = probe(job['source'])
    W, H = recipe.work_size(src_w, src_h)
    start = float(job.get('start', 0))
    speech = job.get('speech')
    if job.get('duration'):
        dur = float(job['duration'])
    elif speech:
        dur = probe_audio(speech) + 0.25
    else:
        dur = src_dur - start
    dur = min(dur, src_dur - start)
    frames = read_frames(job['source'], start, dur, W, H)
    log(f'{len(frames)} frames at {W}x{H}')
    faces = Faces()

    ident = job['identity']
    ref_embs = [faces.embedding(cv2.imread(p)) for p in ident['refs']]
    ref_embs = [e for e in ref_embs if e is not None]
    if not ref_embs:
        raise RuntimeError('no face found in the identity photos')
    target = unit(np.mean(ref_embs, axis=0))
    pair = [float(a @ b) for i, a in enumerate(ref_embs) for b in ref_embs[i + 1:]]
    self_sim = float(np.mean(pair)) if pair else 0.65
    th = gates.thresholds_for(self_sim)

    t = time.time(); a = analyse(frames, faces); timings['analyse_s'] = round(time.time() - t, 1)
    # keep_guide_face: the guide already shows the identity's own real face performance (a real-face paste), so its
    # mouth stays unblurred and the 'original person still visible' checks do not apply.
    keep_face = bool(job.get('keep_guide_face')) or str(job.get('mode', '')).startswith('restyle')   # restyle: the guide IS the person
    if keep_face:
        a['performer'] = None
    plate, plate_info = None, {'used': False}
    union = np.zeros((H, W), np.uint8)
    for m in a['overlay']:
        union |= m
    if union.any():
        t = time.time()
        plate = build_plate(job['source'], start, len(frames) / recipe.FPS, W, H, frames[0], faces)
        timings['plate_s'] = round(time.time() - t, 1)
        if plate:
            cover = float(plate[1][union > 0].mean())
            plate_info = {'used': True, 'context_frames': plate[2], 'overlay_area_covered': round(cover, 3)}
            cv2.imwrite(str(out / 'plate.jpg'), plate[0])
        else:
            plate_info = {'used': False, 'reason': 'camera moves or too little of the shot to see behind the graphics'}
        log('clean plate', plate_info)
    mode = job.get('mode', 'body')
    md = recipe.MODES[mode]
    t = time.time(); cleaned = clean(frames, a, blur_mouth=not keep_face, blur_skin=md['blur_skin'], plate=plate); timings['clean_s'] = round(time.time() - t, 1)
    items = windows.plan(a['shots'], a['present'])
    storyboard(frames, cleaned, a, items, out / 'storyboard.jpg')
    erased = any(m.any() for m in a['overlay'])

    if speech:
        speech_wav = str(out / 'speech.wav'); audio_slice(speech, 0, len(frames) / recipe.FPS, speech_wav)
    else:
        speech_wav = None
        orig_wav = str(out / 'original.wav'); audio_slice_from_video(job['source'], start, len(frames) / recipe.FPS, orig_wav)

    tag = f"{job['case']}-{uuid.uuid4().hex[:6]}"
    ref_names = []
    restyle = mode.startswith('restyle')
    video_ref = bool(md.get('video_ref'))   # official restyle: clip as a video reference, look from pictures
    blueprint = cv2.resize(cv2.imread(job['blueprint']), (W, H), interpolation=cv2.INTER_AREA) if restyle else None
    look_names = []
    if video_ref:                           # key art first, then any location/look pictures, as the official workflow
        for k, pth in enumerate([job['blueprint']] + list(job.get('look_refs', []))):
            name = f'{tag}-look{k}.png'; shutil.copy(pth, COMFY_IN / name); look_names.append(name)
    model_refs = [] if restyle else (ident['refs'][:md['max_refs']] if md['max_refs'] else ident['refs'])
    for k, p in enumerate(model_refs):   # likeness still scores all identity refs
        name = f'{tag}-ref{k}.png'; cv2.imwrite(str(COMFY_IN / name), cutout_ref(cv2.imread(p))); ref_names.append(name)
        shutil.copy(COMFY_IN / name, out / f'ref{k}-cutout.png')

    results, report, prev = {}, [], None
    for wi, item in enumerate(items):
        if isinstance(item, windows.Passthrough):
            report.append({'type': 'passthrough', 'start': item.start, 'end': item.end})
            prev = None
            continue
        clip = cleaned[item.start:item.end] + [cleaned[item.end - 1]] * item.padding
        if restyle and not video_ref:   # first-frame propagate: frame 0 of each window carries the new look
            first = blueprint if prev is None else prev[1][item.start - prev[0].start]
            clip = [first] + clip[1:]
            cv2.imwrite(str(COMFY_IN / f'{tag}-w{wi}-look.png'), first)
        sec = item.length / recipe.FPS
        guide_name = f'{tag}-w{wi}.mp4'
        audio_src = None
        if speech_wav:
            sp = f'{tag}-w{wi}.wav'; audio_slice(speech_wav, item.start / recipe.FPS, sec, str(COMFY_IN / sp))
        else:
            sp = None; audio_src = str(out / f'w{wi}-orig.wav'); audio_slice(orig_wav, item.start / recipe.FPS, sec, audio_src)
        write_video(clip, str(COMFY_IN / guide_name), audio=audio_src, crf=12)
        refs = list(look_names) if video_ref else ([f'{tag}-w{wi}-look.png'] if restyle else list(ref_names))
        if not restyle and prev is not None and prev[0].shot == item.shot:
            pw, pframes = prev
            cont = f'{tag}-w{wi}-cont.png'
            cv2.imwrite(str(COMFY_IN / cont), pframes[item.start - pw.start])
            refs.append(cont)
        trigger = recipe.PROFILES[job.get('profile', 'base')]['trigger']
        if video_ref:
            prompt = job['prompt_text']
        elif restyle:
            from swap.restyle import vfx_prompt
            prompt = vfx_prompt(job['look'])
        elif mode == 'head':
            prompt = build_head_prompt(description=ident['description'], continuity_ref=len(refs) > len(ref_names),
                                       new_speech=bool(sp), erased_overlays=erased, blurred_mouth=not keep_face, trigger=trigger)
        else:
            prompt = build_prompt(description=ident['description'], n_identity_refs=len(ref_names),
                                  continuity_ref=len(refs) > len(ref_names), new_speech=bool(sp), erased_overlays=erased,
                                  blurred_mouth=True, blurred_skin=True, trigger=trigger)
        (out / f'w{wi}-prompt.txt').write_text(prompt)
        attempts, best = [], None
        for at in gates.LADDER:
            seed = int(job.get('seed', 20261130)) + 1000 * wi + at.seed_offset
            g = recipe.build_graph(prompt=prompt, refs=refs, guide=guide_name, speech=sp, width=W, height=H,
                                   length=item.length, seed=seed, swap_strength=at.swap_strength, prefix=f'swap/{tag}-w{wi}',
                                   profile=job.get('profile', 'base'), mode=mode)
            try:
                path, secs = render(g)
            except Exception as e:
                attempts.append({'seed': seed, 'strength': at.swap_strength, 'error': str(e)[:300]}); log('render failed', e)
                continue
            outf = read_frames(str(path), 0, item.length / recipe.FPS + 1, W, H)[:item.end - item.start]
            sc = score_frames(outf, faces, target, a['performer'], guide=None if restyle else cleaned[item.start:item.end],
                              person=a['main_person'][item.start:item.end])
            ok = gates.judge_window(sc, th)
            rec = {'seed': seed, 'strength': at.swap_strength, 'render_s': round(secs), 'likeness': round(sc.mean_target, 3),
                   'original': round(sc.mean_original, 3), 'snapback': sc.longest_snapback(), 'missing': round(sc.missing, 2),
                   'scene_change_frames': sc.longest_scene_change(),
                   'background_change': round(float(np.mean(sc.background)), 1) if sc.background else None,
                   'passed': ok, 'reasons': sc.reasons}
            attempts.append(rec); log(f'window {wi} attempt', rec)
            if best is None or sc.score > best[0]:
                best = (sc.score, outf, rec)
            if ok:
                break
        if best is None:
            raise RuntimeError(f'window {wi} failed to render: {attempts}')
        results[wi] = best[1]
        prev = (item, best[1])
        report.append({'type': 'window', 'start': item.start, 'end': item.end, 'length': item.length,
                       'attempts': attempts, 'chosen': best[2]})

    # assemble with crossfades over shared frames
    timeline = [None] * len(frames)
    for wi, item in enumerate(items):
        if isinstance(item, windows.Passthrough):
            for i in range(item.start, item.end):
                timeline[i] = frames[i]
            continue
        for k, f in enumerate(results[wi]):
            i = item.start + k
            if timeline[i] is None:
                timeline[i] = f
            else:
                fade_len = min(recipe.OVERLAP, item.end - item.start)
                w = (k + 1) / (fade_len + 1) if k < fade_len else 1.0
                timeline[i] = (timeline[i] * (1 - w) + f * w).astype(np.uint8)
    joined = str(out / 'joined.mp4')
    write_video(timeline, joined, audio=speech_wav or orig_wav)
    final = joined
    lipsync = None
    final_reasons = []
    lip_pass = job.get('lip_pass', 'auto')          # auto: only when the swap model's own lips miss the natural bar
    h3_sync = syncnet(joined) if speech_wav else None
    lip_decision = None
    if speech_wav:
        log('swap model lip sync', h3_sync)
    if speech_wav and lip_pass == 'auto' and h3_sync is not None and h3_sync >= gates.NATURAL_LIPSYNC:
        lip_decision = f'skipped: the swap model lips already sync ({h3_sync:.2f} >= {gates.NATURAL_LIPSYNC})'
        lip_attempts = []
        shutil.copy(joined, out / 'final.mp4'); final = str(out / 'final.mp4'); lipsync = h3_sync
        final_reasons += gates.judge_lipsync(lipsync, th)
    elif speech_wav:
        lip_decision = 'ran' if lip_pass == 'always' else f'ran: swap model lips at {h3_sync}'
        t = time.time()
        best_ls = None
        lip_attempts = []
        # Lip pass with one retry: a different seed and more steps when the first pass misses the lip-sync bar.
        for k, (steps, guidance, seed) in enumerate(((20, 1.5, 1247), (30, 2.0, 42))):
            ls_out = str(out / f'lipsync{k}.mp4')
            r = subprocess.run([LS_PY, '-m', 'scripts.inference', '--unet_config_path', 'configs/unet/stage2_512.yaml',
                                '--inference_ckpt_path', 'checkpoints/latentsync_unet.pt', '--inference_steps', str(steps),
                                '--guidance_scale', str(guidance), '--seed', str(seed), '--enable_deepcache',
                                '--video_path', joined, '--audio_path', speech_wav, '--video_out_path', ls_out],
                               cwd=LATENTSYNC, capture_output=True, text=True)
            if r.returncode != 0 or not Path(ls_out).exists():
                lip_attempts.append({'steps': steps, 'error': (r.stderr or r.stdout)[-300:]})
                continue
            conf = syncnet(ls_out)
            lip_attempts.append({'steps': steps, 'guidance': guidance, 'seed': seed, 'lipsync': conf})
            if best_ls is None or (conf or 0) > (best_ls[1] or 0):
                best_ls = (ls_out, conf)
            if conf is not None and conf >= th.lipsync:
                break
        timings['lipsync_s'] = round(time.time() - t, 1)
        if best_ls:
            shutil.copy(best_ls[0], out / 'final.mp4'); final = str(out / 'final.mp4'); lipsync = best_ls[1]
        else:
            final_reasons.append('lip pass failed: ' + json.dumps(lip_attempts)[-300:])
        final_reasons += gates.judge_lipsync(lipsync, th)
    else:
        shutil.copy(joined, out / 'final.mp4'); final = str(out / 'final.mp4')
        if mode.startswith('restyle'):   # the person's own audio: report how well the redrawn mouth still matches it
            lipsync = syncnet(final)
            final_reasons += gates.judge_lipsync(lipsync, th)
    ff = read_frames(final, 0, 600, W, H)
    fs = score_frames(ff, faces, target, a['performer'], step=4)
    leftover = leftover_overlays(ff, union, faces)
    if leftover > gates.MAX_LEFTOVER_OVERLAY:
        final_reasons.append(f'on-screen graphics left in {leftover:.0%} of frames')
    win_fail = [r for r in report if r['type'] == 'window' and not r['chosen']['passed']]
    if win_fail:
        final_reasons.append(f'{len(win_fail)} window(s) failed their gates')
    write_compare(frames, final, str(out / 'compare.mp4'), speech_wav or orig_wav)
    manifest = {
        'case': job['case'], 'passed': not final_reasons, 'reasons': final_reasons,
        'final': {'likeness': round(fs.mean_target, 3), 'original': round(fs.mean_original, 3),
                  'snapback_frames': fs.longest_snapback(), 'lipsync': lipsync,
                  'leftover_overlay': round(leftover, 3)},
        'thresholds': th.__dict__, 'identity_self_similarity': round(self_sim, 3),
        'source': {'size': [src_w, src_h], 'work': [W, H], 'frames': len(frames), 'shots': a['shots'], 'subject': a['present'],
                   'overlay_frames': int(sum(m.any() for m in a['overlay']))},
        'clean_plate': plate_info, 'lip_attempts': lip_attempts if speech_wav else [],
        'h3_lipsync': h3_sync, 'lip_pass': lip_decision,
        'windows': report, 'timings': {**timings, 'total_s': round(time.time() - t_start, 1)},
        'gpu_usd': round((time.time() - t_start) / 3600 * float(job.get('gpu_usd_per_hour', 0)), 2),
        'profile': job.get('profile', 'base'), 'mode': mode, 'keep_guide_face': keep_face,
        'recipe': {'comfyui': recipe.COMFYUI_COMMIT, 'unet': recipe.PROFILES[job.get('profile', 'base')]['unet'], 'swap_lora': md['lora'],
                   'scheduler': md['scheduler'],
                   'turbo_lora': recipe.TURBO_LORA, 'steps': recipe.STEPS, 'latentsync': recipe.LATENTSYNC_COMMIT},
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=to_json))
    log('DONE', json.dumps({k: manifest[k] for k in ('case', 'passed', 'reasons', 'final')}, default=to_json))
    return manifest


def probe_audio(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
                         capture_output=True, text=True).stdout
    return float(out.strip())


def audio_slice_from_video(src, start, dur, path):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(start), '-t', str(dur), '-i', src, '-vn', '-af',
                        f'apad=whole_dur={dur}', '-ac', '1', '-ar', '44100', path])
    if r.returncode != 0:   # silent source
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=mono', '-t', str(dur), path], check=True)


def syncnet(video):
    tmp = Path('/root/syncnet-tmp') / uuid.uuid4().hex[:6]
    tmp.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([LS_PY, '-m', 'eval.eval_sync_conf', '--video_path', video, '--temp_dir', str(tmp / 'temp')],
                       cwd=LATENTSYNC, capture_output=True, text=True)
    shutil.rmtree(LATENTSYNC / 'detect_results', ignore_errors=True)
    for line in (r.stdout + r.stderr).splitlines():
        if 'confidence' in line.lower():
            try:
                return float(line.split(':')[1].split()[0])
            except (IndexError, ValueError):
                pass
    return None


def write_compare(frames, final, path, audio):
    H, W = frames[0].shape[:2]
    tmp = path + '.src.mp4'
    write_video(frames, tmp)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-i', final, '-i', audio, '-filter_complex',
                    f'[0:v]fps=25,scale={W}:{H},setsar=1[a];[1:v]fps=25,scale={W}:{H},setsar=1[b];[a][b]hstack,format=yuv420p[v]',
                    '-map', '[v]', '-map', '2:a', '-c:v', 'libx264', '-crf', '20', '-c:a', 'aac', '-shortest', path], check=True)
    os.remove(tmp)


def rescore(job):
    """Score an existing out/final.mp4 again (same gates, no rendering): window attempts come from run.log."""
    import ast, re
    out = Path(job['out'])
    src_w, src_h, src_dur = probe(job['source'])
    W, H = recipe.work_size(src_w, src_h)
    start = float(job.get('start', 0)); speech = job.get('speech')
    dur = float(job['duration']) if job.get('duration') else (probe_audio(speech) + 0.25 if speech else src_dur - start)
    frames = read_frames(job['source'], start, min(dur, src_dur - start), W, H)
    faces = Faces()
    ref_embs = [e for e in (faces.embedding(cv2.imread(p)) for p in job['identity']['refs']) if e is not None]
    target = unit(np.mean(ref_embs, axis=0))
    pair = [float(a @ b) for i, a in enumerate(ref_embs) for b in ref_embs[i + 1:]]
    self_sim = float(np.mean(pair)) if pair else 0.65
    th = gates.thresholds_for(self_sim)
    embs = [e for e in (faces.embedding(f) for f in frames[::2]) if e is not None]
    performer = unit(np.mean(embs, axis=0)) if embs else None
    windows_report = []
    log_path = out.parent / 'run.log'
    for line in log_path.read_text().splitlines() if log_path.exists() else []:
        m = re.search(r'window (\d+) attempt (\{.*\})$', line)
        if m:
            wi, rec = int(m.group(1)), ast.literal_eval(m.group(2))
            while len(windows_report) <= wi:
                windows_report.append({'type': 'window', 'attempts': []})
            windows_report[wi]['attempts'].append(rec)
    for w in windows_report:
        ok = [a for a in w['attempts'] if a.get('passed')]
        w['chosen'] = ok[0] if ok else max(w['attempts'], key=lambda a: a['likeness'] - a['original'])
    final = str(out / 'final.mp4')
    reasons = []
    lipsync = syncnet(final) if speech else None
    if speech:
        reasons += gates.judge_lipsync(lipsync, th)
    fs = score_frames(read_frames(final, 0, 600, W, H), faces, target, performer, step=4)
    failed = [w for w in windows_report if not w['chosen'].get('passed')]
    if failed:
        reasons.append(f'{len(failed)} window(s) failed their gates')
    manifest = {'case': job['case'], 'passed': not reasons, 'reasons': reasons, 'rescored': True,
                'final': {'likeness': round(fs.mean_target, 3), 'original': round(fs.mean_original, 3),
                          'snapback_frames': fs.longest_snapback(), 'lipsync': lipsync},
                'thresholds': th.__dict__, 'identity_self_similarity': round(self_sim, 3), 'windows': windows_report,
                'timings': {'total_s': 0}, 'gpu_usd': 0}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=to_json))
    log('RESCORED', json.dumps({k: manifest[k] for k in ('case', 'passed', 'reasons', 'final')}, default=to_json))
    return manifest


if __name__ == '__main__':
    job = json.loads(Path(sys.argv[1]).read_text())
    rescore(job) if '--rescore' in sys.argv else run(job)
