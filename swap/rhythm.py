"""Fit new speech to the carrier's own talking.

A swap looks fake when the new voice talks while the person in the video is visibly not talking (typing,
listening, a voiceover over their silent face). So new speech goes only where the on-camera person talks,
in the same number of phrases, each phrase lasting as long as theirs, with silence where they pause.
This is what film dubbing calls matching the actor's phrasing.

Steps (all local, before the GPU pod):
  1. map: the carrier's words (Deepgram), real pauses (audio loudness), and visible talking (mouth movement)
  2. window: the stretch with the most on-camera talking that fits one render window
  3. lines: rewrite the message into one line per phrase, sized for that phrase (OpenRouter), revised until
     the voiced lines fit their slots
  4. place: voice all lines in one take (ElevenLabs, with timestamps), stretch each line gently (0.8-1.25x)
     to its phrase and put it at the phrase's moment; silence everywhere else
  5. check: how much of the new speech lands while the carrier is visibly talking
"""
from __future__ import annotations

import base64, json, os, pathlib, re, subprocess, urllib.request
from dataclasses import dataclass, field

import numpy as np

FPS = 30
MP_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/'
                'face_landmarker.task')
BREAK = re.compile(r'[.,!?;:]["\')\]]?$')
MIN_STRETCH, MAX_STRETCH = 0.8, 1.25          # beyond this a voice sounds sped up or dragged
GOOD_STRETCH = (0.87, 1.15)                   # lines outside this get rewritten
MIN_TALK_OVERLAP = 0.85                       # share of new speech that must land while the carrier visibly talks
LINE_MODELS = ('openai/gpt-6.2-astra', 'google/gemini-omni-1.2-flash')
VOICE_SPEED = 1.0
SPOKEN = {'bhuman': 3}                       # names the vowel count gets wrong (said 'bee-human')


@dataclass
class Word:
    text: str
    start: float
    end: float
    on_camera: bool = False


@dataclass
class Phrase:
    words: list = field(default_factory=list)

    @property
    def start(self): return self.words[0].start

    @property
    def end(self): return self.words[-1].end

    @property
    def text(self): return ' '.join(w.text for w in self.words)

    @property
    def on_camera(self): return sum(w.on_camera for w in self.words) * 2 >= len(self.words)


def syllables(text: str) -> int:
    """English syllable estimate; digits count as their spoken words would roughly."""
    n = 0
    for tok in re.findall(r"[A-Za-z']+|\d+", text):
        w = tok.lower()
        if w.isdigit():
            n += 2 * len(w)
            continue
        if w in SPOKEN:
            n += SPOKEN[w]
            continue
        if tok.isupper() and 1 < len(tok) <= 4:      # an initialism like AI or CEO is said letter by letter
            n += len(tok)
            continue
        extra = 0
        neg = re.match(r"(.+?)n't$", w)
        if neg:                                      # didn't, isn't: one more beat; don't, can't: none
            w = neg.group(1); extra = int(w[-1] not in 'aeiouy')
        else:
            w = re.sub(r"'(s|re|ll|ve|d|m)$", '', w)
        w = w.replace("'", '')
        groups = re.findall(r'[aeiouy]+', w)
        k = len(groups) + extra
        if w.endswith('e') and not w.endswith(('le', 'ee', 'ye')) and k > 1:
            k -= 1
        n += max(1, k)
    return n


# ---------- 1. map the carrier ----------

def _env_key(name):
    if os.environ.get(name):
        return os.environ[name]
    env = pathlib.Path.home() / 'BHuman/Speakeasy/.env.local'
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith(name + '='):
            return line.split('=', 1)[1].strip().strip('"')
    raise RuntimeError(f'{name} not found')


def transcribe(video: str, cache: pathlib.Path) -> list[Word]:
    """Word timings for the whole carrier, cached (Deepgram nova-3 JSON)."""
    if not cache.exists():
        wav = subprocess.run(['ffmpeg', '-v', 'error', '-i', video, '-vn', '-ac', '1', '-ar', '16000', '-f', 'wav', '-'],
                             capture_output=True, check=True).stdout
        req = urllib.request.Request('https://api.deepgram.com/v1/listen?model=nova-3&punctuate=true&smart_format=true',
                                     data=wav, headers={'Authorization': 'Token ' + _env_key('DEEPGRAM_API_KEY'),
                                                        'Content-Type': 'audio/wav'})
        with urllib.request.urlopen(req, timeout=300) as r:
            cache.write_bytes(r.read())
    alt = json.loads(cache.read_text())['results']['channels'][0]['alternatives'][0]
    return [Word(w.get('punctuated_word', w['word']), float(w['start']), float(w['end'])) for w in alt['words']]


def loudness(video: str, start: float, dur: float, hop=0.01):
    """Speech-on flags every 10 ms from loudness (works on music-backed reels: relative to the loud parts)."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{start:.3f}', '-t', f'{dur:.3f}', '-i', video, '-vn', '-ac', '1',
                          '-ar', '16000', '-f', 's16le', '-'], capture_output=True, check=True).stdout
    return speech_on(np.frombuffer(raw, np.int16).astype(np.float32) / 32768, 16000, hop)


def speech_on(a, sr, hop=0.01, below=25.0):
    h = int(sr * hop)
    rms = np.sqrt(np.convolve(a ** 2, np.ones(int(sr * 0.025)) / int(sr * 0.025), 'same')[::h])
    db = 20 * np.log10(rms + 1e-6)
    return db > np.percentile(db, 95) - below


def mouth_motion(video: str, start: float, dur: float, model_dir: pathlib.Path):
    """Per-frame mouth opening and how fast it changes (MediaPipe face landmarks, 30 fps)."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    model = model_dir / 'face_landmarker_v1.task'
    if not model.exists():
        model_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MP_MODEL_URL, model)
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                                      '-of', 'json', video], capture_output=True, text=True).stdout)['streams'][0]
    w = 480; h = int(round(info['height'] * w / info['width'] / 2) * 2)
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{start:.3f}', '-t', f'{dur:.3f}', '-i', video, '-vf',
                          f'fps={FPS},scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO, num_faces=1))
    opening, i = [], 0
    while True:
        raw = p.stdout.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.frombuffer(raw, np.uint8).reshape(h, w, 3)),
                                int(i * 1000 / FPS))
        if r.face_landmarks:
            q = r.face_landmarks[0]
            face_h = abs(q[152].y - q[10].y) or 1.0
            opening.append(abs(q[14].y - q[13].y) / face_h)
        else:
            opening.append(np.nan)
        i += 1
    o = np.array(opening, np.float32)
    return o, talking(o)


def talking(opening, window=9, hang=0.3):
    """Visible talking: the mouth is open or changing shape, judged against the clip's own talking level, with gaps
    shorter than `hang` seconds filled (a held vowel or a breath inside a phrase is still talking)."""
    o = np.nan_to_num(opening, nan=0.0)
    motion = np.abs(np.diff(o, prepend=o[:1]))
    motion = np.convolve(motion, np.ones(window) / window, 'same')
    busy, wide = np.percentile(motion, 90), np.percentile(o, 90)
    if busy <= 1e-4 and wide <= 1e-4:
        return np.zeros(len(o), bool)
    t = (motion > 0.3 * busy) | (o > 0.35 * wide)
    gap, i, n = int(hang * FPS), 0, len(t)
    while i < n:
        if not t[i]:
            j = i
            while j < n and not t[j]:
                j += 1
            if 0 < i and j < n and j - i <= gap:
                t[i:j] = True
            i = j
        else:
            i += 1
    return t


def phrases_of(words: list[Word], talk, pauses_on, t0: float, min_pause=0.08) -> list[Phrase]:
    """Group words into spoken phrases: break on punctuation or a real pause; mark visible talking."""
    for w in words:
        a, b = int((w.start - t0) * FPS), max(int((w.start - t0) * FPS) + 1, int((w.end - t0) * FPS))
        seg = talk[max(0, a):max(0, b)]
        w.on_camera = bool(len(seg)) and float(np.mean(seg)) >= 0.5
    out, cur = [], Phrase()
    for k, w in enumerate(words):
        cur.words.append(w)
        nxt = words[k + 1] if k + 1 < len(words) else None
        gap_quiet = False
        if nxt is not None:
            a, b = int((w.end - t0) / 0.01), int((nxt.start - t0) / 0.01)
            lo, hi = max(0, a - 15), min(len(pauses_on), max(b, a) + 15)
            run = best = 0
            for v in pauses_on[lo:hi]:
                run = run + 1 if not v else 0
                best = max(best, run)
            gap_quiet = best * 0.01 >= min_pause
        if nxt is None or BREAK.search(w.text) or gap_quiet:
            out.append(cur); cur = Phrase()
    return out


def snap_ends(phrases: list[Phrase], pauses_on, t0: float):
    """Move each phrase's end to where the audio actually goes quiet (ASR word ends are evenly spaced guesses)."""
    for k, ph in enumerate(phrases):
        nxt_start = phrases[k + 1].start if k + 1 < len(phrases) else ph.end + 0.3
        a, b = int((ph.end - 0.3 - t0) / 0.01), int((nxt_start - t0) / 0.01)
        for i in range(max(0, a), min(len(pauses_on), b)):
            if not pauses_on[i:i + 6].any() and i * 0.01 + t0 > ph.start + 0.2:   # a real pause: 60 ms of quiet
                ph.words[-1].end = round(i * 0.01 + t0, 2)
                break


def pick_window(phrases: list[Phrase], max_seconds: float, after: float = 0.0, lead=0.12, tail=0.25, min_talk=1.5):
    """From the requested start on, the first run of on-camera phrases that fits one render window and holds at least
    min_talk seconds of talking (else the run with the most talking)."""
    best = None
    for i, first in enumerate(phrases):
        if not first.on_camera or first.start < after - 0.2:
            continue
        chosen = []
        for ph in phrases[i:]:
            if not ph.on_camera or ph.end + tail - (first.start - lead) > max_seconds:
                break
            chosen.append(ph)
        if not chosen:
            continue
        talk = sum(p.end - p.start for p in chosen)
        if talk >= min_talk:
            best = (talk, chosen)
            break
        if best is None or talk > best[0]:
            best = (talk, chosen)
    if best is None:
        raise RuntimeError('the carrier never visibly talks on camera; pick another video')
    chosen = best[1]
    return max(0.0, chosen[0].start - lead), chosen[-1].end + tail, chosen


# ---------- 3. lines ----------

def write_lines(message: str, slots: list[dict], feedback: str = '', key: str | None = None) -> list[str]:
    from .identity import openrouter_key
    key = key or openrouter_key()
    plan = '\n'.join(f"{k + 1}. {s['seconds']:.2f} s, about {s['target']} syllables (they said: \"{s['said']}\")"
                     for k, s in enumerate(slots))
    prompt = (f'Rewrite this message as {len(slots)} spoken lines for a voiceover dub. Each line replaces one phrase of '
              f'the original speaker and must fit its slot, so the new voice talks exactly when they talked.\n\n'
              f'Message: {message}\n\nSlots:\n{plan}\n\n'
              'Rules: keep the message\'s meaning and order across the lines; each line is a natural, complete spoken '
              'phrase that ends with punctuation; hit each syllable target within one or two syllables; write numbers '
              'as words; use plain words, no dashes, no emoji, no quotes.'
              + (f'\n\nYour previous attempt did not fit: {feedback}' if feedback else '')
              + f'\n\nAnswer with JSON only: {{"lines": [{len(slots)} strings]}}')
    for model in LINE_MODELS:
        body = {'model': model, 'max_tokens': 1500, 'messages': [{'role': 'user', 'content': prompt}]}
        req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                text = json.loads(r.read())['choices'][0]['message'].get('content') or ''
            lines = json.loads(text[text.find('{'):text.rfind('}') + 1])['lines']
            if len(lines) == len(slots) and all(isinstance(x, str) and x.strip() for x in lines):
                return [re.sub(r'\s*[–—]\s*', ', ', x.strip()) for x in lines]
        except Exception:
            continue
    raise RuntimeError('could not write lines for the slots')


# ---------- 4. voice and place ----------

def tts_timed(text: str, voice_id: str, speed=VOICE_SPEED):
    body = {'text': text, 'model_id': 'eleven_multilingual_v2',
            'voice_settings': {'stability': 0.45, 'similarity_boost': 0.85, 'style': 0.1, 'use_speaker_boost': True,
                               'speed': speed}}
    req = urllib.request.Request(f'https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps'
                                 '?output_format=mp3_44100_128', data=json.dumps(body).encode(),
                                 headers={'xi-api-key': _env_key('ELEVENLABS_API_KEY'), 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    mp3 = base64.b64decode(d['audio_base64'])
    pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', '-', '-ac', '1', '-ar', '44100', '-f', 's16le', '-'],
                         input=mp3, capture_output=True, check=True).stdout
    al = d['alignment']
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768, al


def line_spans(text_lines: list[str], alignment: dict):
    """Start and end (seconds) of each line inside the one-take voice, from character timestamps."""
    chars, starts, ends = alignment['characters'], alignment['character_start_times_seconds'], alignment['character_end_times_seconds']
    full = ''.join(chars)
    spans, pos = [], 0
    for line in text_lines:
        i = full.find(line.strip(), pos)
        if i < 0:
            raise RuntimeError(f'line not found in the voice alignment: {line}')
        j = i + len(line.strip()) - 1
        while j > i and not chars[j].strip():
            j -= 1
        spans.append((float(starts[i]), float(ends[j])))
        pos = j + 1
    return spans


def stretch(seg: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    """Make seg last ratio times as long, pitch kept (ffmpeg atempo)."""
    if abs(ratio - 1) < 0.01:
        return seg
    pcm = (np.clip(seg, -1, 1) * 32767).astype(np.int16).tobytes()
    out = subprocess.run(['ffmpeg', '-v', 'error', '-f', 's16le', '-ar', str(sr), '-ac', '1', '-i', '-', '-af',
                          f'atempo={1 / ratio:.4f}', '-f', 's16le', '-'], input=pcm, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768


def fit(*, video: str, message: str, voice_id: str, out_dir: pathlib.Path, max_seconds: float = 5.1, after: float = 0.0,
        transcript: str | None = None, rounds: int = 4, model_dir: pathlib.Path | None = None) -> dict:
    """Returns {'start', 'duration', 'speech' (wav path), 'lines', 'report'}; writes rhythm.json next to the speech."""
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / 'rhythm.json'
    if done.exists() and (out_dir / 'fitted-speech.wav').exists():   # reruns reuse the voiced, checked fit
        rep = json.loads(done.read_text())
        if rep.get('message') == message and rep.get('video') == str(video):
            w0, w1 = rep['window']
            return {'start': w0, 'duration': round(w1 - w0, 2), 'speech': str(out_dir / 'fitted-speech.wav'),
                    'lines': [x['line'] for x in rep['lines']], 'report': rep}
    model_dir = model_dir or pathlib.Path.home() / '.cache/bhuman-swap'
    cache = pathlib.Path(transcript) if transcript else out_dir / 'carrier-transcript.json'
    words = transcribe(video, cache)
    dur_all = words[-1].end + 0.5
    on_all = loudness(video, 0.0, dur_all)
    _, talk_all = mouth_motion(video, 0.0, dur_all, model_dir)
    phrases = phrases_of(words, talk_all, on_all, 0.0)
    snap_ends(phrases, on_all, 0.0)
    w0, w1, chosen = pick_window(phrases, max_seconds, after)
    slots = [{'start': p.start, 'end': p.end, 'seconds': round(p.end - p.start, 2), 'said': p.text} for p in chosen]

    rate, feedback, best = 4.8 * VOICE_SPEED, '', None
    for rnd in range(rounds):
        for s in slots:
            s['target'] = max(2, round(s['seconds'] * rate))
        lines = write_lines(message, slots, feedback)
        audio, al = tts_timed(' '.join(lines), voice_id)
        spans = line_spans(lines, al)
        ratios = [s['seconds'] / max(0.05, b - a) for s, (a, b) in zip(slots, spans)]
        worst = max(abs(np.log(r)) for r in ratios)
        if best is None or worst < best[0]:
            best = (worst, lines, audio, spans, ratios)
        if all(GOOD_STRETCH[0] <= r <= GOOD_STRETCH[1] for r in ratios):
            break
        spoken = sum(syllables(x) for x in lines) / max(0.1, sum(b - a for a, b in spans))
        rate = 0.5 * rate + 0.5 * spoken
        feedback = '; '.join(f"line {k + 1} (\"{lines[k]}\", {syllables(lines[k])} syllables) takes "
                             f"{spans[k][1] - spans[k][0]:.2f} s for a {slots[k]['seconds']:.2f} s slot: rewrite it with about "
                             f"{max(2, round(syllables(lines[k]) * r))} syllables"
                             for k, r in enumerate(ratios) if not GOOD_STRETCH[0] <= r <= GOOD_STRETCH[1])
    _, lines, audio, spans, ratios = best

    sr = 44100
    track = np.zeros(int((w1 - w0) * sr) + sr // 2, np.float32)
    placed = []
    for s, (a, b), r in zip(slots, spans, ratios):
        seg = audio[max(0, int((a - 0.02) * sr)):int((b + 0.06) * sr)]
        rr = float(np.clip(r, MIN_STRETCH, MAX_STRETCH))
        seg = stretch(seg, sr, rr)
        fade = min(len(seg) // 4, int(0.012 * sr))
        if fade:
            seg[:fade] *= np.linspace(0, 1, fade); seg[-fade:] *= np.linspace(1, 0, fade)
        at = int((s['start'] - w0) * sr)
        end = min(len(track), at + len(seg))
        track[at:end] += seg[:end - at]
        placed.append({'line': None, 'at': round(s['start'] - w0, 2), 'stretch': round(rr, 3)})
    for p, line in zip(placed, lines):
        p['line'] = line
    speech = out_dir / 'fitted-speech.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(sr), '-ac', '1', '-i', '-', str(speech)],
                   input=np.clip(track, -1, 1).tobytes(), check=True)

    match = timing_match(speech_on(track, sr), talk_all, w0)
    report = {'message': message, 'video': str(video), 'window': [round(w0, 2), round(w1, 2)], 'slots': slots,
              'lines': placed, 'rounds': rnd + 1,
              'carrier_words': ' '.join(p.text for p in chosen), **match}
    (out_dir / 'rhythm.json').write_text(json.dumps(report, indent=2))
    return {'start': round(w0, 2), 'duration': round(w1 - w0, 2), 'speech': str(speech), 'lines': lines, 'report': report}


# ---------- 5. check ----------

def timing_match(new_on, talk, w0: float, hop=0.01) -> dict:
    """talk_overlap: share of new speech that lands while the carrier visibly talks (the thing that looks fake when
    low). quiet_kept: share of the carrier's visible silence inside the window where the new voice is quiet too."""
    t = np.arange(len(new_on)) * hop + w0
    idx = np.clip((t * FPS).astype(int), 0, len(talk) - 1)
    carrier = talk[idx]
    speaking = new_on.astype(bool)
    overlap = float((speaking & carrier).sum() / max(1, speaking.sum()))
    quiet = ~carrier
    kept = float((quiet & ~speaking).sum() / max(1, quiet.sum())) if quiet.any() else 1.0
    return {'talk_overlap': round(overlap, 3), 'quiet_kept': round(kept, 3), 'passes': overlap >= MIN_TALK_OVERLAP}


def check_existing(video: str, speech: str, start: float, model_dir: pathlib.Path | None = None) -> dict:
    """Score any speech track already placed at `start` of the carrier (used to measure the old approach)."""
    model_dir = model_dir or pathlib.Path.home() / '.cache/bhuman-swap'
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', speech, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    on = speech_on(a, 16000)
    _, talk = mouth_motion(video, 0.0, start + len(on) * 0.01 + 0.5, model_dir)
    return timing_match(on, talk, start)


# ---------- voice first: the person's real recording leads, the carrier footage is fitted to it ----------

MIN_CUT_PAUSE = 0.25          # a jump cut may only land in a real pause of the voice this long


def voice_groups(words: list[Word], on, t0: float, t1: float, max_group: float, min_pause=MIN_CUT_PAUSE):
    """Split the recording [t0, t1] into pieces that each become one continuous carrier shot. Cuts land in the middle
    of real pauses (jump cuts on breaths look native in reels); a piece longer than max_group is split at its
    longest pause."""
    ws = [w for w in words if w.start >= t0 - 0.05 and w.end <= t1 + 0.05]
    cuts = []                                       # (time, pause length)
    for a, b in zip(ws, ws[1:]):
        i, j = int((a.end - 0.15) / 0.01), int((b.start + 0.15) / 0.01)
        run = best = best_end = 0
        for k in range(max(0, i), min(len(on), j)):
            run = run + 1 if not on[k] else 0
            if run > best:
                best, best_end = run, k
        if best * 0.01 >= 0.1:
            cuts.append((round((best_end - best / 2) * 0.01, 2), best * 0.01))
    bounds = [t0, t1]
    for t, p in sorted(cuts, key=lambda c: -c[1]):  # longest pauses first, until every piece fits
        if p < min_pause and all(b - a <= max_group for a, b in zip(bounds, bounds[1:])):
            break
        if p >= min_pause or any(a < t < b and b - a > max_group for a, b in zip(bounds, bounds[1:])):
            bounds = sorted(bounds + [t])
    pieces = list(zip(bounds, bounds[1:]))
    if any(b - a > max_group for a, b in pieces):
        raise RuntimeError('a stretch of the recording has no pause to cut at and is longer than one render window')
    return pieces


def fit_video_to_voice(*, carrier: str, voice: str, out_dir: pathlib.Path, voice_start: float = 0.0,
                       voice_end: float | None = None, carrier_transcript: str | None = None,
                       voice_transcript: str | None = None, max_group: float = 5.1, lead: float = 0.08,
                       model_dir: pathlib.Path | None = None) -> dict:
    """Pick on-camera talking stretches of the carrier for each piece of the person's real recording and join
    them into one guide video (the voice is never changed). Returns {'guide', 'speech', 'duration', 'report'}."""
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = model_dir or pathlib.Path.home() / '.cache/bhuman-swap'
    vwords = transcribe(voice, pathlib.Path(voice_transcript) if voice_transcript else out_dir / 'voice-transcript.json')
    if voice_end is None:
        voice_end = vwords[-1].end + 0.3
    von_all = loudness(voice, 0.0, voice_end + 0.5)
    pieces = voice_groups(vwords, von_all, voice_start, voice_end, max_group)

    cwords = transcribe(carrier, pathlib.Path(carrier_transcript) if carrier_transcript else out_dir / 'carrier-transcript.json')
    c_end = cwords[-1].end + 0.5
    _, talk = mouth_motion(carrier, 0.0, c_end, model_dir)
    con = loudness(carrier, 0.0, c_end)
    cphr = phrases_of(cwords, talk, con, 0.0)
    starts = sorted({round(max(0.0, p.start - lead), 2) for p in cphr if p.on_camera})

    used, spans, prev_end = [], [], None
    for a, b in pieces:
        d = b - a
        v_on = von_all[int(a / 0.01):int(b / 0.01)]
        options = list(starts) + ([prev_end] if prev_end is not None else [])
        best = None
        for s in options:
            if s + d > c_end or any(s < u1 and s + d > u0 for u0, u1 in used):
                continue                              # never show the same footage twice
            m = timing_match(v_on, talk, s)
            score = m['talk_overlap'] + 0.3 * m['quiet_kept'] + (0.05 if s == prev_end else 0.0)
            if best is None or score > best[0]:
                best = (score, s, m)
        if best is None:
            raise RuntimeError('the carrier has no unused on-camera talking stretch long enough for this recording')
        _, s, m = best
        used.append((s, s + d)); prev_end = round(s + d, 2)
        spans.append({'voice': [round(a, 2), round(b, 2)], 'carrier': [round(s, 2), round(s + d, 2)],
                      'words': ' '.join(w.text for w in vwords if a <= w.start < b), **m})

    parts = []
    for k, sp in enumerate(spans):
        part = out_dir / f'part{k}.mp4'
        s0, s1 = sp['carrier']
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{s0:.3f}', '-t', f'{s1 - s0:.3f}', '-i', carrier, '-an',
                        '-vf', 'fps=30', '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', str(part)], check=True)
        parts.append(part)
    listing = out_dir / 'parts.txt'
    listing.write_text(''.join(f"file '{p.name}'\n" for p in parts))
    guide = out_dir / 'carrier-fitted.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(listing), '-c', 'copy',
                    str(guide)], check=True, cwd=out_dir)
    speech = out_dir / 'voice.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{voice_start:.3f}', '-t', f'{voice_end - voice_start:.3f}',
                    '-i', voice, '-vn', '-ac', '1', '-ar', '44100', str(speech)], check=True)
    # Whole-clip check on the joined guide: does the real voice land while the carrier visibly talks?
    _, gtalk = mouth_motion(str(guide), 0.0, voice_end - voice_start + 0.2, model_dir)
    match = timing_match(von_all[int(voice_start / 0.01):int(voice_end / 0.01)], gtalk, 0.0)
    report = {'voice': str(voice), 'voice_window': [round(voice_start, 2), round(voice_end, 2)], 'carrier': str(carrier),
              'cuts': len(spans) - 1, 'spans': spans, **match}
    (out_dir / 'voice-first.json').write_text(json.dumps(report, indent=2))
    return {'guide': str(guide), 'speech': str(speech), 'duration': round(voice_end - voice_start, 2), 'report': report}
