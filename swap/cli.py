"""Character swap command line.

  python -m swap.cli identity --name don --video clip.mp4 [--skip 11.5] [--voice-id ID] [--packs DIR]
  python -m swap.cli bench --spec bench.json --out runs/DIR [--budget 8]

A bench spec lists identities and cases (see swap/bench.example.json). Each case is: a source video,
a start time, an identity, and either a speech file, speech text (voiced with the identity's voice) or
nothing (keep the original audio). The bench runs every case on one GPU pod, downloads the results and
writes scorecard.md. The pod is always deleted at the end (and by a watchdog at the budget cap).
"""
from __future__ import annotations

import argparse, json, os, pathlib, shutil, subprocess, tarfile, time, urllib.request

from . import identity as identity_mod
from . import recipe
from .pod_client import Pod

ROOT = pathlib.Path(__file__).resolve().parents[1]


def elevenlabs_key():
    if os.environ.get('ELEVENLABS_API_KEY'):
        return os.environ['ELEVENLABS_API_KEY']
    env = pathlib.Path.home() / 'BHuman/Speakeasy/.env.local'
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith('ELEVENLABS_API_KEY='):
            return line.split('=', 1)[1].strip().strip('"')
    raise RuntimeError('ELEVENLABS_API_KEY not found')


def tts(text, voice_id, path):
    body = {'text': text, 'model_id': 'eleven_multilingual_v2',
            'voice_settings': {'stability': 0.45, 'similarity_boost': 0.85, 'style': 0.1, 'use_speaker_boost': True}}
    req = urllib.request.Request(f'https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128',
                                 data=json.dumps(body).encode(),
                                 headers={'xi-api-key': elevenlabs_key(), 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        pathlib.Path(path).write_bytes(r.read())


def ensure_pack(name, spec, packs_dir):
    pack_file = packs_dir / name / 'identity.json'
    if pack_file.exists():
        return json.loads(pack_file.read_text())
    print(f'building identity pack: {name}')
    return identity_mod.build(name, packs_dir, video=spec.get('video'), photos=spec.get('photos', []),
                              description=spec.get('description'), voice_id=spec.get('voice_id'),
                              skip_seconds=float(spec.get('skip_seconds', 0)))


def wait_for(pod, check_cmd, ok_marker, fail_markers=('Traceback', 'Error:', 'error:'), timeout=2400, log_cmd=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        out = pod.ssh(check_cmd, check=False, capture=True) or ''
        if ok_marker in out:
            return out
        if any(m in out for m in fail_markers):
            raise RuntimeError(out[-1500:])
        time.sleep(20)
    raise TimeoutError(f'waited {timeout}s for {ok_marker}')


def bench(spec_path, out_dir, budget, where=None):
    where = where or {}
    spec = json.loads(pathlib.Path(spec_path).read_text())
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    packs_dir = pathlib.Path(spec.get('packs', out / 'packs'))
    packs = {n: ensure_pack(n, s, packs_dir) for n, s in spec['identities'].items()}
    for c in spec['cases']:
        if c.get('look') and not c.get('blueprint'):   # restyle (a reviewed blueprint can be passed in): keep the person's real performance, change the setting/light/outfit
            from . import restyle
            m = restyle.blueprint(video=c['source'], start=float(c.get('start', 0)), look=c['look'],
                                  out_dir=out / f"{c['case']}-look", look_refs=c.get('look_refs', []))
            c['blueprint'] = m['blueprint']
            print(f"{c['case']}: first frame restyled ({m['model']}, ${m.get('cost')})")
        if c.get('look') and recipe.MODES.get(c.get('mode', ''), {}).get('video_ref') and not c.get('prompt_text'):
            from . import restyle   # the official six-section prompt, written once per case and kept with the run
            rec = restyle.official_prompt(video=c['source'], start=float(c.get('start', 0)),
                                          seconds=float(c.get('duration', 5.0)), look=c['look'], keyart=c['blueprint'],
                                          location=(c.get('look_refs') or [None])[0], out_dir=out / f"{c['case']}-look")
            c['prompt_text'] = rec['prompt']
            print(f"{c['case']}: official restyle prompt written ({rec['model']})")
        if c.get('voice'):               # voice first: the person's real recording leads, the carrier is cut to fit it
            from . import rhythm
            r = rhythm.fit_video_to_voice(carrier=c['source'], voice=c['voice'], out_dir=out / f"{c['case']}-voice",
                                          voice_start=float(c.get('voice_start', 0)), voice_end=c.get('voice_end'),
                                          carrier_transcript=c.get('transcript'), voice_transcript=c.get('voice_transcript'))
            c['carrier'], c['source'], c['start'], c['duration'], c['speech'] = c['source'], r['guide'], 0, r['duration'], r['speech']
            print(f"{c['case']}: carrier cut to the voice in {r['report']['cuts'] + 1} piece(s), "
                  f"talk overlap {r['report']['talk_overlap']:.0%}")
        elif c.get('fit_speech'):          # place and pace the new line on the carrier's own on-camera talking
            from . import rhythm
            voice = packs[c['identity']].get('voice_id')
            if not voice or not c.get('speech_text'):
                raise RuntimeError(f"case {c['case']}: fit_speech needs speech_text and a voice_id")
            r = rhythm.fit(video=c['source'], message=c['speech_text'], voice_id=voice, out_dir=out / f"{c['case']}-rhythm",
                           after=float(c.get('start', 0)), transcript=c.get('transcript'))
            c['speech'], c['start'], c['duration'] = r['speech'], r['start'], r['duration']
            print(f"{c['case']}: speech fitted to {r['start']}-{r['start'] + r['duration']:.2f}s, "
                  f"talk overlap {r['report']['talk_overlap']:.0%}: " + ' / '.join(r['lines']))
        elif c.get('speech_text'):
            voice = packs[c['identity']].get('voice_id')
            if not voice:
                raise RuntimeError(f"identity {c['identity']} has no voice_id for speech_text")
            c['speech'] = str(out / f"{c['case']}-speech.mp3")
            if not pathlib.Path(c['speech']).exists():
                tts(c['speech_text'], voice, c['speech'])
    (out / 'spec.resolved.json').write_text(json.dumps({'spec': spec, 'packs': packs}, indent=2))

    pod = Pod(out / 'pod')
    rec = None
    left = budget
    try:
        # The pod image is 13 GB; hosts without it cached take 10-16 min to pull it (7 of 17 pods on 2026-12-01). A
        # replacement starts the pull from zero elsewhere, so wait long and replace only once.
        for attempt in range(2):
            rec = create_when_available(pod, spec.get('name', 'swap-bench'), left, **where)
            print(f"pod {rec['id']} ({rec['machine']}) at ${rec['costPerHr']}/h, budget ${left:.2f}")
            if pod.wait_ssh(timeout=960):
                break
            gone = pod.delete()
            left = round(left - gone['estimated_usd'], 2)
            print('pod not reachable after 16 min, replacing it:', gone, f'(${left:.2f} of the budget left)')
        else:
            raise RuntimeError('no reachable pod after two tries')
    except BaseException:
        if (pod.dir / 'pod.json').exists() and not (pod.dir / 'cleanup.json').exists():
            print('startup failed; deleting the pod:', pod.delete())   # never leave a pod billing after a crash
        raise
    try:
        tgz = out / 'swapsys.tgz'
        with tarfile.open(tgz, 'w:gz') as t:
            t.add(ROOT / 'swap', arcname='swap', filter=lambda ti: None if '__pycache__' in ti.name else ti)
        pod.ssh('mkdir -p /root/swapsys /root/jobs /comfyui/input')
        pod.put(tgz, '/root/swapsys.tgz')
        pod.ssh('tar -xzf /root/swapsys.tgz -C /root/swapsys')
        args = ' '.join([recipe.LATENTSYNC_COMMIT, *recipe.LATENTSYNC_WEIGHTS, recipe.EASYOCR_VERSION, recipe.RVM_COMMIT])
        pod.ssh(f'(nohup bash /root/swapsys/swap/pod/bootstrap.sh {args} > /root/bootstrap.log 2>&1 < /dev/null &)')
        print('waiting for models, ComfyUI and tools ...')
        wait_for(pod, 'grep -h LORAS_READY /models.log; python3 -c "import urllib.request;urllib.request.urlopen(\'http://127.0.0.1:8188/system_stats\',timeout=5);print(\'COMFY_UP\')" 2>/dev/null',
                 'COMFY_UP', fail_markers=(), timeout=2400)
        wait_for(pod, 'tail -5 /root/bootstrap.log', 'SWAP_READY', fail_markers=('BOOTSTRAP_FAILED',), timeout=1800)
        fetch_profile_assets(pod, {(c.get('profile', 'base'), c.get('mode', 'body')) for c in spec['cases']})
        uploaded = {}
        for c in spec['cases']:
            try:
                run_case(pod, c, packs, packs_dir, uploaded, rec, out)
            except Exception as e:            # one bad case never stops the rest of the benchmark
                print(f"case {c['case']} failed outside the pipeline: {type(e).__name__}: {str(e)[:300]}")
                (out / c['case']).mkdir(exist_ok=True)
                (out / c['case'] / 'error.txt').write_text(f'{type(e).__name__}: {e}')
    finally:
        print('deleting pod:', pod.delete())
    card = scorecard(spec, out)
    (out / 'scorecard.md').write_text(card)
    print(card)


def create_when_available(pod, name, budget, wait_s=1800, every_s=90, **where):
    """RunPod sometimes has no Blackwell GPU free for minutes at a time; wait for one instead of failing."""
    deadline = time.time() + wait_s
    while True:
        try:
            return pod.create(name, budget, **where)
        except RuntimeError as e:
            if 'no Blackwell GPU available' not in str(e) or time.time() + every_s > deadline:
                raise
            print(f'no GPU free right now; trying again in {every_s}s', flush=True)
            time.sleep(every_s)


def fetch_profile_assets(pod, combos):
    """Download the model files each (profile, mode) needs (pinned revisions) onto the pod, once, and wait for them."""
    assets = {}
    for profile, mode in combos:
        assets.update(recipe.profile_assets(profile, mode))
    if not assets:
        return
    lines = [f'python3 /root/swapsys/swap/pod/fetch.py "{url}" /runpod-volume/models/{folder}/{name}'
             for name, (url, folder) in assets.items()]
    script = ' && '.join(lines) + ' && echo ASSETS_READY || echo FETCH_FAILED'
    pod.ssh(f"(nohup bash -c '{script}' > /root/assets.log 2>&1 < /dev/null &)")
    print('fetching profile models:', ', '.join(assets))
    wait_for(pod, 'tail -2 /root/assets.log', 'ASSETS_READY', fail_markers=('FETCH_FAILED',), timeout=2400)


def run_case(pod, c, packs, packs_dir, uploaded, rec, out):
    jobdir = f"/root/jobs/{c['case']}"
    pod.ssh(f'mkdir -p {jobdir}/refs')
    src = c['source']
    if src not in uploaded:
        uploaded[src] = f'/root/jobs/src{len(uploaded)}{pathlib.Path(src).suffix}'
        pod.put(src, uploaded[src])
    pk = packs[c['identity']]
    for r in pk['refs']:
        pod.put(packs_dir / pk['name'] / r, f'{jobdir}/refs/{r}')
    job = {'case': c['case'], 'source': uploaded[src], 'start': c.get('start', 0), 'seed': c.get('seed', 20261130),
           'identity': {'name': pk['name'], 'description': pk['description'], 'refs': [f'{jobdir}/refs/{r}' for r in pk['refs']]},
           'out': f'{jobdir}/out', 'gpu_usd_per_hour': rec['costPerHr'], 'profile': c.get('profile', 'base'),
           'mode': c.get('mode', 'body'), 'lip_pass': c.get('lip_pass', 'auto'),
           'keep_guide_face': bool(c.get('keep_guide_face'))}
    if c.get('blueprint'):
        bp = f'{jobdir}/blueprint.png'; pod.put(c['blueprint'], bp)
        job['blueprint'], job['look'] = bp, c['look']
        job['look_refs'] = []
        for k, pth in enumerate(c.get('look_refs', [])):
            dst = f'{jobdir}/look{k}{pathlib.Path(pth).suffix}'; pod.put(pth, dst); job['look_refs'].append(dst)
        if c.get('prompt_text'):
            job['prompt_text'] = c['prompt_text']
    if c.get('duration'):
        job['duration'] = c['duration']
    if c.get('speech'):
        pod.put(c['speech'], f"{jobdir}/speech{pathlib.Path(c['speech']).suffix}")
        job['speech'] = f"{jobdir}/speech{pathlib.Path(c['speech']).suffix}"
    (out / f"{c['case']}.job.json").write_text(json.dumps(job, indent=2))
    pod.put(out / f"{c['case']}.job.json", f'{jobdir}/job.json')
    print(f"running {c['case']} (spent ${pod.spent()}) ...")
    pod.ssh(f'cd /root/swapsys && (nohup /opt/ls/bin/python -m swap.pod.pipeline {jobdir}/job.json > {jobdir}/run.log 2>&1 < /dev/null &)')
    try:
        wait_for(pod, f'test -f {jobdir}/out/manifest.json && echo MANIFEST_OK; grep -h Traceback {jobdir}/run.log | head -1',
                 'MANIFEST_OK', fail_markers=('Traceback',), timeout=3600)
    except RuntimeError as e:
        print(f"case {c['case']} crashed: {str(e)[:300]}")
    local = out / c['case']
    local.mkdir(exist_ok=True)
    for f in ('manifest.json', 'final.mp4', 'joined.mp4', 'compare.mp4', 'storyboard.jpg'):
        try:
            pod.get(f'{jobdir}/out/{f}', local / f)
        except subprocess.CalledProcessError:
            pass
    pod.get(f'{jobdir}/run.log', local / 'run.log')


def scorecard(spec, out):
    rows = ['| Case | Pass | Likeness (bar) | Original left | Snapback | Lip sync | Leftover graphics | Windows (tries) | GPU | Notes |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for c in spec['cases']:
        mf = out / c['case'] / 'manifest.json'
        if not mf.exists():
            err = (out / c['case'] / 'error.txt')
            note = err.read_text()[:100] if err.exists() else 'see run.log'
            rows.append(f"| {c['case']} | crash | | | | | | | {note} |")
            continue
        m = json.loads(mf.read_text())
        f = m['final']; th = m['thresholds']
        ws = [w for w in m['windows'] if w['type'] == 'window']
        tries = ', '.join(str(len(w['attempts'])) for w in ws)
        rj = out / f"{c['case']}-rhythm" / 'rhythm.json'
        if not rj.exists():
            rj = out / f"{c['case']}-voice" / 'voice-first.json'
        if rj.exists():                  # speech fitted to the carrier's talking: did it land while they talk?
            rr = json.loads(rj.read_text())
            m['reasons'] = m['reasons'] + [f"talk overlap {rr['talk_overlap']:.0%}"]
        rows.append(f"| {c['case']} ({m.get('mode', 'body')}, {m.get('profile', 'base')}) | {'yes' if m['passed'] else 'NO'} | {f['likeness']:.2f} ({th['likeness']:.2f}) | "
                    f"{f['original']:.2f} | {f['snapback_frames']} fr | {f['lipsync'] if f['lipsync'] is not None else '-'} | "
                    f"{(str(round(100 * f['leftover_overlay'])) + '%') if 'leftover_overlay' in f else 'not checked'} | "
                    f"{len(ws)} ({tries}) | ${m['gpu_usd']} / {m['timings']['total_s']:.0f}s | {'; '.join(m['reasons'])[:120]} |")
    return '\n'.join(rows) + '\n'


def main():
    ap = argparse.ArgumentParser(prog='swap')
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('identity'); i.add_argument('--name', required=True); i.add_argument('--video'); i.add_argument('--photos', nargs='*', default=[])
    i.add_argument('--skip', type=float, default=0); i.add_argument('--voice-id'); i.add_argument('--description'); i.add_argument('--packs', default='packs')
    b = sub.add_parser('bench'); b.add_argument('--spec', required=True); b.add_argument('--out', required=True); b.add_argument('--budget', type=float, default=8.0)
    b.add_argument('--gpu', action='append', help='RunPod GPU type id(s), in order of preference')
    b.add_argument('--cloud', choices=['SECURE', 'COMMUNITY'])
    b.add_argument('--max-rate', type=float, help='hourly ceiling (default 3.0)')
    j = sub.add_parser('judge'); j.add_argument('--a', required=True); j.add_argument('--b', required=True); j.add_argument('--frames', type=int, default=4)
    a = ap.parse_args()
    if a.cmd == 'judge':
        from .judge import judge
        print(json.dumps(judge(pathlib.Path(a.a), pathlib.Path(a.b), a.frames), indent=2))
        return
    if a.cmd == 'identity':
        print(json.dumps(identity_mod.build(a.name, pathlib.Path(a.packs), video=a.video, photos=a.photos, description=a.description,
                                            voice_id=a.voice_id, skip_seconds=a.skip), indent=2))
    else:
        where = {k: v for k, v in (('gpus', a.gpu), ('cloud', a.cloud), ('max_rate', a.max_rate)) if v}
        bench(a.spec, a.out, a.budget, where)


if __name__ == '__main__':
    main()
