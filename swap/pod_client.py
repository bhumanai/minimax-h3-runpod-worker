"""One short-lived RunPod GPU pod with a hard budget: a detached watchdog deletes it when the estimated
cost reaches the cap, even if the caller crashes. Uses the GraphQL API (rest.runpod.io no longer resolves)."""
from __future__ import annotations

import base64, http.client, json, pathlib, subprocess, sys, time, tomllib, urllib.error, urllib.request

from . import recipe

# Blackwell only: the H3 text encoder is NVFP4. Cheapest first.
GPUS = ('NVIDIA RTX PRO 6000 Blackwell Server Edition', 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'NVIDIA B200')
SSH_KEY = pathlib.Path.home() / '.ssh/id_ed25519'
# Datacenters whose pods never finished pulling our image (Romania, twice on 2026-11-30). A pod placed
# there is terminated at once (seconds of billing) and a new one is requested.
AVOID_LOCATIONS = {'RO'}
# Hourly price ceiling. A $2.50 budget once let a $8.99/h B200 through when no RTX PRO 6000 was free; it spent
# the whole budget pulling the image (2026-12-02). Pricier GPUs need an explicit max_rate.
MAX_RATE = 3.0

# Starts sshd, downloads the H3 weights (base image script), pins ComfyUI, fetches the pinned LoRAs, starts ComfyUI.
STARTUP = r'''
mkdir -p /run/sshd /root/.ssh; chmod 700 /root/.ssh
printf "%s\n" "$PUBLIC_KEY" > /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A; /usr/sbin/sshd -e
( python -u /download_models.py > /models.log 2>&1 && echo MODELS_READY >> /models.log
  cd /comfyui && git fetch -q --depth 1 https://github.com/Comfy-Org/ComfyUI.git __COMMIT__ && git checkout -q --detach FETCH_HEAD \
    && (uv pip install --python /opt/venv/bin/python -q -r requirements.txt || /opt/venv/bin/python -m pip install -q -r requirements.txt) \
    && echo COMFY_PINNED >> /models.log
  mkdir -p /runpod-volume/models/loras && cd /runpod-volume/models/loras
  __LORAS__
  echo LORAS_READY >> /models.log
  cd /comfyui && python main.py --listen 127.0.0.1 --port 8188 --extra-model-paths-config /comfyui/extra_model_paths.yaml > /comfy.log 2>&1 ) &
sleep infinity
'''


def _key():
    return tomllib.loads((pathlib.Path.home() / '.runpod/config.toml').read_text())['apikey']


def gql(query, variables=None, tries=None):
    """RunPod GraphQL. Reads and podTerminate are retried on dropped connections (a status check once crashed a run,
    2026-12-01); creating a pod is never retried here, since a lost reply may still have started one."""
    if tries is None:
        q = query.lstrip()
        tries = 1 if (q.startswith('mutation') and 'podTerminate' not in q) else 4
    for attempt in range(tries):
        req = urllib.request.Request('https://api.runpod.io/graphql?api_key=' + _key(),
                                     data=json.dumps({'query': query, 'variables': variables or {}}).encode(),
                                     headers={'Content-Type': 'application/json', 'User-Agent': 'bhuman-swap'})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            break
        except (OSError, http.client.HTTPException) as e:   # URLError, timeouts, resets, RemoteDisconnected
            if attempt + 1 >= tries or (isinstance(e, urllib.error.HTTPError) and e.code < 500):
                raise
            time.sleep(3 * (attempt + 1))
    if d.get('errors'):
        raise RuntimeError(json.dumps(d['errors'])[:600])
    return d['data']


def startup_script() -> str:
    loras = '\n  '.join(
        f'[ -s {name} ] || python3 -c "import urllib.request,os;urllib.request.urlretrieve(\'{url}\',\'{name}.part\');os.replace(\'{name}.part\',\'{name}\')"'
        for name, url in recipe.LORA_URLS.items())
    return STARTUP.replace('__COMMIT__', recipe.COMFYUI_COMMIT).replace('__LORAS__', loras)


def gpu_price(gpu, cloud='SECURE'):
    """RunPod's hourly price for one GPU of this type in the given cloud, or None if it does not say."""
    try:
        field = 'securePrice' if cloud == 'SECURE' else 'communityPrice'
        d = gql('query($id: String) { gpuTypes(input: {id: $id}) { %s } }' % field, {'id': gpu})['gpuTypes']
        return float(d[0][field]) if d and d[0].get(field) else None
    except Exception:
        return None


def terminate(pid, tries=12):
    """Terminate a pod and wait until RunPod no longer lists it."""
    for _ in range(tries):
        try:
            gql('mutation($id: String!) { podTerminate(input: {podId: $id}) }', {'id': pid})
        except Exception:
            pass
        try:
            if not gql('query($id: String!) { pod(input: {podId: $id}) { id } }', {'id': pid})['pod']:
                return True
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError(f'pod {pid} deletion not confirmed; delete it in RunPod')


class Pod:
    def __init__(self, state_dir: pathlib.Path):
        self.dir = pathlib.Path(state_dir); self.dir.mkdir(parents=True, exist_ok=True)

    @property
    def rec(self):
        return json.loads((self.dir / 'pod.json').read_text())

    def create(self, name: str, budget_usd: float, max_rate: float = MAX_RATE, gpus=None, cloud: str = 'SECURE'):
        gpus = tuple(gpus or GPUS)
        if (self.dir / 'pod.json').exists() and not (self.dir / 'cleanup.json').exists():
            raise RuntimeError('a pod is already recorded here; delete it first')
        for f in ('pod.json', 'cleanup.json', 'connection.json', 'known_hosts'):
            (self.dir / f).unlink(missing_ok=True)
        args = 'bash -c "echo ' + base64.b64encode(startup_script().encode()).decode() + ' | base64 -d | bash"'
        inp = {'cloudType': cloud, 'gpuCount': 1, 'gpuTypeId': gpus[0], 'name': name, 'imageName': recipe.BASE_IMAGE,
               'dockerArgs': args, 'containerDiskInGb': 160, 'volumeInGb': 0, 'ports': '22/tcp', 'supportPublicIp': True,
               'minMemoryInGb': 64, 'minVcpuCount': 8,
               'env': [{'key': 'PUBLIC_KEY', 'value': SSH_KEY.with_suffix('.pub').read_text().strip()},
                       {'key': 'MINIMAX_H3_LICENSE_ACCEPTED', 'value': '1'}]}
        d, errors = None, []
        for gpu in gpus:
            price = gpu_price(gpu, cloud)
            if price is not None and (price * 0.25 > budget_usd or price > max_rate):   # checked before deploying
                errors.append(f'{gpu}: ${price}/h is too much for a ${budget_usd} budget' if price * 0.25 > budget_usd
                              else f'{gpu}: ${price}/h is above the ${max_rate}/h ceiling')
                continue
            for _ in range(3):
                try:
                    d = gql('mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) '
                            '{ id costPerHr machine { gpuDisplayName location } } }', {'input': {**inp, 'gpuTypeId': gpu}})['podFindAndDeployOnDemand']
                except RuntimeError as e:
                    errors.append(f'{gpu}: {e}'[:200]); d = None
                    break
                loc = ((d or {}).get('machine') or {}).get('location')
                if d and loc in AVOID_LOCATIONS:
                    print(f'pod {d["id"]} landed in {loc}, where pods get stuck; replacing it', flush=True)
                    terminate(d['id'])
                    errors.append(f'{gpu}: placed in {loc}'); d = None
                    continue
                break
            if d:
                break
        if not d:
            if errors and all('too much for a' in e for e in errors):   # only a bigger budget would help
                raise RuntimeError('budget too small for any Blackwell GPU: ' + ' | '.join(errors))
            raise RuntimeError('no Blackwell GPU available: ' + ' | '.join(errors))
        if float(d['costPerHr']) * 0.25 > budget_usd:      # the budget must cover at least 15 minutes (one short case)
            terminate(d['id'])        # it is already deployed and billing; never leave a refused pod running
            raise RuntimeError(f"GPU costs ${d['costPerHr']}/h, too much for a ${budget_usd} budget (pod {d['id']} terminated)")
        rec = {'id': d['id'], 'costPerHr': float(d['costPerHr']), 'created': time.time(), 'machine': d.get('machine'),
               'budget_usd': budget_usd}
        rec['deadline'] = rec['created'] + (budget_usd - 0.2) / rec['costPerHr'] * 3600
        (self.dir / 'pod.json').write_text(json.dumps(rec, indent=2))
        log = (self.dir / 'watch.log').open('a')
        subprocess.Popen([sys.executable, '-m', 'swap.pod_client', 'watch', str(self.dir)], stdout=log, stderr=log,
                         start_new_session=True, cwd=pathlib.Path(__file__).resolve().parents[1])
        return rec

    def spent(self):
        return round((time.time() - self.rec['created']) * self.rec['costPerHr'] / 3600, 2)

    def status(self):
        d = gql('query($id: String!) { pod(input: {podId: $id}) { id desiredStatus runtime { uptimeInSeconds '
                'ports { ip isIpPublic privatePort publicPort } } } }', {'id': self.rec['id']})['pod']
        if not d:
            return {'gone': True}
        ports = (d.get('runtime') or {}).get('ports') or []
        ssh = [p for p in ports if p['privatePort'] == 22 and p['isIpPublic']]
        if ssh:
            (self.dir / 'connection.json').write_text(json.dumps({'host': ssh[0]['ip'], 'port': ssh[0]['publicPort']}))
        return {'status': d['desiredStatus'], 'uptime': (d.get('runtime') or {}).get('uptimeInSeconds'),
                'ssh': bool(ssh), 'spent_usd': self.spent()}

    def wait_ssh(self, timeout=1500):
        t0, shown = time.time(), 0
        while time.time() - t0 < timeout:
            st = self.status()
            if st.get('ssh') and self.ssh('true', check=False, quiet=True) == 0:
                print(f'pod reachable after {(time.time() - t0) / 60:.1f} min', flush=True)
                return True
            if time.time() - shown >= 120:      # a container that never reports uptime is still pulling its image
                shown = time.time()
                print(f"  {(time.time() - t0) / 60:.0f} min: {st.get('status')}, "
                      f"{'container up ' + str(st.get('uptime')) + 's' if st.get('uptime') else 'still pulling the image'}", flush=True)
            time.sleep(20)
        return False

    def delete(self):
        pid = self.rec['id']
        try:
            terminate(pid)
        except RuntimeError:
            raise RuntimeError('pod deletion not confirmed; run delete again')
        rec = {'pod_id': pid, 'deleted': True, 'estimated_usd': self.spent()}
        (self.dir / 'cleanup.json').write_text(json.dumps(rec))
        return rec

    def _ssh_base(self, scp=False):
        c = json.loads((self.dir / 'connection.json').read_text())
        return (['scp' if scp else 'ssh', '-i', str(SSH_KEY), '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=accept-new',
                 '-o', 'UserKnownHostsFile=' + str(self.dir / 'known_hosts'), '-o', 'ConnectTimeout=15',
                 '-o', 'ServerAliveInterval=30', '-o', 'LogLevel=ERROR', '-P' if scp else '-p', str(c['port'])]
                + ([] if scp else ['root@' + c['host']]), c['host'])

    def ssh(self, cmd, check=True, quiet=False, capture=False):
        base, _ = self._ssh_base()
        for attempt in range(3):
            r = subprocess.run(base + [cmd], capture_output=capture or quiet, text=True)
            if r.returncode != 255:
                break
            time.sleep(5)
        if check and r.returncode != 0:
            raise RuntimeError(f'ssh failed ({r.returncode}): {cmd[:120]}')
        return r.stdout if capture else r.returncode

    def _scp(self, args, tries=4):
        """Copies retry on connection drops (exit 255); a missing remote file fails at once."""
        base, _ = self._ssh_base(scp=True)
        for attempt in range(tries):
            r = subprocess.run(base + args, capture_output=True, text=True)
            if r.returncode == 0:
                return
            if r.returncode != 255 or attempt == tries - 1:
                raise subprocess.CalledProcessError(r.returncode, args, r.stdout, r.stderr)
            time.sleep(5 * (attempt + 1))

    def put(self, local, remote):
        _, host = self._ssh_base(scp=True)
        self._scp(['-r', str(local), f'root@{host}:{remote}'])

    def get(self, remote, local):
        _, host = self._ssh_base(scp=True)
        self._scp(['-r', f'root@{host}:{remote}', str(local)])


if __name__ == '__main__' and sys.argv[1] == 'watch':
    pod = Pod(pathlib.Path(sys.argv[2]))
    while time.time() < pod.rec['deadline']:
        if (pod.dir / 'cleanup.json').exists():
            sys.exit(0)
        time.sleep(15)
    while not (pod.dir / 'cleanup.json').exists():
        try:
            print(json.dumps(pod.delete()), flush=True)
        except Exception as e:
            print(type(e).__name__, str(e)[:200], flush=True); time.sleep(15)
