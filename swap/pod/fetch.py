"""Download one model file on the pod with the system Python (the pod image has no curl).
Resumes partial downloads and retries. Usage: python3 fetch.py URL DEST"""
import os, sys, time, urllib.request


def fetch(url, dest, tries=6):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + '.part'
    for attempt in range(tries):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            req = urllib.request.Request(url, headers={'User-Agent': 'bhuman-swap', **({'Range': f'bytes={have}-'} if have else {})})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, 'ab' if have and r.status == 206 else 'wb') as f:
                while True:
                    chunk = r.read(8 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(part, dest)
            return
        except Exception as e:
            print(f'retry {attempt + 1}: {type(e).__name__}: {e}', flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f'FETCH_FAILED {url}')


if __name__ == '__main__':
    fetch(sys.argv[1], sys.argv[2])
    print('fetched', sys.argv[2], flush=True)
