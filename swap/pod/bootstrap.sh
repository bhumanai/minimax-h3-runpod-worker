#!/bin/bash
# Pod-side tools for the swap pipeline: LatentSync (lip pass + SyncNet scoring), insightface (face prints),
# EasyOCR (on-screen text), RVM (person cutout). Idempotent; prints SWAP_READY when everything works.
set -euo pipefail
trap 'echo BOOTSTRAP_FAILED at line $LINENO' ERR
LS_COMMIT=$1; LS_WEIGHTS_REPO=$2; LS_WEIGHTS_REV=$3; EASYOCR_VERSION=$4; RVM_COMMIT=$5

if ! command -v c++ >/dev/null; then
  # Some hosts cannot reach the default Ubuntu mirrors on port 80, and on 2026-12-01 one could not reach kernel.org
  # either; try HTTPS mirrors in turn, then the image's own sources, until g++ installs.
  mv /etc/apt/sources.list.d/ubuntu.sources /root/ubuntu.sources.bak 2>/dev/null || true
  rm -f /etc/apt/sources.list.d/cuda*.list
  for MIRROR in https://mirrors.edge.kernel.org/ubuntu https://mirrors.mit.edu/ubuntu https://mirror.us.leaseweb.net/ubuntu \
                https://mirrors.ocf.berkeley.edu/ubuntu https://ftp.halifax.rwth-aachen.de/ubuntu original; do
    rm -f /etc/apt/sources.list.d/mirror.sources
    if [ "$MIRROR" = original ]; then
      cp /root/ubuntu.sources.bak /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null || true
    else
      printf 'Types: deb\nURIs: %s\nSuites: noble noble-updates\nComponents: main universe\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n' "$MIRROR" > /etc/apt/sources.list.d/mirror.sources
    fi
    echo "apt mirror: $MIRROR" >> /root/gpp.log
    if timeout 120 apt-get update -qq >> /root/gpp.log 2>&1 && \
       DEBIAN_FRONTEND=noninteractive timeout 600 apt-get install -y -qq g++ >> /root/gpp.log 2>&1; then
      break
    fi
    rm -f /etc/apt/sources.list.d/ubuntu.sources
  done
fi
# Some hosts install g++ without the c++ alias that pip builds call (insightface failed this way on 2026-12-01).
if ! command -v c++ >/dev/null; then
  GXX=$(command -v g++ || ls /usr/bin/g++-* 2>/dev/null | head -1 || true)
  [ -n "$GXX" ] && ln -sf "$GXX" /usr/local/bin/c++
fi
command -v c++ >/dev/null || { echo "no C++ compiler after apt install"; tail -20 /root/gpp.log 2>/dev/null; false; }
export CXX=c++ CC=gcc

if [ ! -d /root/LatentSync ]; then
  git clone -q https://github.com/bytedance/LatentSync.git /root/LatentSync
fi
cd /root/LatentSync && git checkout -q "$LS_COMMIT"
if [ ! -x /opt/ls/bin/python ]; then
  uv venv -q /opt/ls --python 3.10
  uv pip install -q --python /opt/ls/bin/python torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  grep -v -i -E '^(torch|torchvision|torchaudio|xformers|--extra-index-url)' requirements.txt > /root/ls-req.txt
  uv pip install -q --python /opt/ls/bin/python -r /root/ls-req.txt huggingface_hub "easyocr==$EASYOCR_VERSION"
fi
/opt/ls/bin/python - <<PY
from huggingface_hub import snapshot_download
snapshot_download('$LS_WEIGHTS_REPO', revision='$LS_WEIGHTS_REV', local_dir='/root/LatentSync/checkpoints')
import torch, cv2
torch.hub.load('PeterL1n/RobustVideoMatting:$RVM_COMMIT', 'mobilenetv3', trust_repo=True)
import easyocr; easyocr.Reader(['en'], gpu=True, verbose=False)
from insightface.app import FaceAnalysis
FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider']).prepare(ctx_id=0, det_size=(640, 640))
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))
PY
echo SWAP_READY
