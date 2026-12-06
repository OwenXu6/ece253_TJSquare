#!/bin/zsh
# GPU queue (sequential: 16 GB unified memory). Validation only.
cd "$(dirname "$0")"
while ! grep -q UNET_DONE logs/train_unet.log 2>/dev/null; do sleep 60; done
R() { python3 -W ignore run.py restore -j 4 "$@"; }
R -m mprnet -s synth:val:motion -s sdqa:val:motion
python3 -W ignore train_mprnet.py --eta 0
python3 -W ignore train_mprnet.py --eta 0.1
R -m mprnet:weights=runs/mprnet_ft_eta0/best.pth -m mprnet:weights=runs/mprnet_ft_eta0.1/best.pth -s synth:val:motion -s sdqa:val:motion
echo GPU_STAGE_DONE
