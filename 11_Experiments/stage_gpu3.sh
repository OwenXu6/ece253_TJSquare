#!/bin/zsh
# GPU queue 3 (after queue 2): robustness of fine-tuned MPRNet on non-blurred captures; own pilot photos.
cd "$(dirname "$0")"
while ! grep -q GPU2_DONE logs/stage_gpu2.log 2>/dev/null; do sleep 60; done
F="mprnet:weights=runs/mprnet_ft_eta0/best.pth"
python3 -W ignore run.py run -j 8 -m input -m mprnet -m $F -m "$F>morph:close=15" -s sdqa:test:clean -s sdqa:test:illumination --name test_mprnet_on_sharp
python3 -W ignore own_pilot.py
echo GPU3_DONE
