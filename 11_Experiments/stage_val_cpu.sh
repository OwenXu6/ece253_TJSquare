#!/bin/zsh
# Validation-only tuning of the classical methods (CPU). Test splits are NOT touched here.
cd "$(dirname "$0")"
P() { python3 -W ignore run.py run -j 8 "$@"; }
# A. illumination: closing size (proposal candidates 15/31/61)
P -m input -m morph:close=15 -m morph:close=31 -m morph:close=61 \
   -s synth:val:illumination -s sdqa:val:illumination -s sdqa:val:clean -s sd7k:val --name val_illum_morph
# B1. Wiener with the TRUE kernel (diagnostic only): lambda x boundary on synthetic motion
P -m input -m wiener_oracle:lam=0.001,boundary=none -m wiener_oracle:lam=0.01,boundary=none -m wiener_oracle:lam=0.1,boundary=none \
   -m wiener_oracle:lam=0.001,boundary=reflect -m wiener_oracle:lam=0.01,boundary=reflect -m wiener_oracle:lam=0.1,boundary=reflect \
   -m wiener_oracle:lam=0.001,boundary=taper -m wiener_oracle:lam=0.01,boundary=taper -m wiener_oracle:lam=0.1,boundary=taper \
   -s synth:val:motion --name val_wiener_oracle
# B2. blind Wiener (PSF search by OCR confidence): lambda on synthetic + real motion
P -m input -m wiener:lam=0.001,boundary=reflect -m wiener:lam=0.01,boundary=reflect -m wiener:lam=0.1,boundary=reflect \
   -s synth:val:motion -s sdqa:val:motion --name val_wiener_blind_lam
echo STAGE_VAL_CPU_DONE
