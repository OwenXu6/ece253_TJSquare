#!/bin/zsh
# TEST evaluation of the FROZEN classical methods (config/frozen.json). Run once.
cd "$(dirname "$0")"
P() { python3 -W ignore run.py run -j 8 "$@"; }
I="morph:close=15"; D="wiener:lam=0.01,boundary=reflect"
P -m input -m $I -s synth:test:illumination -s sdqa:test:illumination -s sdqa:test:clean -s sd7k:test -s kligler -s jung --name test_illum_classical
P -m input -m $D -m wiener_oracle:lam=0.001,boundary=reflect -s synth:test:motion -s hradis:n_00 --name test_motion_classical_synth
P -m input -m $D -s sdqa:test:motion --name test_motion_classical_real
P -m input -m $I -m $D -m "$I>$D" -m "$D>$I" -s synth:test:combined -s sdqa:test:combined --name test_joint_classical
echo TEST_CLASSICAL_DONE
