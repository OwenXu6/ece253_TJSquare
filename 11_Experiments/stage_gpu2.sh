#!/bin/zsh
# GPU queue 2: MPRNet joint validation, then test evaluations of the frozen learned methods.
cd "$(dirname "$0")"
P() { python3 -W ignore run.py run -j 8 "$@"; }
F="mprnet:weights=runs/mprnet_ft_eta0/best.pth"
M="mprnet"
I="morph:close=15"
U="unet:ckpt=gain_ub_s"
D="wiener:lam=0.01,boundary=reflect"

# 1) VALIDATION: joint pairs with MPRNet, both orders (order selection)
P -m $F -m "$I>$F" -m "$F>$I" -m "$U>$F" -m "$F>$U" -s synth:val:combined -s sdqa:val:combined --name val_joint_mprnet
echo VAL_JOINT_DONE

# 2) TEST: motion blur, pretrained vs fine-tuned (frozen) MPRNet
P -m input -m $M -m $F -s synth:test:motion -s sdqa:test:motion -s hradis:n_00 --name test_motion_mprnet
echo TEST_MOTION_DONE

# 3) TEST: joint artifacts, all four pairings in both orders (+ single modules)
P -m input -m $U -m $F -m "$U>$D" -m "$D>$U" -m "$I>$F" -m "$F>$I" -m "$U>$F" -m "$F>$U" -s synth:test:combined -s sdqa:test:combined --name test_joint_learned
echo GPU2_DONE
