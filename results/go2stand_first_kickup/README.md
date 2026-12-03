# go2stand: first successful kick-up and handstand (sim)

Snapshot of 2026-12-03, branch `go2stand-first-kickup-handstand`. It is the
first version where the full sequence works end to end: four-leg stance,
then kick-up, then the trained policy holding the handstand. All of it runs
in our own controller; Unitree's native handstand is never used. Kept as a
fallback to test from if later work regresses.

**Video:** [kickup_hold_Dec03_21-32-33_1250.mp4](kickup_hold_Dec03_21-32-33_1250.mp4)
(MuJoCo, nominal robot, the deploy controller exactly as it runs on the robot).

## What is in it

| Piece | Where |
|---|---|
| Kick-up plan (trajectory optimization, front feet planted, no jump) | `go2_deploy/go2stand/kickup_plan.npz`, made by `experiments/go2_kickup/optimize.py` |
| Balance policy | `logs/go2stand/Dec03_21-32-33_/model_1250.pt` (1500-iteration run, commit 890a364, seed 1) |
| Deploy controller: stance, then kick-up, then balance, on the remote | `go2_deploy/go2stand/` |
| Whole-controller simulation and video | `experiments/go2_kickup/closed_loop.py` |

Remote: **A** takes over from a still four-leg stand and eases into the
kick-up's start pose (2 s). **B** kicks up, then hands over to the policy.
**X** is the e-stop. Hand-over happens once the IMU says the robot is
somewhere the policy can catch, or once the kick is past its best moment.

## How well it works

| Test | Result |
|---|---|
| Kick-up and hold, nominal robot | Hand-over 2.05 s after B, then **10/10 s in a handstand**, front feet within 1.5 cm |
| Kick-up and hold, 20 draws of the training's sim-to-real errors (latency 0-20 ms, kp/kd ±10%, motor strength 0.9-1.05, friction 0.6-1.1, encoder offsets ±0.02 rad) | **7/20 hold**. Every hand-over at curriculum stage 0 holds; hand-overs at stage 5-11 fall within 1 s |
| Policy alone, 32 robots from the handstand, 10 s | None fall. In the gate 91-94% of the time (stepping allowed), but **0/32 hold 5 s unbroken**: brief body-rate and COM-speed spikes break the clock |
| Strict gate (both front feet always loaded) | 0/32. The policy steps in place on its front feet at about 5-6 Hz, which the strict gate fails and which we accept |

**Not reliable for the real robot yet.** The policy never got past
curriculum stage 0: training only ever started it from almost exactly
upright, so it catches clean hand-overs and drops messy ones. The cause is
known. Curriculum promotion is judged on training episodes, which carry
exploration noise, so it can never pass. Fixing that is the next run.

## Reproduce

```bash
# full sequence in sim, nominal, then 20 sim-to-real draws
.venv/bin/python -m experiments.go2_kickup.closed_loop \
    --load_run Dec03_21-32-33_ --checkpoints 1250 --draws 20
# video
.venv/bin/python -m experiments.go2_kickup.closed_loop \
    --load_run Dec03_21-32-33_ --checkpoints 1250 --video out.mp4
# policy alone against the gate
.venv/bin/python scripts/go2stand_strict_gate.py \
    --runs Dec03_21-32-33_ --checkpoint 1250 --stepping [--no_s2r]
```

On the robot (see README_DEPLOY.md for the SDK setup):

```bash
python -m go2_deploy.deploy <interface> --task go2stand \
    --load_run Dec03_21-32-33_ --checkpoint 1250
```

First real tests need a mat, a sling or harness, and a spotter. The e-stop
damps the motors, which drops the robot from about 0.6 m.

## Next

1. Judge curriculum promotion on noise-free episodes, so the policy trains
   on harder starts (the kick-up needs stage 8-10).
2. Cap the exploration noise. It reached std 5-6 on the rear calves, which
   then flail throughout training.
3. Then: feedback during the kick's swing phase to make hand-overs cleaner,
   and deploy-side watchdogs (tighter tilt limit, joint-speed cutoff).
