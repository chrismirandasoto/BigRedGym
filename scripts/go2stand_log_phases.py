"""When did the kick-up hand over to the trained network in a robot log?

The go2stand policy runs STANCE -> KICK -> BALANCE -> FALLEN inside the
exported policy (gym/envs/go2/go2stand_kickup.py), and the deploy does not
log which of those it is in. But the phase depends only on the observations
the policy was given, and control.csv has every one of them. This script
feeds them back through the same kick-up logic, tick by tick, and prints
what it did:

    python scripts/go2stand_log_phases.py logs/deploy/2026-12-07_15-02-11

The network's weights do not matter for the phases, so by default an
untrained bundle is built from this checkout. To also compare the network's
actions in BALANCE with the log, give the bundle that ran:

    python scripts/go2stand_log_phases.py <log_dir> --bundle <bundle_dir>
    python scripts/go2stand_log_phases.py <log_dir> --load_run <run> --checkpoint 5000

"replay error" is the check that this is what the robot ran: in STANCE, KICK
and FALLEN the policy's output does not involve the network, so the replayed
action must equal the logged one. If it does not, the kick-up settings in
this checkout differ from the ones in the bundle that was on the robot.

--csv writes one row per control tick (t, clock, phase, lean, pitch rate,
stage) for plotting.
"""

import argparse
import csv
import math
import os
import sys
import tempfile

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

PHASES = ("STANCE", "KICK", "BALANCE", "FALLEN")
CUSTOM_CTRL = "CUSTOM_CTRL"


def read_control(log_dir):
    """control.csv as a dict of columns: t, state, kp_mult, obs (N x n_obs),
    action (N x 12), plus the observation column names."""
    path = os.path.join(log_dir, "control.csv") if os.path.isdir(log_dir) else log_dir
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if len(r) == len(header)]
    col = {name: i for i, name in enumerate(header)}
    obs_names = [n for n in header if n.startswith("obs_")]
    act_names = [f"action_{i}" for i in range(12)]

    def numbers(names):
        return np.array(
            [
                [float(r[col[n]]) if r[col[n]] != "" else np.nan for n in names]
                for r in rows
            ]
        )

    return {
        "t": numbers(["t"])[:, 0],
        "state": [r[col["state"]] for r in rows],
        "kp_mult": numbers(["kp_mult"])[:, 0] if "kp_mult" in col else None,
        "obs": numbers(obs_names),
        "action": numbers(act_names),
        "obs_names": obs_names,
    }


def piece(obs_names, name, size):
    start = obs_names.index(f"obs_{name}_0")
    return slice(start, start + size)


def replay(policy, log):
    """Feed each CUSTOM_CTRL tick's logged observation through the policy.
    Returns one dict per tick."""
    kickup = policy.kickup
    names = log["obs_names"]
    if "obs_go2stand_command_0" not in names:
        sys.exit(
            "This log has no go2stand_command observation: it is from another "
            "task's policy, not go2stand (see task_name in its meta.json)."
        )
    gyro_i = piece(names, "base_ang_vel", 3)
    grav_i = piece(names, "projected_gravity", 3)
    cmd_i = piece(names, "go2stand_command", 2)
    obs_scale = kickup.obs_scale
    action_scale = kickup.action_scale
    base_pitch = float(kickup.base_pitch)

    ticks, session, prev_clock, prev_in = [], -1, None, False
    with torch.no_grad():
        for n in range(len(log["t"])):
            in_control = (
                log["state"][n] == CUSTOM_CTRL and not np.isnan(log["obs"][n]).any()
            )
            if not in_control:
                prev_in = False
                continue
            obs = torch.tensor(log["obs"][n], dtype=torch.float)
            raw = obs * obs_scale
            clock = float(raw[cmd_i][0])
            # The policy restarts its sequence whenever its clock goes back
            # (every A). The phase it acts in this tick is the one it left
            # the last tick in.
            restart = (not prev_in) or prev_clock is None or clock <= prev_clock
            used = 0 if restart else int(kickup.phase)
            if restart:
                session += 1
            action = policy(obs) * action_scale
            gravity, gyro = raw[grav_i], raw[gyro_i]
            pitch = math.atan2(float(gravity[0]), -float(gravity[2]))
            rate = float(gyro[1])
            logged = log["action"][n]
            ticks.append(
                dict(
                    t=float(log["t"][n]),
                    session=session,
                    clock=clock,
                    b=bool(raw[cmd_i][1] > 0.5),
                    phase=used,
                    next_phase=int(kickup.phase),
                    lean=pitch - base_pitch,
                    rate=rate,
                    tilt=float(kickup.tilt(gravity)),
                    # Sideways: body-y share of gravity as an angle, roll rate.
                    side=math.asin(min(max(float(gravity[1]), -1.0), 1.0)),
                    roll_rate=float(gyro[0]),
                    stage=int(kickup.stage_needed(pitch, rate)),
                    kp_mult=None
                    if log["kp_mult"] is None
                    else float(log["kp_mult"][n]),
                    error=float(np.max(np.abs(action.numpy() - logged)))
                    if not np.isnan(logged).any()
                    else float("nan"),
                )
            )
            prev_clock, prev_in = clock, True
    return ticks


def first(ticks, test):
    return next((k for k in ticks if test(k)), None)


def describe(ticks, kickup, trained):
    """Print one session's timeline (ticks of a single A press)."""
    deg = math.degrees
    a = ticks[0]
    end = ticks[-1]
    kp = "" if a["kp_mult"] is None else f", kp x{a['kp_mult']:.2f}"
    print(
        f"A at t = {a['t']:.2f} s; custom control for {end['clock']:.2f} s "
        f"({len(ticks)} ticks{kp})"
    )

    scripted = [
        k["error"] for k in ticks if k["phase"] != 2 and not math.isnan(k["error"])
    ]
    if scripted:
        worst = max(scripted)
        verdict = (
            "matches the robot" if worst < 1e-3 else "DOES NOT MATCH -- see --help"
        )
        print(f"  replay error outside BALANCE: {worst:.1e} rad ({verdict})")

    b = first(ticks, lambda k: k["b"])
    if b is None:
        print("  B never pressed: stayed in STANCE (the crouch)")
        return
    print(f"  B pressed  {b['clock']:.2f} s after A")

    kick = first(ticks, lambda k: k["phase"] == 1)
    if kick is None:
        print(
            "  NEVER KICKED: B was pressed, but the robot was never still and "
            "upright after the crouch settled"
        )
        return
    print(f"  KICK       {kick['clock']:.2f} s after A")

    balance = first(ticks, lambda k: k["phase"] == 2)
    if balance is None:
        into = end["clock"] - kick["clock"]
        print(
            f"  NO HAND-OVER: custom control ended {into:.2f} s into the kick, "
            "before the network took over"
        )
        return
    # The tick before decided the hand-over; its state is what the network got.
    at = ticks[ticks.index(balance) - 1]
    tk = at["clock"] - kick["clock"]
    limit = int(kickup.handover_stage)
    if at["stage"] <= limit:
        why = f"inside stage {at['stage']} (limit {limit})"
    elif tk >= float(kickup.duration) + float(kickup.grace_s):
        why = f"plan ran out; state only fits stage {at['stage']} (limit {limit})"
    else:
        why = f"kick past its best; state only fits stage {at['stage']} (limit {limit})"
    side = "short of" if at["lean"] < 0 else "past"
    print(
        f"  BALANCE    {tk:.2f} s into the kick -- the network takes over: {why}\n"
        f"             {abs(deg(at['lean'])):.1f} deg {side} the handstand, "
        f"pitching at {at['rate']:+.2f} rad/s"
    )

    held = [k for k in ticks if k["phase"] == 2]
    dt = (held[-1]["clock"] - held[0]["clock"]) / max(len(held) - 1, 1)
    close = sum(k["tilt"] < math.radians(10.0) for k in held) * dt
    fallen = first(ticks, lambda k: k["phase"] == 3)
    last = held[-1]
    side = (
        "BACKWARD (short of the handstand)" if last["lean"] < 0 else "FORWARD (past it)"
    )
    if fallen is not None:
        print(
            f"  FALLEN     {fallen['clock'] - balance['clock']:.2f} s after the "
            f"hand-over, tipped {deg(last['tilt']):.0f} deg {side}"
        )
    else:
        leaning = f", leaning {side}" if last["tilt"] > math.radians(10.0) else ""
        print(
            f"  never latched FALLEN: the network was still in control when custom "
            f"control ended, {deg(last['tilt']):.0f} deg from the handstand{leaning}"
        )
    print(
        f"  network in control for {len(held) * dt:.2f} s, "
        f"{close:.2f} s of it within 10 deg of the handstand "
        f"(closest {deg(min(k['tilt'] for k in held)):.1f} deg)"
    )
    if trained:
        errors = [k["error"] for k in held if not math.isnan(k["error"])]
        print(f"  replay error in BALANCE: {max(errors):.1e} rad")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "log_dir", help="a logs/deploy run directory (or its control.csv)"
    )
    parser.add_argument("--bundle", help="the exported bundle that ran")
    parser.add_argument(
        "--load_run", help="a run in logs/go2stand/ (with --checkpoint)"
    )
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument("--csv", help="write the per-tick phases here")
    args = parser.parse_args()

    from experiments.go2_kickup.deploy_sim import (
        export_checkpoint,
        export_untrained,
        load_policy,
    )

    log = read_control(args.log_dir)
    with tempfile.TemporaryDirectory() as tmp:
        bundle, trained = args.bundle, True
        if args.load_run:
            if args.checkpoint is None:
                parser.error("--load_run needs --checkpoint")
            export_checkpoint(args.load_run, args.checkpoint, tmp)
            bundle = tmp
        elif bundle is None:
            from gym.envs.go2.go2stand_config import Go2StandCfg

            export_untrained(tmp, Go2StandCfg.kickup.handover_stage)
            bundle, trained = tmp, False
        policy, _ = load_policy(bundle)

    ticks = replay(policy, log)
    states = sorted(set(log["state"]))
    print(f"\n{args.log_dir}: {len(log['t'])} control ticks, states {states}")
    if not ticks:
        print("No CUSTOM_CTRL ticks: A was never pressed, so the policy never ran.")
        return
    for session in sorted({k["session"] for k in ticks}):
        print()
        describe([k for k in ticks if k["session"] == session], policy.kickup, trained)

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "t",
                    "session",
                    "clock",
                    "phase",
                    "lean_deg",
                    "pitch_rate",
                    "tilt_deg",
                    "stage",
                ]
            )
            for k in ticks:
                w.writerow(
                    [
                        k["t"],
                        k["session"],
                        k["clock"],
                        PHASES[k["phase"]],
                        math.degrees(k["lean"]),
                        k["rate"],
                        math.degrees(k["tilt"]),
                        k["stage"],
                    ]
                )
        print(f"\nper-tick phases: {args.csv}")


if __name__ == "__main__":
    main()
