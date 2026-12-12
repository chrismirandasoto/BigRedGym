"""Figures from a go2stand robot log: the kick-up, the hand-over and the catch.

    python scripts/go2stand_log_plots.py <log_dir> [<log_dir> ...] \\
        --out output/robot_logs --bundle <bundle that ran> \\
        --load_run Dec07_05-34-30_ --checkpoint 5000

Every kick in the logs (an A press followed by B) becomes one series. With
--bundle and/or --load_run/--checkpoint the same kick is also run in the
deploy-loop simulation (experiments/go2_kickup/deploy_sim.py, nominal robot)
with that network, as a reference: --bundle for the bundle that was on the
robot, --load_run for another training run.

Writes these PNGs and summary.json to --out (3 and 4 only with a reference):
    1_pitch_robot.png             body pitch, robot kicks, kick to fall
    2_pitch_rate_robot.png        pitch rate, robot kicks
    3_pitch_simulation.png        body pitch, the simulated networks
    4_pitch_rate_simulation.png   pitch rate, the simulated networks
    5_sideways.png                robot kicks: sideways lean, kick to fall
    6_commands.png                robot kicks: output and motor target, one thigh
    6b_commands_with_ours.png     the same, plus the --load_run network in sim
    7_motor_torque.png            measured motor torque against the PD law's
    8_left_right_commands.png     robot kicks: left vs right front-leg commands
"""

import argparse
import json
import math
import os
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.go2stand_log_phases import PHASES, read_control, replay  # noqa: E402

# Unitree motor order (lowstate.csv, lowcmd_q_*) and the policy's joint order
# (action_*): FL FR RL RR, each hip thigh calf.
UNITREE = [
    f"{leg}_{j}" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")
]
POLICY = [
    f"{leg}_{j}" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf")
]
JOINT = "FR_thigh"  # the joint figures 3 and 4 show

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ROBOT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order
SIM_COLORS = ["#8a8a8a", "#191919"]  # neutral inks: references, not series


class Attempt:
    """One kick: control ticks (c) and, for the robot, motor samples (low)."""

    def __init__(self, label, color, c, low=None, note=""):
        self.label, self.color, self.low, self.note = label, color, low, note
        t_kick = c.t[c.phase == "KICK"].iloc[0]
        self.c = c.assign(tk=c.t - t_kick)
        self.t_kick = t_kick
        self.handover = self.c.tk[self.c.phase == "BALANCE"].iloc[0]
        fallen = self.c.tk[self.c.phase == "FALLEN"]
        self.fell = float(fallen.iloc[0]) if len(fallen) else None

    def balance(self, most=1.5):
        """Ticks with the network in control, at most ``most`` s of them."""
        end = self.handover + most
        if self.fell is not None:
            end = min(end, self.fell - 0.015)  # the last tick already gave up
        return self.c[(self.c.tk >= self.handover) & (self.c.tk < end)]


def control_frame(log, ticks):
    """The CUSTOM_CTRL ticks of a control log with their replayed phase."""
    rows = [n for n, s in enumerate(log["state"]) if s == "CUSTOM_CTRL"]
    if len(rows) != len(ticks):
        raise ValueError("replay skipped ticks; cannot line the log up with it")
    c = pd.DataFrame(
        {
            "t": [k["t"] for k in ticks],
            "session": [k["session"] for k in ticks],
            "phase": [PHASES[k["phase"]] for k in ticks],
            # Unwrapped, so a fall forward past 180 deg does not jump.
            "lean": np.degrees(np.unwrap([k["lean"] for k in ticks])),
            "rate": [k["rate"] for k in ticks],
            "side": [math.degrees(k["side"]) for k in ticks],
            "roll_rate": [k["roll_rate"] for k in ticks],
        }
    )
    for n, name in enumerate(POLICY):
        c["action_" + name] = log["action"][rows, n]
    return c


def robot_attempts(log_dir, policy, prefix, first_color):
    log = read_control(log_dir)
    c = control_frame(log, replay(policy, log))
    raw = pd.read_csv(os.path.join(log_dir, "control.csv"))
    # A log cut off mid-write ends in a partial row; read_control drops it too.
    raw = raw.dropna(subset=["kp_mult"])
    raw = raw[raw.state == "CUSTOM_CTRL"].reset_index(drop=True)
    for n, name in enumerate(UNITREE):
        c["cmd_" + name] = raw[f"lowcmd_q_{n}"].values
    # The deploy's moving average of the network output (95 ms time constant):
    # the motor target is exactly the handstand pose plus this.
    for n, name in enumerate(POLICY):
        c["target_" + name] = raw[f"smoothed_action_{n}"].values
    c["kp"] = (raw.kp * raw.kp_mult).values
    c["kd"] = (raw.kd * raw.kd_mult).values

    cols = ["t"] + [f"motor{n}_{k}" for n in range(12) for k in ("q", "dq", "tau_est")]
    low = pd.read_csv(os.path.join(log_dir, "lowstate.csv"), usecols=cols).dropna()
    attempts = []
    for session in sorted(c.session.unique()):
        d = c[c.session == session]
        if not (d.phase == "BALANCE").any():
            continue
        n = len(attempts)
        t0 = d.t[d.phase == "KICK"].iloc[0]
        attempts.append(
            Attempt(
                f"{prefix}kick {n + 1}",
                ROBOT_COLORS[(first_color + n) % len(ROBOT_COLORS)],
                d,
                low[(low.t > t0 - 1.0) & (low.t < t0 + 6.0)].assign(
                    tk=lambda x: x.t - t0
                ),
            )
        )
    return attempts


def simulated_attempt(policy, cfg, label, note, color, hold_s=8.0, b_time=2.6):
    """The same kick on the nominal simulated robot, logged like the robot."""
    from experiments.go2_kickup.deploy_sim import DeployedGo2

    sim = DeployedGo2(policy, cfg)
    rows = []

    class Logger:
        def log_control(self, t, obs, action, smoothed, lowcmd):
            rows.append((t, obs.tolist(), action.tolist(), smoothed.tolist()))

    sim.mc.csv_logger = Logger()
    sim.press_a()
    with torch.no_grad():
        while sim.t < b_time + 1.6 + hold_s:
            sim.press_b(b_time <= sim.t < b_time + 0.1)
            sim.tick()
    names = []
    for name in cfg.obs_vector:
        names += [f"obs_{name}_{i}" for i in range(cfg.obs_sizes[name])]
    log = {
        "t": np.array([r[0] for r in rows]),
        "state": ["CUSTOM_CTRL"] * len(rows),
        "kp_mult": None,
        "obs": np.array([r[1] for r in rows]),
        "action": np.array([r[2] for r in rows]),
        "obs_names": names,
    }
    c = control_frame(log, replay(policy, log))
    for n, name in enumerate(POLICY):
        c["target_" + name] = [r[3][n] for r in rows]
    return Attempt(label, color, c, note=note)


# -- drawing -------------------------------------------------------------


def style(ax, ylabel):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def title(fig, head, sub):
    fig.text(
        0.01, 0.985, head, ha="left", va="top", fontsize=13, color=INK, weight="bold"
    )
    fig.text(0.01, 0.985 - 0.36 / fig.get_figheight(), sub, ha="left", va="top",
             fontsize=9.5, color=INK2)  # fmt: skip


def line(ax, a, x, y, **kw):
    width = 1.6 if a.low is None else 2.0
    return ax.plot(x, y, color=a.color, linewidth=width, label=a.label, **kw)


def legend(ax, **kw):
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, handlelength=1.6, **kw)


def legend_row(fig, ax, y, top, extra=(), per_row=3):
    """The series legend under the header, clear of the data, with the axes
    moved down to make room for each extra row."""
    handles, labels = ax.get_legend_handles_labels()
    handles, labels = handles + list(extra), labels + [h.get_label() for h in extra]
    rows = math.ceil(len(labels) / per_row)
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.075, y),
        ncol=min(len(labels), per_row),
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        handlelength=1.6,
        columnspacing=1.6,
    )
    fig.subplots_adjust(top=top - 0.045 * (rows - 1))


def footnote(fig, attempts):
    notes = "\n".join(a.note for a in attempts if a.low is None and a.note)
    if notes:
        fig.text(0.01, 0.008, notes, ha="left", va="bottom", fontsize=8, color=INK2)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


def markers(ax, a, column):
    """Hand-over dot and give-up cross on one series."""
    at = a.c[a.c.tk >= a.handover].iloc[0]
    ax.plot(at.tk, at[column], "o", ms=7, color=a.color, mec=SURFACE, mew=1.5, zorder=5)
    if a.fell is not None:
        at = a.c[a.c.tk >= a.fell].iloc[0]
        ax.plot(at.tk, at[column], "X", ms=8, color=a.color, mec=SURFACE, mew=1.2,
                zorder=5)  # fmt: skip


MARKER_KEY = [
    plt.Line2D([], [], marker="o", ls="", ms=7, color=INK2, label="network takes over"),
    plt.Line2D(
        [], [], marker="X", ls="", ms=8, color=INK2, label="policy gives up (34° off)"
    ),  # fmt: skip
]


def figure_trace(
    attempts, column, out, name, head, sub, note, per_row=3, own_end=False
):
    """One quantity from the kick start to the fall, one line per attempt.
    The x axis runs to just past the last fall (or the end of a run that never
    fell); with own_end each line stops just past its own fall instead."""

    def stop(a):
        return a.c.tk.iloc[-1] if a.fell is None else min(a.c.tk.iloc[-1], a.fell + 0.3)

    end = max(stop(a) for a in attempts)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.15)
    for a in attempts:
        w = a.c[(a.c.tk >= 0.6) & (a.c.tk <= (stop(a) if own_end else end))]
        line(ax, a, w.tk, w[column])
        markers(ax, a, column)
    ax.axhline(0, color=INK2, linewidth=0.8)
    if column == "lean":
        style(ax, "Body pitch from the handstand (deg)")
        ax.text(0.6, 2, "handstand", ha="left", va="bottom", fontsize=8.5, color=INK2)
        top = max(a.c.lean[(a.c.tk >= 0.6) & (a.c.tk <= end)].max() for a in attempts)
        ax.set_ylim(-130, max(15, min(top + 8, 110)))
    elif column == "side":
        style(ax, "Sideways lean (deg)")
    else:
        style(ax, "Pitch rate (rad/s)")
    ax.set_xlabel("Time since the kick started (s)", color=INK2, fontsize=9)
    legend_row(fig, ax, 0.86, 0.76, extra=MARKER_KEY, per_row=per_row)
    title(fig, head, sub)
    fig.text(0.01, 0.008, note, ha="left", va="bottom", fontsize=8, color=INK2)
    save(fig, out, name)


def figures_pitch(attempts, out):
    robots = [a for a in attempts if a.low is not None]
    sims = [a for a in attempts if a.low is None]
    pitch_sub = (
        "Negative pitch is short of the handstand (toward falling back onto the "
        "rear feet); positive is past it."
    )
    robot_note = (
        "Robot logs: the network that ran on the robot, default kp 30 / kd 2 "
        "throughout (confirmed from measured motor torque)."
    )
    figure_trace(robots, "lean", out, "1_pitch_robot.png",
                 "Robot: body pitch from the kick to the fall", pitch_sub,
                 robot_note)  # fmt: skip
    figure_trace(robots, "rate", out, "2_pitch_rate_robot.png",
                 "Robot: pitch rate from the kick to the fall",
                 "Positive is rotating toward (and past) the handstand.",
                 robot_note)  # fmt: skip
    if sims:
        sim_note = (
            "Simulation: the course deploy loop on the nominal simulated robot. "
            "'Stayed up' counts runs with randomized latency,\n"
            "PD gains, motor strength, foot friction and encoder offsets "
            "(experiments/go2_kickup/closed_loop.py --draws)."
        )
        figure_trace(sims, "lean", out, "3_pitch_simulation.png",
                     "Simulation: body pitch, the two networks", pitch_sub,
                     sim_note, per_row=2)  # fmt: skip
        figure_trace(sims, "rate", out, "4_pitch_rate_simulation.png",
                     "Simulation: pitch rate, the two networks",
                     "Positive is rotating toward (and past) the handstand.",
                     sim_note, per_row=2)  # fmt: skip


def figure_sideways(attempts, out):
    robots = [a for a in attempts if a.low is not None]
    figure_trace(robots, "side", out, "5_sideways.png",
                 "Robot: sideways lean from the kick to the fall",
                 "How far the robot tips toward its side; positive is toward "
                 "its left. Each line stops 0.3 s after its give-up.",
                 "Robot logs: the network that ran on the robot, default kp 30 / "
                 "kd 2 throughout (confirmed from measured motor torque).",
                 own_end=True)  # fmt: skip


def clipped(a, limit):
    """Mean number of the 12 joints at the +-limit clip per tick."""
    acts = a.balance()[["action_" + n for n in POLICY]].values
    return float((np.abs(acts) >= limit - 1e-3).sum(1).mean())


def figure_commands(attempts, limit, out, reference=None,
                    name="6_commands.png"):  # fmt: skip
    """The front-right thigh's network output and motor target per robot kick,
    and, with ``reference``, one simulated attempt as an extra row."""
    robots = [a for a in attempts if a.low is not None]
    if reference is not None:
        robots = robots + [reference]
    n = len(robots)
    height = 1.9 * n + 1.9
    fig, axes = plt.subplots(n, 1, figsize=(8.2, height), sharex=True, sharey=True,
                             squeeze=False)  # fmt: skip
    axes = axes[:, 0]
    fig.subplots_adjust(left=0.09, right=0.98, top=1 - 1.45 / height,
                        bottom=0.95 / height, hspace=0.42)  # fmt: skip
    span = max(len(a.balance()) for a in robots) * 0.01
    for ax, a in zip(axes, robots):
        w = a.balance()
        t = w.tk - a.handover
        ax.step(t, w["action_" + JOINT], where="post", color=a.color, alpha=0.35,
                linewidth=0.9, label="Network output")  # fmt: skip
        ax.step(t, w["target_" + JOINT], where="post", color=a.color, linewidth=2.0,
                label="Motor target (after the deploy's smoothing)")  # fmt: skip
        style(ax, "Offset (rad)")
        for y in (-limit, limit):
            ax.axhline(y, color=INK2, linewidth=0.8)
        ax.set_title(
            f"{a.label}: on average {clipped(a, limit):.1f} of 12 joints "
            "at the limit each tick",
            loc="left", fontsize=9.5, color=INK,
        )  # fmt: skip
    axes[0].set_ylim(-limit * 1.25, limit * 1.25)
    axes[0].set_xlim(0, span)
    axes[0].text(span, limit, "command limit ±%.1f rad " % limit, ha="right",
                 va="bottom", fontsize=8.5, color=INK2)  # fmt: skip
    axes[-1].set_xlabel("Time since the hand-over (s)", color=INK2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    handles = [plt.Line2D([], [], color=INK2, alpha=0.35, linewidth=0.9),
               plt.Line2D([], [], color=INK2, linewidth=2.0)]  # fmt: skip
    fig.legend(handles, labels, loc="upper left",
               bbox_to_anchor=(0.08, 1 - 0.68 / height), ncol=2, frameon=False,
               fontsize=9, labelcolor=INK, handlelength=1.6)  # fmt: skip
    title(
        fig,
        "Robot: the network's command for the front-right thigh" if reference is None
        else "The front-right thigh command: robot kicks against our network",
        "Offset from the handstand pose, one value per 10 ms tick. Each row ends "
        "when the policy gives up.",
    )
    source = "Robot logs, default kp 30 / kd 2." if reference is None else (
        "Robot logs, default kp 30 / kd 2; the last row is the course deploy loop "
        "on the nominal simulated robot."
    )  # fmt: skip
    fig.text(0.01, 0.008, "The deploy passes the output through a moving average "
             "(95 ms time constant): the motor target moves 10% of the way to each "
             "new output.\n" + source, ha="left",
             va="bottom", fontsize=8, color=INK2)  # fmt: skip
    save(fig, out, name)


LEFT, RIGHT = "#257de0", "#f47230"


def figure_left_right(attempts, limit, out):
    """Left against right front-leg motor targets after the hand-over, one row
    per robot kick, thigh and calf side by side."""
    robots = [a for a in attempts if a.low is not None]
    joints = ("thigh", "calf")
    n = len(robots)
    height = 2.0 * n + 1.9
    fig, axes = plt.subplots(
        n, 2, figsize=(9.2, height), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - 1.45 / height,
                        bottom=0.75 / height, hspace=0.42, wspace=0.06)  # fmt: skip
    span = max(len(a.balance()) for a in robots) * 0.01
    for row, a in zip(axes, robots):
        w = a.balance()
        t = w.tk - a.handover
        gap = {}
        for ax, joint in zip(row, joints):
            left, right = w[f"target_FL_{joint}"], w[f"target_FR_{joint}"]
            ax.fill_between(t, left, right, step="post", color=GRID, linewidth=0)
            ax.step(t, left, where="post", color=LEFT, linewidth=1.6,
                    label="Left front leg")  # fmt: skip
            ax.step(t, right, where="post", color=RIGHT, linewidth=1.6,
                    label="Right front leg")  # fmt: skip
            ax.axhline(0, color=INK2, linewidth=0.8)
            style(ax, "Offset (rad)" if joint == joints[0] else "")
            gap[joint] = float((left - right).abs().mean())
        gave_up = (
            "never gave up" if a.fell is None
            else f"gave up {a.fell - a.handover:.2f} s after the hand-over"
        )  # fmt: skip
        for ax, joint in zip(row, joints):
            head = f"{a.label}, front {joint}" if joint == joints[0] else (
                f"front {joint}; {gave_up}"
            )  # fmt: skip
            ax.set_title(head, loc="left", fontsize=9.5, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("Time since the hand-over (s)", color=INK2, fontsize=9)
    axes[0][0].set_xlim(0, span)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.07, 1 - 0.68 / height), ncol=2, frameon=False,
               fontsize=9, labelcolor=INK, handlelength=1.6)  # fmt: skip
    title(
        fig,
        "Robot: motor targets for the left and right front legs",
        "Offset from the handstand pose, after the deploy's smoothing. Shaded: the "
        "left-right gap. Rows end when the policy gives up.",
    )
    fig.text(0.01, 0.008, "A symmetric catch moves both front legs together. "
             "Robot logs, default kp 30 / kd 2.", ha="left", va="bottom",
             fontsize=8, color=INK2)  # fmt: skip
    save(fig, out, "8_left_right_commands.png")


def pd_torque(a, name, limit):
    """(t, measured, PD law, delay, r) for one motor while the network is in
    control: tau = kp (command - q) - kd dq, clipped, with the command delayed
    by whatever delay fits best."""
    n = UNITREE.index(name)
    w = a.balance()
    low = a.low[(a.low.tk >= w.tk.iloc[0]) & (a.low.tk <= w.tk.iloc[-1])]
    q, dq = low[f"motor{n}_q"].values, low[f"motor{n}_dq"].values
    measured = low[f"motor{n}_tau_est"].values
    best = None
    for delay in np.arange(0.0, 0.031, 0.002):
        i = np.clip(
            np.searchsorted(a.c.tk.values, low.tk.values - delay, "right") - 1, 0, None
        )
        law = (
            a.c.kp.values[i] * (a.c["cmd_" + name].values[i] - q)
            - a.c.kd.values[i] * dq
        )
        law = np.clip(law, -limit, limit)
        err = float(np.sqrt(np.mean((law - measured) ** 2)))
        if best is None or err < best[0]:
            best = (err, law, delay)
    r = float(np.corrcoef(best[1], measured)[0, 1])
    return low.tk.values - a.handover, measured, best[1], best[2], r


def figure_torque(attempts, limit, out):
    robots = [a for a in attempts if a.low is not None]
    n = len(robots)
    fig, axes = plt.subplots(
        n, 1, figsize=(8.2, 2.2 * n + 1.3), sharex=True, sharey=True
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=1 - 0.95 / (2.2 * n + 1.3),
                        bottom=0.6 / (2.2 * n + 1.3), hspace=0.3)  # fmt: skip
    stats = {}
    for ax, a in zip(np.atleast_1d(axes), robots):
        t, measured, law, delay, r = pd_torque(a, JOINT, limit)
        ax.plot(
            t,
            law,
            color=INK2,
            linewidth=2.6,
            alpha=0.45,
            label="PD law the simulation uses",
        )
        ax.plot(
            t, measured, color=a.color, linewidth=1.3, label="measured by the motor"
        )
        style(ax, "Torque (N m)")
        for y in (-limit, limit):
            ax.axhline(y, color=INK2, linewidth=0.8)
        ax.set_ylim(-limit * 1.3, limit * 1.9)
        ax.set_title(
            f"{a.label}: correlation {r:.2f} with the command delayed "
            f"{1000 * delay:.0f} ms",
            loc="left", fontsize=9.5, color=INK,
        )  # fmt: skip
        legend(ax, loc="upper left", ncol=2)
        stats[a.label] = dict(delay_ms=1000 * delay, correlation=r)
    first = np.atleast_1d(axes)[0]
    first.text(first.get_xlim()[1], limit, "motor limit ±%.1f N m " % limit, ha="right",
               va="bottom", fontsize=8.5, color=INK2)  # fmt: skip
    np.atleast_1d(axes)[-1].set_xlabel(
        "Time since the hand-over (s)", color=INK2, fontsize=9
    )
    title(
        fig,
        "Measured motor torque against the simulation's motor law",
        "Front-right thigh while the network was in control. "
        "PD law: kp (command − angle) − kd speed, clipped at the limit.",
    )
    save(fig, out, "7_motor_torque.png")
    return stats


def stayed_up(policy, cfg, draws, seed=0):
    """How many of ``draws`` randomized sim-to-real runs stay up 10 s after the
    hand-over (closed_loop.py --draws, same random draws)."""
    from experiments.go2_kickup.closed_loop import run
    from experiments.go2_kickup.deploy_sim import Errors

    rng = np.random.default_rng(seed)
    held = 0
    with torch.no_grad():
        for _ in range(draws):
            r = run(policy, cfg, errors=Errors.draw(rng))
            held += r["fell_t"] is None and r["handover_t"] is not None
    return held


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log_dir", nargs="+", help="one or more log directories")
    parser.add_argument("--out", required=True)
    parser.add_argument("--load_run", help="checkpoint for the simulated reference")
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument(
        "--bundle", help="the bundle that ran, simulated as a reference"
    )
    parser.add_argument(
        "--bundle_label", default=None, help="legend label for --bundle"
    )
    parser.add_argument("--run_label", default=None, help="legend label for --load_run")
    parser.add_argument(
        "--draws",
        type=int,
        default=0,
        help="also score each simulated network over N randomized sim-to-real runs",
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from experiments.go2_kickup.deploy_sim import (
        export_checkpoint,
        export_untrained,
        load_policy,
    )
    from experiments.go2_kickup.model import urdf_limits
    from gym.envs.go2.go2stand_config import Go2StandCfg

    command_limit = float(Go2StandCfg.control.max_dof_pos_target)
    leg, joint = JOINT.split("_")
    torque_limit = urdf_limits()[0][f"{leg}_{joint}_joint"]

    with tempfile.TemporaryDirectory() as tmp:
        sims = []  # (bundle directory, legend label) per simulated reference
        if args.bundle:
            name = os.path.basename(os.path.normpath(args.bundle))
            sims.append((args.bundle, args.bundle_label or f"Bundle {name}"))
        if args.load_run:
            export_checkpoint(args.load_run, args.checkpoint, tmp)
            sims.append((tmp, args.run_label or f"Run {args.load_run}"))
        if not sims:
            export_untrained(tmp, Go2StandCfg.kickup.handover_stage)
        # The phases do not depend on the network, so any bundle replays them.
        policy, cfg = load_policy(sims[0][0] if sims else tmp)
        attempts = []
        for n, log_dir in enumerate(args.log_dir):
            prefix = f"Robot, log {n + 1} " if len(args.log_dir) > 1 else "Robot, "
            attempts += robot_attempts(log_dir, policy, prefix, len(attempts))
        note = "Simulation: the course deploy loop on the nominal simulated robot."
        for n, (bundle, label) in enumerate(sims):
            policy, cfg = load_policy(bundle)
            if args.draws:
                label += (
                    f" — stayed up {stayed_up(policy, cfg, args.draws)}/{args.draws}"
                )
            attempts.append(
                simulated_attempt(policy, cfg, label, "" if n else note, SIM_COLORS[n])
            )
    if not attempts:
        sys.exit("no kick in this log")

    figures_pitch(attempts, args.out)
    figure_sideways(attempts, args.out)
    figure_commands(attempts, command_limit, args.out)
    if args.load_run:  # our run is the last simulated attempt
        figure_commands(attempts, command_limit, args.out, reference=attempts[-1],
                        name="6b_commands_with_ours.png")  # fmt: skip
    figure_left_right(attempts, command_limit, args.out)
    torque = figure_torque(attempts, torque_limit, args.out)

    summary = {}
    for a in attempts:
        w = a.balance()
        at = a.c[a.c.tk < a.handover].iloc[-1]
        summary[a.label] = dict(
            handover_s_into_kick=round(float(a.handover), 2),
            handover_pitch_deg=round(float(at.lean), 1),
            handover_pitch_rate=round(float(at.rate), 2),
            gave_up_s_after_handover=None
            if a.fell is None
            else round(a.fell - a.handover, 2),
            joints_at_command_limit_per_tick=round(clipped(a, command_limit), 1),
            roll_rate_rms=round(rms(w.roll_rate), 2),
            pitch_rate_rms=round(rms(w.rate), 2),
            max_sideways_lean_deg=round(float(w.side.abs().max()), 1),
            **{k: round(v, 2) for k, v in torque.get(a.label, {}).items()},
        )
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
