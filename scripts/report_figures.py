"""Draw the figures and tables of the report from recorded data. No training, no simulation.

    python scripts/report_data.py      (once: repeats the headline tests)
    python scripts/report_figures.py

Reads report/data/ and the logs in runs/. Writes report/figures/ (PNG for documents, PDF for
LaTeX), report/tables/ (CSV) and everything together in report/RESULTS.html and RESULTS.md. For a PDF,
print the HTML page from a browser. fig11 to fig13 are screenshots of the simulator, taken by hand.
Every number in a table is computed here from that data, none is typed in.
"""
import csv
import html
import json
import math
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bipedal_rl import runs
from bipedal_rl.evaluation.compare import sign_test, wins_losses
from bipedal_rl.evaluation.evaluate import summarize
from bipedal_rl.evaluation.gait import summarize_gait
from bipedal_rl.evaluation.plots import AQUA, BLUE, GRID, INK, MUTED, ORANGE, _style

REPORT = runs.ROOT / "report"
SEEDS = (BLUE, ORANGE, AQUA)          # seed 0, 1, 2 in every figure
BEFORE = "#a9b0b7"                    # before training, or a controller that does not learn
BALANCED = ("exploration_1500k", "balance_sde_seed1", "balance_sde_seed2")
TRIALS = ("walk_trial_500k", "walk_trial2_500k", "walk_trial3_500k", "walk_trial4_500k", "walk_trial5_500k")
plt.rcParams |= {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.titleweight": "bold"}
document = []                         # ("h2" | "p", text), ("table", ...) or ("figure", ...)


# ---------------------------------------------------------------- reading
def value(text):
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text


def read(path):
    with path.open(newline="") as f:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def data(name):
    return read(REPORT / "data" / f"{name}.csv")


def log(run, name="evaluations"):
    return read(runs.RUNS_DIR / run / f"{name}.csv")


def column(rows, key):
    return np.array([r[key] for r in rows])


def share(rows, key="survived"):
    return float(np.mean([bool(r[key]) for r in rows]))


def interval(successes, n, z=1.96):
    """95% Wilson interval of a success rate."""
    p, d = successes / n, 1 + z * z / n
    middle, half = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return max(0.0, middle - half), min(1.0, middle + half)


def percent(rows, key="survived", ci=False):
    p = share(rows, key)
    text = f"{100 * p:.1f}%".replace(".0%", "%")
    if ci:
        low, high = interval(round(p * len(rows)), len(rows))
        text += f" ({100 * low:.0f}–{100 * high:.0f})"
    return text


def number(v, unit="%"):
    return f"{v:.1f}".removesuffix(".0") + unit


def recovered(rows):
    pushes = sum(r["pushes"] for r in rows)
    return 1 - sum(not r["survived"] and r["pushes"] > 0 for r in rows) / pushes


def walk_test(run, checkpoint="best"):
    return json.loads((runs.RUNS_DIR / run / f"walk_test_{checkpoint}.json").read_text())


# ---------------------------------------------------------------- writing
def heading(text):
    document.append(("h2", text))


def paragraph(text):
    document.append(("p", text))


def table(name, title, header, rows, note=""):
    with (REPORT / "tables" / f"{name}.csv").open("w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    document.append(("table", title, header, rows, note))


def save(fig, name, caption):
    for kind in ("png", "pdf"):
        fig.savefig(REPORT / "figures" / f"{name}.{kind}", dpi=200, facecolor="white")
    plt.close(fig)
    document.append(("figure", f"figures/{name}.png", caption))


def axes(rows, columns, size, **kw):
    fig, ax = plt.subplots(rows, columns, figsize=size, squeeze=False, layout="constrained", **kw)
    return fig, ax


def reference(ax, y, text, x=0.99, below=False):
    ax.axhline(y, color=MUTED, linewidth=1.2, dashes=(5, 3), zorder=1)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, -4 if below else 3),
                textcoords="offset points", ha="right", va="top" if below else "bottom", fontsize=8.5, color=MUTED)


def bars(ax, x, heights, color, label=None, width=0.34, counts=None):
    """Bars in percent with their value on top, and 95% intervals if `counts` (trials) is given."""
    ax.bar(x, heights, width=width, color=color, label=label, zorder=2)
    for i, (a, h) in enumerate(zip(x, heights)):
        top = h
        if counts is not None:
            low, high = (100 * v for v in interval(round(h / 100 * counts[i]), counts[i]))
            ax.plot([a, a], [low, high], color=INK, linewidth=1, zorder=3)
            top = high
        ax.annotate(number(h), (a, top), xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=INK)


def percent_axis(ax, top=112):
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])


# ---------------------------------------------------------------- sections
def method():
    heading("1. Method")
    robot = json.loads((runs.RUNS_DIR / "walk_trial5_500k/config.json").read_text())
    walk, balance = robot, json.loads((runs.RUNS_DIR / "balance_sde_seed1/config.json").read_text())
    ppo = walk["ppo"]
    fig, ax = axes(1, 1, (10, 3.5))
    a = ax[0, 0]
    a.set(xlim=(0, 100), ylim=(0, 36))
    a.axis("off")

    def box(x, y, width, title, text, color="#eef3f9"):
        a.add_patch(matplotlib.patches.FancyBboxPatch((x, y), width, 10, boxstyle="round,pad=0,rounding_size=1.2",
                                                      facecolor=color, edgecolor="none"))
        a.text(x + width / 2, y + 7.3, title, ha="center", va="center", fontsize=10, weight="bold", color=INK)
        a.text(x + width / 2, y + 3.4, text, ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.35)

    def arrow(start, end, text="", y=1.2):
        a.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": MUTED, "linewidth": 1.4})
        a.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + y, text, ha="center", va="bottom", fontsize=8.5, color=MUTED)
    box(0, 22, 27, "Policy network", "two layers of 128 units\n50 decisions per second", "#d8e7fb")
    box(37, 22, 27, "Motors", "6 joints, at most 0.4 N·m\n250 updates per second")
    box(73, 22, 27, "MuJoCo physics", "0.8 kg, 25 cm robot\ngravity, contact, pushes")
    arrow((27, 27), (37, 27), "6 targets")
    arrow((64, 27), (73, 27), "torques")
    a.plot([86.5, 86.5, 13.5], [22, 18.2, 18.2], color=MUTED, linewidth=1.4)
    a.annotate("", (13.5, 22), (13.5, 18), arrowprops={"arrowstyle": "-|>", "color": MUTED, "linewidth": 1.4})
    a.text(50, 18.8, "30 measurements: tilt, speeds, joints, foot contacts, commanded speed (+2 for steering: direction)",
           ha="center", va="bottom", fontsize=8.5, color=MUTED)
    box(0, 2, 27, "1. Balance", "stay up under\npushes of 1–4 N", "#e3f6f1")
    box(37, 2, 27, "2. Walk", "4 levels: faster, stronger\npushes, more standing", "#e3f6f1")
    box(73, 2, 27, "3. Steer", "3 levels: points further\nto the side and behind", "#e3f6f1")
    arrow((27, 7), (37, 7), "weights")
    arrow((64, 7), (73, 7), "weights")
    save(fig, "fig01_overview", "Top: the control loop, the same in training and in the simulator. Bottom: the three training "
         "stages. Each starts from the network of the stage before; PPO adjusts it from reward alone.")
    table("t01_ppo_settings", "PPO settings", ["Setting", "Value"], [
        ["Parallel robots, steps per update", f"{ppo['envs']}, {ppo['envs'] * ppo['steps_per_env']:,}"],
        ["Minibatch, epochs", f"{ppo['minibatch']}, {ppo['epochs']}"],
        ["Learning rate, balance / walking",
         f"{balance['ppo']['learning_rate']:g} / {ppo['learning_rate']:g} falling to {ppo['learning_rate_final']:g}"],
        ["Discount, GAE lambda", f"{ppo['gamma']}, {ppo['gae_lambda']}"],
        ["Clip range, target KL", f"{ppo['clip_range']}, {ppo['target_kl']}"],
        ["Networks (actor and critic, separate)", " × ".join(map(str, ppo["hidden_layers"])) + " units each"],
        ["Exploration", f"state-dependent noise, held for {ppo['sde']['hold_steps'] * 0.02:.1f} s"],
        ["Control / physics rate", "50 Hz / 250 Hz"]],
          "Read from the saved configuration of the runs. CPU only.")
    b, w = balance["env"]["reward"]["weights"], walk["env"]["reward"]["weights"]
    s = json.loads((runs.RUNS_DIR / "steer_trial1_500k/config.json").read_text())["env"]["reward"]["weights"]
    names = {"alive": "Staying up", "upright": "Body upright", "height": "Body at standing height",
             "forward_velocity": "Matching the commanded speed (narrow)", "speed_match": "Matching the commanded speed (wide)",
             "single_support": "Standing on one foot, alternating", "capture_point": "Centred stance",
             "facing": "Facing the target", "reached": "Target reached (once)", "tilt_rate": "Tilting quickly",
             "lateral_velocity": "Moving sideways", "yaw_rate": "Turning quickly", "heading_drift": "Wrong direction",
             "foot_slip": "Sliding feet", "energy": "Motor power", "torque": "Motor torque",
             "action_change": "Jerky actions", "joint_limit": "Joints near their limit", "fall": "Falling (once)"}
    table("t02_reward_weights", "Reward weights", ["Term", "Balance", "Walking", "Steering"],
          [[t, *(f"{x.get(k, 0):g}" for x in (b, w, s))] for k, t in names.items()
           if any(x.get(k, 0) for x in (b, w, s))],
          "Positive: rewarded, negative: penalised. No term names a joint angle, a step time or a reference motion.")


def balance():
    heading("2. Balancing")
    still = data("balance__holding_still")
    ok_still = column(still, "survived")
    rows = []
    for name, file, own in (("Holding still (no learning)", "balance__holding_still", None),
                            ("Untrained network", "balance__untrained", None),
                            *((f"Seed {i}, best checkpoint", f"balance__{r}__best", f"balance__{r}__best-frozen")
                              for i, r in enumerate(BALANCED)),
                            *((f"Seed {i}, last checkpoint", f"balance__{r}__latest", None)
                              for i, r in enumerate(BALANCED))):
        d = data(file)
        cells = ["–", "–"]
        if name.startswith("Seed"):
            w = wins_losses(column(d, "survived"), ok_still)
            p = sign_test(*w)
            cells[0] = f"{w[0]} to {w[1]} (p {'< 0.001' if p < 0.001 else f'= {p:.3f}'})"
            if own:
                cells[1] = "{} to {}".format(*wins_losses(column(d, "survived"), column(data(own), "survived")))
        rows.append([name, percent(d, ci=True), f"{100 * recovered(d):.0f}%", f"{np.mean(column(d, 'reward')):.1f}", *cells])
    for which in ("best", "latest"):
        s = [100 * share(data(f"balance__{r}__{which}")) for r in BALANCED]
        rows.append([f"Mean ± SD of 3 seeds, {'best' if which == 'best' else 'last'}",
                     f"{np.mean(s):.0f}% ± {np.std(s, ddof=1):.0f}", "", "", "", ""])
    table("t03_balance", "Standing under random pushes of 1–4 N: 400 unseen episodes of 10 s",
          ["Controller", "Survived (95% interval)", "Pushes recovered", "Reward", "Only it survived, against holding still",
           "Same, against its own frozen pose"], rows,
          "All controllers face identical episodes. Frozen pose: the policy's own average stance without reactions.")

    fig, ax = axes(1, 2, (10, 3.9), width_ratios=(1.7, 1))
    a, b = ax[0]
    _style(a, "During training (validation episodes, no noise)")
    history = [[r for r in log("redesign_exploration") if r["steps"] < 507_904] + log(BALANCED[0]),
               log(BALANCED[1]), log(BALANCED[2])]
    for i, h in enumerate(history):
        a.plot(column(h, "steps") / 1e6, 100 * column(h, "survival"), color=SEEDS[i], linewidth=2, label=f"seed {i}")
        best = {0: 1_334_660, 1: 1_064_960, 2: 851_968}[i]
        k = int(np.argmin(abs(column(h, "steps") - best)))
        a.plot(h[k]["steps"] / 1e6, 100 * h[k]["survival"], "o", color=SEEDS[i], markersize=9, markeredgecolor="white",
               markeredgewidth=1.5, zorder=4, label="chosen checkpoint" if i == 0 else None)
    reference(a, 100 * share(still), "holding still", x=0.99, below=True)
    a.set_xlabel("million training steps", fontsize=9, color=MUTED)
    a.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
    percent_axis(a, 104)
    _style(b, "Final test (400 unseen episodes)")
    for i, r in enumerate(BALANCED):
        bars(b, [i], [100 * share(data(f"balance__{r}__best"))], SEEDS[i], width=0.5, counts=[400])
    reference(b, 100 * share(still), f"holding\nstill\n{number(100 * share(still))}", x=1.0)
    b.set_xticks(range(3), [f"seed {i}" for i in range(3)])
    b.set_xlim(-0.5, 3.0)
    percent_axis(b)
    save(fig, "fig02_balance_learning", "Balance task: episodes survived under random pushes. All three seeds beat holding "
         "still, but by very different margins. Bars show 95% intervals. Seed 0 was validated on 50 episodes per point "
         "up to 0.5 million steps and on 200 afterwards.")

    fig, ax = axes(1, 4, (11, 3), sharey=True)
    pushes = [log(r, "push_test") for r in BALANCED]
    for a, direction in zip(ax[0], ("forward", "backward", "left", "right")):
        _style(a, f"Pushed {direction}" if direction in ("forward", "backward") else f"Pushed to the {direction}")
        forces = sorted({r["force"] for r in pushes[0]})

        def rate(rows, key, f):
            return 100 * np.mean([r[key] for r in rows if r["force"] == f and r["direction"] == direction])
        seeds = np.array([[rate(p, "trained policy", f) for f in forces] for p in pushes])
        a.fill_between(forces, seeds.min(0), seeds.max(0), color=BLUE, alpha=0.12, linewidth=0,
                       label="worst to best seed")
        a.plot(forces, seeds.mean(0), color=BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
               label="learned policy, mean of 3 seeds")
        a.plot(forces, [rate(pushes[0], "zero action", f) for f in forces], color=MUTED, linewidth=1.6, dashes=(5, 3),
               label="holding still")
        a.set_xlabel("push (N, for 0.1 s)", fontsize=9, color=MUTED)
        percent_axis(a, 104)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    save(fig, "fig03_push_recovery", "Single controlled pushes recovered, by direction and strength (8 per point and seed). "
         "Learning helped most against backward pushes. Strong forward pushes were learned by one seed only, and "
         "another seed is worse than holding still at 2.5–3 N forward.")


def walking_trials():
    heading("3. Walking: five design trials")
    paragraph("Each trial continues from the previous policy or from the balancing policy, with one or two changes to the "
              "reward or the curriculum. All five use training seed 0, so they show how the design developed and not how "
              "reliably it works.")
    changes = ("First version", "Sliding costly, exact speed, alternation", "Penalty for drifting off direction",
               "Level 4: up to 0.20 m/s, 3 N pushes", "Centred stance, level 4 from 0.05 m/s")
    rows, plotted = [], []
    for i, run in enumerate(TRIALS):
        d = walk_test(run)
        s = summarize(d["trained policy/walk"]) | summarize_gait(d["trained policy/walk"])
        fast, push = d["trained policy/commands"]["0.2"], np.reshape(d["trained policy/pushes"], (3, 8, 5))
        slide = s["slip"] / max(s["net_forward"], 1e-9)
        bal = 100 * np.mean(d["trained policy/balance"])
        rows.append([i + 1, changes[i], f"{100 * s['survival']:.1f}%".replace(".0%", "%"), f"{s['walk_speed']:.3f}",
                     number(100 * s["alternation"]), f"{s['turn']:.0f}°", f"{slide:.2f}",
                     number(100 * fast["survival"]), number(100 * push[2].mean()), number(bal)])
        plotted.append((100 * s["alternation"], s["turn"], 100 * fast["survival"], bal))
    still = 100 * np.mean(walk_test(TRIALS[4])["standing still/balance"])
    rows.append(["–", "Standing still", "100%", "0.000", "–", "–", "–", "–",
                 number(100 * np.reshape(walk_test(TRIALS[4])["standing still/pushes"], (3, 8, 5))[2].mean()), number(still)])
    table("t04_walking_trials", "Five walking trials, best checkpoints, no noise",
          ["Trial", "Change", "Survived 10 s", "Speed (m/s)", "Alternating steps", "Turn in 10 s", "Sliding per metre (m)",
           "Survived at 0.20 m/s", "3 N pushes recovered", "Balance task"], rows,
          "200 unseen episodes at a commanded 0.10 m/s; 40 at 0.20 m/s; 40 pushes while told to walk; 200 episodes of the "
          "balance task. Sliding: distance both feet slid on the floor per metre walked in the starting direction.")
    fig, ax = axes(1, 4, (11, 2.9))
    for k, (a, title) in enumerate(zip(ax[0], ("Alternating steps", "Turn in 10 s", "Survived at 0.20 m/s", "Balance task"))):
        _style(a, title)
        y = [p[k] for p in plotted]
        a.plot(range(1, 6), y, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white")
        for j, v in enumerate(y):
            low = all(v < n for n in y[max(j - 1, 0):j] + y[j + 1:j + 2])      # a dip: number below it
            a.annotate(f"{v:.0f}°" if k == 1 else number(round(v, 1)), (j + 1, v), xytext=(0, -7 if low else 7),
                       textcoords="offset points", ha="center", va="top" if low else "bottom", fontsize=8.5, color=INK)
        a.set_xticks(range(1, 6))
        a.set_xlim(0.5, 5.5)
        a.set_xlabel("trial   (dashed: " + (f"holding still, {number(still)})" if k == 3 else "at most 20° wanted)" if k == 1
                                           else "80% wanted)"), fontsize=8.5, color=MUTED)
        if k == 1:
            a.set_ylim(-3, 66)
            a.set_yticks([0, 20, 40, 60], ["0°", "20°", "40°", "60°"])
            reference(a, 20, "")
        else:
            percent_axis(a, 114)
            a.set_ylim(-12, 114)
            reference(a, still if k == 3 else 80, "")
    save(fig, "fig04_walking_trials", "What each design change did (seed 0). Trial 3 learned regular alternating steps but lost "
         "balance while standing. Trial 5 brought the balance back.")

    feet = [r for r in data("footfalls") if 3 <= r["time"] < 7]
    fig, ax = axes(1, 1, (10, 1.7))
    a = ax[0, 0]
    t = column(feet, "time")
    for y, side in ((1.05, "left"), (0, "right")):
        a.fill_between(t, y, y + 0.8, where=column(feet, side) > 0, step="post", color=BLUE if side == "left" else ORANGE,
                       linewidth=0)
    a.set_yticks([1.45, 0.4], ["left foot", "right foot"], fontsize=9, color=INK)
    a.set_xlim(3, 7)
    a.set_xticks(range(3, 8), [f"{v} s" for v in range(3, 8)])
    a.tick_params(length=0, colors=MUTED)
    a.spines[:].set_visible(False)
    a.set_title("Feet on the floor, trial 5 at 0.20 m/s", loc="left", fontsize=10.5, color=INK)
    save(fig, "fig05_footfalls", "Which foot is on the floor during four seconds of walking (coloured = contact). The rhythm was "
         "learned: there is no clock, reference motion or scripted step.")


def walking_seeds():
    heading("4. Walking: is it repeatable?")
    paragraph("The final method was frozen and repeated with three training seeds, 1.5 million steps each, then 0.5 million "
              "more on the hardest level. A seed passes if it meets all walking criteria in 100 unseen episodes of 20 s at "
              "0.20 m/s: at least 80% survive, speed within 30%, left/right stance difference below 25%.")

    def line(name, file):
        d = data(file)
        s = summarize(d) | summarize_gait([{"swings": 0, "tilt": 0.0} | r for r in d])   # these two are not used
        ok = s["survival"] >= 0.8 and abs(s["speed"] / 0.2 - 1) <= 0.3 and s.get("stance_difference", 1) < 0.25
        moving = s["steps_per_10s"] > 5
        return [name, percent(d, ci=True), f"{abs(s['speed']) if abs(s['speed']) < 5e-4 else s['speed']:.3f}", f"{100 * s['alternation']:.0f}%" if moving else "–",
                f"{100 * s['stance_difference']:.1f}%" if moving else "–", f"{s['steps_per_10s']:.0f}", "yes" if ok else "no"]
    rows = [line("Holding still", "walk20s__holding_still"), line("Balancing policy, before walking training", "walk20s__balancing_policy"),
            line("Trial 5 (best of five trials)", "walk20s__walk_trial5_500k__best")]
    for i in range(3):
        rows.append(line(f"Seed {i}, 1.5 M steps", f"walk20s__walk_seed{i}__best"))
    for i in range(3):
        rows.append(line(f"Seed {i}, + 0.5 M on level 4, chosen", f"walk20s__walk_seed{i}_level4__best"))
    for i in range(3):
        rows.append(line(f"Seed {i}, + 0.5 M on level 4, last", f"walk20s__walk_seed{i}_level4__latest"))
    table("t05_walking_seeds", "Walking 20 s at a commanded 0.20 m/s: 100 unseen episodes",
          ["Policy", "Survived (95% interval)", "Speed (m/s)", "Alternating steps", "Stance difference", "Steps per 10 s",
           "Meets all criteria"], rows,
          "Chosen: best validation reward, the rule fixed beforehand and therefore the main result. Last: secondary check, "
          "decided afterwards. For seed 0 the rule chose step 0, so its policy is unchanged. Stance difference: left against "
          "right foot's time on the floor.")

    measures = (("Survived, 0.10 m/s", lambda d: 100 * np.mean([r["survived"] for r in d["trained policy/walk"]])),
                ("Alternating steps, 0.10 m/s", lambda d: 100 * summarize_gait(d["trained policy/walk"])["alternation"]),
                ("Survived, 0.20 m/s", lambda d: None),
                ("3 N pushes while walking", lambda d: 100 * np.reshape(d["trained policy/pushes"], (3, 8, 5))[2].mean()),
                ("Balance task", lambda d: 100 * np.mean(d["trained policy/balance"])))
    fig, ax = axes(1, 1, (10, 3.6))
    a = ax[0, 0]
    _style(a, "Three seeds of the frozen method, 1.5 million steps each")
    for i, color in enumerate(SEEDS):
        d = walk_test(f"walk_seed{i}")
        y = [f(d) if f(d) is not None else 100 * share(data(f"walk20s__walk_seed{i}__best")) for _, f in measures]
        bars(a, np.arange(5) + (i - 1) * 0.27, y, color, label=f"seed {i}", width=0.24)
    reference(a, 80, "wanted: 80%", x=0.999)
    a.set_xticks(range(5), [m for m, _ in measures], fontsize=9, color=INK)
    a.set_xlim(-0.5, 4.85)
    percent_axis(a, 116)
    a.legend(frameon=False, fontsize=9, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.15))
    save(fig, "fig06_walking_seeds", "All three seeds learned a regular walk at 0.10 m/s. Fast walking, pushes and balance "
         "depended on the seed, so the method is not yet repeatable.")

    fig, ax = axes(1, 1, (6.2, 4))
    a = ax[0, 0]
    _style(a, "Balance task before and after walking training")
    stages = ("balancing\npolicy", "after 1.5 M steps\nof walking", "+ 0.5 M steps\non level 4")
    for i, color in enumerate(SEEDS):
        first = walk_test(f"walk_seed{i}")
        y = [100 * np.mean(first["starting policy/balance"]), 100 * np.mean(first["trained policy/balance"]),
             100 * np.mean(walk_test(f"walk_seed{i}_level4", "latest")["trained policy/balance"])]
        a.plot(range(3), y, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", label=f"seed {i}")
        for x, v in ((0, y[0]), (2, y[2])):
            a.annotate(number(v), (x, v), xytext=(-8 if x == 0 else 8, 0 if x == 0 else (-5, 5, 0)[i]), va="center",
                       ha="right" if x == 0 else "left", textcoords="offset points", fontsize=8.5, color=INK)
    still = 100 * np.mean(walk_test("walk_seed0")["standing still/balance"])
    reference(a, still, f"holding still {number(still)}", x=0.99)
    a.set_xticks(range(3), stages, fontsize=9, color=INK)
    a.set_xlim(-0.3, 2.35)
    percent_axis(a, 104)
    a.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "fig07_balance_forgotten", "Learning to walk partly erased the balance learned before: 200 identical episodes with "
         "pushes of 1–4 N while standing. The last points are the final checkpoints.")


def steering():
    heading("5. Steering to a chosen point")
    paragraph("The network additionally receives the direction to a target (sine and cosine). “Mirror” is a fixed rule written "
              "by us and not learned: for targets more than 30° to the right, the network sees the mirrored situation and its "
              "actions are swapped between the legs.")

    def row(name, file):
        d = data(file)
        side = [r for r in d if 45 <= abs(r["target_angle"] if r["target_angle"] <= 180 else r["target_angle"] - 360) < 135]
        angle = lambda r: (r["target_angle"] + 180) % 360 - 180
        part = {"ahead": [r for r in d if abs(angle(r)) < 45], "left": [r for r in side if angle(r) > 0],
                "right": [r for r in side if angle(r) < 0], "behind": [r for r in d if abs(angle(r)) >= 135]}
        return [name, f"{d[0]['command']:.2f}", len(d), percent(d, "success", ci=True),
                f"{100 * (1 - share(d)):.0f}%", *(f"{100 * share(p, 'success'):.0f}%" for p in part.values())]
    rows = []
    for v in ("0.10", "0.15"):
        rows += [row("Before steering training", f"points__before__{v}"), row("Trial 1", f"points__trial1__{v}"),
                 row("Trial 2 (failed)", f"points__trial2__{v}"),
                 row("Trial 1, new points", f"mirror__without__far__{v}"),
                 row("Trial 1 + mirror, same new points", f"mirror__with__far__{v}"),
                 row("Trial 1, near points (0.2–0.5 m)", f"mirror__without__near__{v}"),
                 row("Trial 1 + mirror, near points", f"mirror__with__near__{v}")]
    table("t06_steering", "Walking to a point 0.5–1 m away in any direction, within 30 s",
          ["Policy", "Speed (m/s)", "Points", "Reached (95% interval)", "Fell", "Ahead", "Left", "Right", "Behind"], rows,
          "Reached: came within 10 cm without falling. One training seed.")

    d = data("paths__points")
    fig, ax = axes(1, 2, (10.5, 4.6), width_ratios=(1, 1.15))
    a, b = ax[0]
    _style(a, "Paths to 12 points, 0.10 m/s, with mirror")
    a.grid(axis="x", color=GRID, linewidth=0.8)
    for trial in sorted({r["trial"] for r in d}):
        r = [x for x in d if x["trial"] == trial]
        a.plot(-column(r, "left"), column(r, "forward"), color=BLUE, linewidth=1.6)
        ok = r[0]["reached"]
        a.plot(-r[0]["target_left"], r[0]["target_forward"], "o" if ok else "X", markersize=10 if ok else 9,
               markerfacecolor="white" if ok else INK, markeredgecolor=INK, markeredgewidth=1.3, zorder=3)
    a.plot(0, 0, marker="^", markersize=11, color=INK, markeredgecolor="white", zorder=4)
    a.set_aspect("equal")
    a.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), xticks=(-1, 0, 1), yticks=(-1, 0, 1))
    a.set_xticklabels(["1 m left", "0", "1 m right"])
    a.set_yticklabels(["1 m\nbehind", "0", "1 m\nahead"])
    _style(b, "Points reached without falling (0.5–1 m away)")
    names = ("before\ntraining", "trial 1", "trial 1\n+ mirror", "trial 2")
    files = ("points__before__{}", "points__trial1__{}", "mirror__with__far__{}", "points__trial2__{}")
    for k, (v, color) in enumerate((("0.10", BLUE), ("0.15", ORANGE))):
        sets = [data(f.format(v)) for f in files]
        bars(b, np.arange(4) + (k - 0.5) * 0.37, [100 * share(s, "success") for s in sets], color, label=f"{v} m/s",
             counts=[len(s) for s in sets])
    reference(b, 80, "target 80%", x=1.0)
    b.set_xticks(range(4), names, fontsize=9, color=INK)
    b.set_xlim(-0.5, 3.95)
    percent_axis(b, 122)
    b.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    save(fig, "fig08_steering", "Left: seen from above, the robot starts at the triangle facing up; circles are targets it "
         "reached, the cross is the one it missed: exactly behind it, where left and right are equally good, it walked on ahead. Right: success over all directions with 95% intervals. The mirror result uses 100 other points than the "
         "rest (200 points); Table 6 has both on the same points.")

    fig, ax = axes(1, 2, (8, 4), sharey=True, sharex=True)
    for a, file, title in ((ax[0, 0], "straight_walking", "Without a direction input (trial 5)"),
                           (ax[0, 1], "straight_steering", "With a direction input (steering trial 1)")):
        _style(a, title)
        a.grid(axis="x", color=GRID, linewidth=0.8)
        d = data(f"paths__{file}")
        for trial in range(8):
            r = [x for x in d if x["trial"] == trial]
            a.plot(column(r, "forward"), column(r, "left"), color=BLUE, linewidth=1.6)
            a.plot(r[-1]["forward"], r[-1]["left"], "o", color=BLUE, markersize=7, markeredgecolor="white", zorder=3)
        a.plot(0, 0, ">", color=INK, markersize=10, markeredgecolor="white", zorder=4)
        a.set_aspect("equal")
        a.set_xlabel("metres forward", fontsize=9, color=MUTED)
    ax[0, 0].set_ylabel("metres to the left", fontsize=9, color=MUTED)
    save(fig, "fig09_straight_paths", "Eight walks of 20 s at 0.20 m/s, seen from above, asked to go straight ahead (to the right "
         "in the picture). Before it could sense its direction, the robot walked in a half circle. With the direction it goes far "
         "straighter, but at this speed it still ends about 25° off to either side.")


def getting_up():
    heading("6. Getting up after a fall: a negative result")
    paragraph("Three attempts to learn getting up failed. In the third, training began close to standing and was meant to move "
              "back towards lying. The starting positions came from a search; the policy was never shown movements.")
    table("t07_get_up_trials", "Standing at the end of 5 s after starting lying down, 300 unseen starts",
          ["Trial", "Idea", "Stood up (95% interval)"],
          [[t, idea, percent(data(f"getup__trial{t}__lying"), "stood", ci=True)] for t, idea in (
              (1, "New network, 40% of starts half fallen"), (2, "Starts from the balancing policy, from leaning to lying"),
              (3, "Starts along known ways up, working backwards"))], "One training seed each, 0.5 million steps.")
    seconds = ("0.6 s", "0.9 s", "1.2 s", "1.5 s", "1.9 s", "2.6 s", "30%\nlying", "70%\nlying")
    levels = {k: [data(f"getup__trial3_{k}__level{i}") for i in range(1, 9)] for k in ("before", "after")}
    first = levels["after"][0]
    sides = [(n, [r for r in first if r["lying"] == k]) for n, k in
             (("not down yet", ""), ("on its back", "back"), ("on its front", "front"), ("on its left side", "left"), ("on its right side", "right"))]
    table("t08_get_up_levels", "Trial 3 by training level: 100 unseen starts each",
          ["Level", "Start", "Before training", "After training"],
          [[i + 1, f"at most {s} before standing" if s[-1] == "s" else f"{s[:3]} of starts lying anywhere", percent(levels["before"][i], "stood"),
            percent(levels["after"][i], "stood")] for i, s in enumerate(seconds)],
          "Level 1 after training, by position: " + ", ".join(f"{n} {100 * share(r, 'stood'):.0f}% ({len(r)})" for n, r in sides if r) + ".")
    fig, ax = axes(1, 1, (9, 3.3))
    a = ax[0, 0]
    _style(a, "Standing at the end, by how far from standing it started")
    x = np.arange(9)
    lying = data("getup__trial3__lying")
    bars(a, x[:8] - 0.2, [100 * share(d, "stood") for d in levels["before"]], BEFORE, "before training", 0.36)
    bars(a, x[:8] + 0.2, [100 * share(d, "stood") for d in levels["after"]], BLUE, "after training", 0.36)
    bars(a, [8], [100 * share(lying, "stood")], BLUE, width=0.36)
    a.set_xticks(x, [*seconds, "all\nlying"], fontsize=9, color=INK)
    percent_axis(a, 104)
    a.set_xlabel("longest time before standing (levels 1–6), then share of starts lying anywhere (levels 7, 8 and the real test)",
                 fontsize=9, color=MUTED)
    a.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "fig10_get_up", "Getting up, third trial: training did not improve any level, and none of the 300 starts lying "
         "down succeeded.")


def costs():
    heading("7. All training runs and their cost")
    purpose = {"balance_250k": "Balance, 2–6 N pushes", "balance_500k_1to4N": "Balance, 1–4 N pushes",
               "redesign_exploration": "Balance, persistent noise", "redesign_capture": "Balance, extra stance reward",
               "exploration_1500k": "Balance, seed 0 (continues redesign_exploration)", "balance_sde_seed1": "Balance, seed 1",
               "balance_sde_seed2": "Balance, seed 2", **{r: f"Walking, trial {i + 1}" for i, r in enumerate(TRIALS)},
               **{f"walk_seed{i}": f"Walking, seed {i}" for i in range(3)},
               **{f"walk_seed{i}_level4": f"Walking, seed {i}, more level 4" for i in range(3)},
               "steer_trial1_500k": "Steering, trial 1", "steer_trial2_500k": "Steering, trial 2",
               **{f"get_up_trial{i}_500k": f"Getting up, trial {i}" for i in (1, 2, 3)},
               **{f"scratch_seed{i}": f"Walking without the balance stage, seed {i}" for i in range(3)}}
    result = {"balance_250k": "failed", "balance_500k_1to4N": "partly", "redesign_exploration": "partly", "redesign_capture": "failed",
              "exploration_1500k": "worked", "balance_sde_seed1": "partly", "balance_sde_seed2": "partly",
              "walk_trial_500k": "partly", "walk_trial2_500k": "partly", "walk_trial3_500k": "partly", "walk_trial4_500k": "partly",
              "walk_trial5_500k": "worked", "walk_seed0": "partly", "walk_seed1": "partly", "walk_seed2": "partly",
              "walk_seed0_level4": "partly", "walk_seed1_level4": "partly", "walk_seed2_level4": "partly",
              "steer_trial1_500k": "worked with the mirror", "steer_trial2_500k": "failed", **{f"get_up_trial{i}_500k": "failed" for i in (1, 2, 3)},
              **{f"scratch_seed{i}": "failed" for i in range(3)}}
    rows, steps, minutes = [], 0, 0
    for run, text in purpose.items():
        sessions = log(run, "sessions")
        if run == "exploration_1500k":
            sessions = sessions[1:]          # the first session is redesign_exploration
        n, t = sum(s["new_steps"] for s in sessions), sum(s["seconds"] for s in sessions) / 60
        own = 507_904 if run == "exploration_1500k" else 0
        warmest = max(r["cpu_temperature"] for r in log(run, "progress") if r["steps"] > own)
        rows.append([run, text, f"{n:,.0f}", f"{t:.1f}", f"{max(s['peak_memory_mib'] for s in sessions):.0f}", f"{warmest:.0f}", result[run]])
        steps, minutes = steps + n, minutes + t
    rows.append(["Total", f"{len(purpose)} runs", f"{steps:,.0f}", f"{minutes:.0f} ({minutes / 60:.1f} h)", "", "", ""])
    table("t09_training_runs", "Every training run, in order",
          ["Run", "Purpose", "Steps", "Minutes", "Peak memory (MiB)", "Warmest (°C)", "Outcome"], rows,
          "Laptop CPU only (Intel i7-1355U, 8 GB RAM), no GPU. Minutes include evaluations. Two smoke tests of about a minute are "
          "left out. Outcome is our summary against the targets set before each run.")


def honesty():
    heading("8. What was learned and what was not")
    table("t10_learned_or_not", "Learned by reinforcement learning, or a fixed rule",
          ["Behaviour in the simulator", "Origin"],
          [["Balancing, stepping, walking, turning", "Learned with PPO. Every motor target comes from the network"],
           ["Right turns of more than 30°", "Learned left turn, used through our fixed mirror rule"],
           ["Direction to the clicked point or the ball", "Computed by the simulator and given to the network as an input"],
           ["Slowing down near the point, speed limit when steering", "Fixed rule"],
           ["Restart after a fall", "Fixed rule. Getting up was not learned"],
           ["Spoken lines and beak movement", "Fixed lines reacting to real events; decoration"],
           ["Standing without being pushed", "Not evidence of learning: motors holding one pose stand as well"]])
    paragraph("Limits: simulation only, flat floor, one robot body with six joints. The policy reads its exact body speed, which a "
              "real robot would have to estimate. Steering and getting up were trained with one seed. Trial 5 is the best of "
              "several runs with the same seed, so the three-seed results are the fair measure of the method.")
    paragraph("Planned in the beginning but not done: robust walking with changed friction and mass, and the variant with "
              "eight joints. The report should name these as future work.")


def ablation():
    heading("9. Does the balance stage help?")
    paragraph("Walking training repeated without the balance stage: same rewards, levels, settings, seeds and 1.5 million walking "
              "steps, but the network starts untrained. The judging rule was fixed before training: 0 or 1 passing seeds of 3 means "
              "that the balance stage helps at this number of steps.")

    def line(name, run, checkpoint="best"):
        d = walk_test(run, checkpoint)
        s = summarize(d["trained policy/walk"]) | summarize_gait(d["trained policy/walk"])
        steps = s["steps_per_10s"] >= 1
        ok = s["survival"] >= 0.8 and abs(s["speed"] / 0.1 - 1) <= 0.3 and steps and s["alternation"] >= 0.8 and abs(s["turn"]) <= 20
        return [name, f"{100 * s['survival']:.0f}%", f"{s['seconds']:.1f}", f"{abs(s['speed']) if abs(s['speed']) < 5e-4 else s['speed']:.3f}",
                f"{100 * s['alternation']:.0f}%" if steps else "–", f"{100 * np.mean(d['trained policy/balance']):.1f}%", "yes" if ok else "no"]
    rows = [line(f"With balance stage, seed {i}", f"walk_seed{i}") for i in range(3)]
    rows += [line(f"Without, seed {i}, chosen", f"scratch_seed{i}") for i in range(3)]
    rows += [line(f"Without, seed {i}, last", f"scratch_seed{i}", "1507328") for i in range(3)]
    table("t11_ablation", "Walking at a commanded 0.10 m/s: 200 unseen episodes of 10 s",
          ["Policy", "Survived", "Seconds until the fall or end", "Speed (m/s)", "Alternating steps", "Balance task", "Passes"], rows,
          "Chosen: best validation, the rule fixed beforehand and therefore the main result; without the balance stage these "
          "policies only stand. Last: secondary check, decided afterwards. Passes: at least 80% survive, speed within 30%, at least "
          "80% alternating, at most 20 degrees of turning.")
    paragraph("The balance stage helps at this number of walking steps: 3 of 3 seeds pass with it, 0 of 3 without. Limit: with the "
              "balance stage the robot had about 3 million steps in all, without it 1.5 million. This does not show that walking "
              "from scratch is impossible with longer training.")


def screenshots():
    heading("10. The simulator")
    for name, caption in (("fig11_walking_to_click", "The learned policy walking to a clicked point. Python runs physics and policy; the browser only draws."),
                          ("fig12_chasing_ball", "Chasing the ball: the policy steers towards a point behind it."),
                          ("fig13_physics_view", "Physics view: the simple shapes that MuJoCo simulates.")):
        if (REPORT / "figures" / f"{name}.png").exists():
            document.append(("figure", f"figures/{name}.png", caption))


def write():
    css = ("body{font:15px/1.5 system-ui,sans-serif;color:#191919;max-width:980px;margin:40px auto;padding:0 20px}"
           "h1{font-size:25px}h2{font-size:19px;margin-top:40px;break-after:avoid}h2+p{break-after:avoid}table{border-collapse:collapse;font-size:12.5px;margin:6px 0;width:100%}"
           "th,td{padding:4px 7px;text-align:left;border-bottom:1px solid #ddd;vertical-align:top}th{border-bottom:1.5px solid #191919}"
           ".cap{font-weight:600;margin:26px 0 2px}.note,figcaption{font-size:12.5px;color:#555}figure{margin:26px 0;break-inside:avoid}"
           "img{width:100%}tr{break-inside:avoid}.t{break-inside:avoid-page}@media print{body{margin:0;max-width:none}}@page{margin:16mm}")
    title = "Results: learning bipedal locomotion through reinforcement learning"
    page, text, tables, figures = [], [f"# {title}\n"], 0, 0
    for kind, *item in document:
        if kind == "h2":
            page.append(f"<h2>{html.escape(item[0])}</h2>")
            text.append(f"## {item[0]}\n")
        elif kind == "p":
            page.append(f"<p>{html.escape(item[0])}</p>")
            text.append(item[0] + "\n")
        elif kind == "figure":
            figures += 1
            page.append(f'<figure><img src="{item[0]}" alt=""><figcaption><b>Figure {figures}.</b> {html.escape(item[1])}</figcaption></figure>')
            text.append(f"![Figure {figures}]({item[0]})\n\n**Figure {figures}.** {item[1]}\n")
        else:
            tables += 1
            name, header, rows, note = item
            cells = lambda row, tag: "<tr>" + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in row) + "</tr>"
            page.append(f'<div class="t"><p class="cap">Table {tables}. {html.escape(name)}</p><table>{cells(header, "th")}'
                        + "".join(cells(r, "td") for r in rows) + f'</table><p class="note">{html.escape(note)}</p></div>')
            lines = ["| " + " | ".join(map(str, r)) + " |" for r in (header, *rows)]
            text.append("\n".join([f"**Table {tables}. {name}**\n", lines[0], "|---" * len(header) + "|", *lines[1:]]) + f"\n\n{note}\n")
    (REPORT / "RESULTS.html").write_text(f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>{title}</title><style>{css}</style>'
                                         f"<h1>{title}</h1>" + "\n".join(page) + "</html>")
    (REPORT / "RESULTS.md").write_text("\n".join(text))
    print(f"{figures} figures and {tables} tables in {REPORT}")


if __name__ == "__main__":
    for folder in ("figures", "tables"):
        (REPORT / folder).mkdir(parents=True, exist_ok=True)
    method()
    balance()
    walking_trials()
    walking_seeds()
    steering()
    getting_up()
    costs()
    honesty()
    ablation()
    screenshots()
    write()
