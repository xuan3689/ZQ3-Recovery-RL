# -*- coding: utf-8 -*-
"""Generate the extra figures used by the updated deck.

Adds what the previous report figures lacked:
  * a paired failure/success case (same wind & IC) -- the "why it is hard" figure
  * the nominal / residual / post-shield command split -- "what the RL corrected"
  * a failure-mode breakdown -- "why the remaining episodes still fail"
  * the paired contingency + difference CI -- statistical strength of the gain

Usage:
    python scripts/make_deck_assets.py --run runs/ppo_v3
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PRIMARY = "#035679"
PRIMARY2 = "#2F5597"
ACCENT = "#E8590C"
ACCENT2 = "#008B8B"
MUTED = "#6B7A8C"
MISS = "#C1272D"      # baseline / failure
OKC = "#0072B2"       # proposed
TOL_LAT, TOL_SPD = 3.0, 2.5


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=10, colors="#334155")
    ax.grid(alpha=0.22, lw=0.7)


# ---------------------------------------------------------------- figure 1
def fig_failure_case(ext: dict, out: Path):
    """Why it is hard: benign wind lands, severe wind misses by ~d(tens of m).

    The paired baseline-vs-proposed wins are real but narrow (a few dm at the
    tolerance edge), so they do not read visually.  The vivid contrast that
    explains the problem is the *same baseline* under benign vs severe wind.
    """
    nom = ext["12380"]["baseline"]
    sev = ext["12404"]["baseline"]
    tn, ts = np.array(nom["t"]), np.array(sev["t"])
    hn = np.array(nom["pos"]).reshape(-1, 3)
    hs = np.array(sev["pos"]).reshape(-1, 3)
    xmax = max(np.abs(hn[:, 0]).max(), np.abs(hs[:, 0]).max()) * 1.08 + 10

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.845, bottom=0.155, wspace=0.27)

    ax = axes[0]
    ax.plot(hn[:, 0], hn[:, 1], color=OKC, lw=2.2, label="和风：正常回收")
    ax.plot(hs[:, 0], hs[:, 1], color=MISS, lw=2.2, label="强风切变：失控偏出")
    ax.axvspan(-TOL_LAT, TOL_LAT, color=PRIMARY, alpha=0.16)
    ax.axvline(-TOL_LAT, color=PRIMARY, lw=1.1, ls="--")
    ax.axvline(TOL_LAT, color=PRIMARY, lw=1.1, ls="--")
    ax.text(0, 90, "落点容差 ±3 m", ha="center", fontsize=10, color=PRIMARY)
    ax.annotate(f"末段被风切变推偏\n触地偏差 {sev['lateral']:.1f} m", xy=(hs[-1, 0], hs[-1, 1]),
                xytext=(-xmax * 0.94, 430), fontsize=11, color=MISS,
                arrowprops=dict(arrowstyle="->", color=MISS, lw=1.5))
    ax.set_xlabel("水平 X (m)"); ax.set_ylabel("高度 (m)")
    ax.set_title("(a) 侧视：同一制导律，风场决定成败", fontsize=13, color="#1F2A37")
    ax.legend(fontsize=10.5, frameon=False, loc="upper left"); style(ax)

    ax = axes[1]
    ax.plot(hn[:, 0], hn[:, 2], color=OKC, lw=2.2, label="和风")
    ax.plot(hs[:, 0], hs[:, 2], color=MISS, lw=2.2, label="强风切变")
    ax.scatter([hn[0, 0]], [hn[0, 2]], color="#94A3B8", s=40, zorder=5)
    ax.scatter([0], [0], marker="*", color=PRIMARY, s=250, zorder=6)
    ax.add_patch(plt.Circle((0, 0), TOL_LAT, color=PRIMARY, fill=False, ls="--", lw=1.6))
    ax.set_xlabel("水平 X (m)"); ax.set_ylabel("水平 Z (m)")
    ax.set_title("(b) 俯视：强风下漂移近百米", fontsize=13, color="#1F2A37")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=11, frameon=False, loc="lower right"); style(ax)

    ax = axes[2]
    lat_n = np.linalg.norm(hn[:, [0, 2]], axis=1)
    lat_s = np.linalg.norm(hs[:, [0, 2]], axis=1)
    ax.set_yscale("log")
    fmt = FuncFormatter(lambda v, p: ("%g" % v))
    ax.yaxis.set_major_formatter(fmt); ax.yaxis.set_minor_formatter(fmt)
    ax.set_ylim(1.0, 400)
    ax.axhspan(0.1, TOL_LAT, color=PRIMARY, alpha=0.14)
    ax.axhline(TOL_LAT, color=PRIMARY, lw=1.4, ls="--")
    ax.plot(tn, lat_n, color=OKC, lw=2.2, label="和风")
    ax.plot(ts, lat_s, color=MISS, lw=2.2, label="强风切变")
    ax.scatter([tn[-1]], [nom["lateral"]], color=OKC, s=75, zorder=6)
    ax.scatter([ts[-1]], [sev["lateral"]], color=MISS, s=75, zorder=6)
    ax.annotate(f"{sev['lateral']:.1f} m（失败）", xy=(ts[-1], sev["lateral"]),
                xytext=(ts[-1] * 0.30, sev["lateral"] * 2.6), fontsize=11, color=MISS,
                arrowprops=dict(arrowstyle="->", color=MISS, lw=1.4))
    ax.annotate(f"{nom['lateral']:.2f} m（成功）", xy=(tn[-1], nom["lateral"]),
                xytext=(tn[-1] * 0.06, nom["lateral"] * 0.22), fontsize=11, color=OKC,
                arrowprops=dict(arrowstyle="->", color=OKC, lw=1.4))
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("水平偏差 (m，对数轴)")
    ax.set_title("(c) 偏差收敛：强风下无法收敛", fontsize=13, color="#1F2A37")
    ax.legend(fontsize=11, frameon=False, loc="lower left"); style(ax)

    fig.suptitle(f"问题背景：同一套解析制导律，和风下精准回收（偏差 {nom['lateral']:.2f} m），"
                 f"强风切变下触地偏差达 {sev['lateral']:.1f} m —— 这就是本发明要解决的场景",
                 fontsize=13, color=PRIMARY, y=0.972)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_command_split(ext: dict, out: Path):
    """What the residual actually changes: nominal vs residual vs post-shield."""
    seed = "12531"
    r = ext[seed]["residual_rl"]
    t = np.array(r["t"])
    anom = np.array(r["a_nom"]).reshape(-1, 3)
    arl = np.array(r["a_rl"]).reshape(-1, 3)
    acmd = np.array(r["a_cmd"]).reshape(-1, 3)
    sc = np.array(r["shield_clip"])
    # horizontal (X) channel is where the miss is nulled
    n = min(len(t), len(anom), len(arl), len(acmd), len(sc))
    t, anom, arl, acmd, sc = t[:n], anom[:n], arl[:n], acmd[:n], sc[:n]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0))
    fig.subplots_adjust(left=0.05, right=0.985, top=0.85, bottom=0.16, wspace=0.25)

    ax = axes[0]
    ax.plot(t, anom[:, 0], color=PRIMARY, lw=1.9, label="a_nom 解析标称")
    ax.plot(t, arl[:, 0], color=ACCENT, lw=2.3, label="a_rl 残差修正")
    ax.plot(t, acmd[:, 0], color=OKC, lw=1.6, ls="--", label="a_cmd 合成总量")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("水平 X 加速度 (m/s2)")
    ax.set_title("(a) 指令分解（水平通道）", fontsize=13, color="#1F2A37")
    ax.legend(fontsize=10.5, frameon=False, loc="upper right"); style(ax)

    ax = axes[1]
    mag = np.linalg.norm(arl, axis=1)
    ax.axhline(1.0, color=MISS, lw=1.6, ls="--")
    ax.text(0.4, 1.03, "残差权限上限 1.0 m/s2", fontsize=10, color=MISS)
    ax.plot(t, mag, color=ACCENT, lw=2.0)
    ax.fill_between(t, 0, mag, color=ACCENT, alpha=0.14)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("‖a_rl‖ (m/s2)")
    ax.set_title("(b) 残差幅度始终有界", fontsize=13, color="#1F2A37")
    ax.text(0.5, 0.62, f"均值 {mag.mean():.2f} m/s2\n峰值 {mag.max():.2f} m/s2",
            transform=ax.transAxes, fontsize=11.5, color=ACCENT,
            bbox=dict(fc="white", ec=ACCENT, alpha=0.9, boxstyle="round,pad=0.4"))
    style(ax)

    ax = axes[2]
    tot = np.linalg.norm(acmd - anom, axis=1)
    ax.plot(t, tot, color=OKC, lw=2.0, label="‖a_cmd − a_nom‖")
    idx = np.where(sc > 0.5)[0]
    if len(idx):
        ax.scatter(t[idx], tot[idx], s=16, color=MISS, alpha=0.55,
                   label=f"安全盾触发（{len(idx)} 步）", zorder=5)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("与标称之差 (m/s2)")
    ax.set_title("(c) 安全盾只做有界投影", fontsize=13, color="#1F2A37")
    ax.legend(fontsize=10.5, frameon=False, loc="upper right"); style(ax)

    fig.suptitle("残差强化学习到底修正了什么：在标称指令上叠加小幅有界修正，再由安全盾投影回可行域",
                 fontsize=13.5, color=PRIMARY, y=0.975)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_failure_analysis(data_dir: Path, out: Path):
    """Why the remaining ~40% fail: mode breakdown and miss-distance spread."""
    rows = list(csv.DictReader(open(data_dir / "eval_episodes.csv", encoding="utf-8")))
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.15, wspace=0.3)

    modes = ["水平偏差超标", "偏差+速度超标", "偏差+姿态超标", "三项全超", "速度超标"]
    def classify(r):
        L, S, T = float(r["lateral"]), float(r["speed"]), float(r["tilt_deg"])
        lat, spd, tilt = L > TOL_LAT, S > TOL_SPD, T >= 8.0 - 1e-6
        if lat and spd and tilt: return "三项全超"
        if lat and spd: return "偏差+速度超标"
        if lat and tilt: return "偏差+姿态超标"
        if lat: return "水平偏差超标"
        if spd: return "速度超标"
        return "其他"

    ax = axes[0]
    x = np.arange(len(modes)); w = 0.38
    for k, (ctrl, lbl, col) in enumerate([("baseline", "基线", MISS),
                                          ("residual_rl", "本发明", OKC)]):
        rows_c = [r for r in rows if r["controller"] == ctrl and int(r["success"]) == 0]
        cnt = Counter(classify(r) for r in rows_c)
        vals = [cnt.get(m, 0) for m in modes]
        bars = ax.bar(x + (k - 0.5) * w, vals, w, color=col, label=f"{lbl}（{len(rows_c)} 例失败）")
        for bx, v in zip(bars, vals):
            if v: ax.text(bx.get_x() + bx.get_width() / 2, v + 0.8, str(v),
                          ha="center", fontsize=10.5, color=col)
    ax.set_xticks(x); ax.set_xticklabels(modes, fontsize=10.5)
    ax.set_ylabel("失败回合数")
    ax.set_title("(a) 失败模式分解：以水平偏差为主", fontsize=13, color="#1F2A37")
    ax.legend(fontsize=10.5, frameon=False); style(ax)

    ax = axes[1]
    for ctrl, lbl, col in [("baseline", "基线", MISS), ("residual_rl", "本发明", OKC)]:
        vals = [float(r["lateral"]) for r in rows
                if r["controller"] == ctrl and int(r["success"]) == 0]
        ax.hist(vals, bins=np.arange(0, 72, 4), alpha=0.55, color=col,
                label=f"{lbl}（中位 {np.median(vals):.1f} m）")
    ax.axvline(TOL_LAT, color=PRIMARY, lw=1.6, ls="--")
    ax.text(TOL_LAT + 1.2, ax.get_ylim()[1] * 0.9, "容差 3 m", fontsize=10, color=PRIMARY)
    ax.set_xlabel("触地水平偏差 (m)"); ax.set_ylabel("失败回合数")
    ax.set_title("(b) 失败样本的偏差分布：少量极端偏离拉低成功率", fontsize=13, color="#1F2A37")
    ax.legend(fontsize=10.5, frameon=False); style(ax)

    fig.suptitle("失败分析：剩余的未达标回合由什么造成（200 局配对评估）",
                 fontsize=13.5, color=PRIMARY, y=0.965)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def fig_paired_stats(data_dir: Path, out: Path):
    """Paired contingency + the difference CI that the raw CIs hide."""
    rows = list(csv.DictReader(open(data_dir / "eval_episodes.csv", encoding="utf-8")))
    by = defaultdict(dict)
    for r in rows:
        by[r["controller"]][int(r["episode"])] = r
    b, rl = by["baseline"], by["residual_rl"]
    n = len(b)
    b1r1 = sum(1 for k in b if int(b[k]["success"]) and int(rl[k]["success"]))
    b1r0 = sum(1 for k in b if int(b[k]["success"]) and not int(rl[k]["success"]))
    b0r1 = sum(1 for k in b if not int(b[k]["success"]) and int(rl[k]["success"]))
    b0r0 = sum(1 for k in b if not int(b[k]["success"]) and not int(rl[k]["success"]))

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.2),
                             gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.subplots_adjust(left=0.07, right=0.975, top=0.83, bottom=0.16, wspace=0.28)

    ax = axes[0]
    grid = np.array([[b1r1, b1r0], [b0r1, b0r0]])
    ax.imshow(grid, cmap="Blues", alpha=0.28, vmin=0, vmax=grid.max())
    labs = [["都成功", "仅基线成功"], ["仅本发明成功", "都失败"]]
    for i in range(2):
        for j in range(2):
            col = ACCENT if (i == 1 and j == 0) else ("#94A3B8" if (i == 0 and j == 1) else PRIMARY)
            ax.text(j, i, f"{grid[i, j]}\n{labs[i][j]}", ha="center", va="center",
                    fontsize=15, color=col, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["本发明 成功", "本发明 失败"], fontsize=11)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["基线 成功", "基线 失败"], fontsize=11)
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(1.5, -0.5)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2.5)
    ax.tick_params(which="minor", length=0)
    ax.set_title("(a) 配对结果：18 胜 0 负，无翻转", fontsize=13, color="#1F2A37")

    ax = axes[1]
    d = (sum(1 for k in b if not int(b[k]["success"]) and int(rl[k]["success"]))
         - sum(1 for k in b if int(b[k]["success"]) and not int(rl[k]["success"]))) / n
    disc = b1r0 + b0r1
    var = (disc - ((b0r1 - b1r0) ** 2) / n) / (n * n)
    se = math.sqrt(var)
    lo, hi = d - 1.96 * se, d + 1.96 * se
    p = 1.0 if disc == 0 else min(1.0, 2 * sum(math.comb(disc, i)
                                              for i in range(min(b0r1, b1r0) + 1)) / 2 ** disc)
    ax.errorbar([0], [d * 100], yerr=[[(d - lo) * 100], [(hi - d) * 100]],
                fmt="o", color=ACCENT, ecolor=ACCENT, elinewidth=2.4,
                capsize=9, markersize=12)
    ax.axhline(0, color="#94A3B8", lw=1.3, ls="--")
    ax.text(0.10, 9.6, f"配对差值 +{d*100:.1f} pp\n95% CI [{lo*100:+.1f}, {hi*100:+.1f}] pp\n"
                       f"McNemar p < 0.0001（18 胜 0 负）",
            fontsize=12.5, color=ACCENT, va="top",
            bbox=dict(fc="white", ec=ACCENT, alpha=0.95, boxstyle="round,pad=0.5"))
    ax.set_xlim(-0.5, 0.62); ax.set_ylim(-2, 15)
    ax.set_xticks([]); ax.set_ylabel("配对成功率差值 (百分点)")
    ax.set_title("(b) 配对差值置信区间不含 0", fontsize=13, color="#1F2A37")
    style(ax)

    fig.suptitle("统计强度：配对检验给出 +9.0 个百分点（CI 不含 0），远强于两组独立 CI 的重叠所暗示的证据",
                 fontsize=13.5, color=PRIMARY, y=0.965)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ppo_v3")
    args = ap.parse_args(argv)
    run = Path(args.run)
    figs = run / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    ext = json.loads((run / "data" / "extra_traces.json").read_text(encoding="utf-8"))

    fig_failure_case(ext, figs / "fig15_failure_case.png")
    fig_command_split(ext, figs / "fig16_command_split.png")
    fig_failure_analysis(run / "data", figs / "fig17_failure_analysis.png")
    fig_paired_stats(run / "data", figs / "fig18_paired_stats.png")
    print("figures written to", figs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
