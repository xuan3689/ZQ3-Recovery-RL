# -*- coding: utf-8 -*-
"""Render the paired A/B recovery demo video from recorded traces.

Left = analytic baseline, right = proposed (predictive perception + residual RL),
same wind and initial conditions.  Frames are driven by the *common* elapsed
time so the two vehicles are always compared at the same instant.  Output is an
MP4 (H.264 / yuv420p, even dimensions) suitable for embedding in a PPT slide.

Usage:
    python scripts/make_demo_video.py --run runs/ppo_v3 --seed 12465
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PRIMARY = "#035679"
MISS = "#C1272D"
OKC = "#0072B2"
LAND = "#0A7D3E"
TOL_LAT, TOL_SPD = 3.0, 2.5

W, H_FIG = 12.8, 7.2
FPS = 25


def build(entry: dict, seed: str, out: Path, tag: str):
    b, r = entry["baseline"], entry["residual_rl"]
    # resample both onto a common time base
    t_end = min(np.array(b["t"])[-1], np.array(r["t"])[-1])
    t_common = np.arange(0.0, t_end, 1.0 / FPS)

    def interp(tr, key, cols=3, scale=1.0):
        t = np.array(tr["t"])
        a = np.array(tr[key], dtype=float).reshape(-1, cols)
        out_ = np.empty((len(t_common), cols))
        for c in range(cols):
            out_[:, c] = np.interp(t_common, t, a[:, c]) * scale
        return out_

    pB = interp(b, "pos"); pR = interp(r, "pos")
    tiltB = np.interp(t_common, np.array(b["t"]), np.array(b["tilt_deg"]))
    tiltR = np.interp(t_common, np.array(r["t"]), np.array(r["tilt_deg"]))
    thrB = np.interp(t_common, np.array(b["t"]), np.array(b["throttle"]))
    thrR = np.interp(t_common, np.array(r["t"]), np.array(r["throttle"]))
    latB = np.hypot(pB[:, 0], pB[:, 2])
    latR = np.hypot(pR[:, 0], pR[:, 2])

    # global limits so both panels share a scale
    xmax = max(np.abs(pB[:, 0]).max(), np.abs(pR[:, 0]).max()) * 1.08 + 10
    zmax = max(np.abs(pB[:, 2]).max(), np.abs(pR[:, 2]).max()) * 1.08 + 10
    alt_max = max(pB[:, 1].max(), pR[:, 1].max()) * 1.06

    fig = plt.figure(figsize=(W, H_FIG), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[3.0, 1.15], width_ratios=[1, 1, 1.15],
                          left=0.045, right=0.985, top=0.90, bottom=0.075,
                          wspace=0.20, hspace=0.34)
    ax_sB = fig.add_subplot(gs[0, 0])   # side view baseline
    ax_sR = fig.add_subplot(gs[0, 1])   # side view proposed
    ax_telem = fig.add_subplot(gs[:, 2])  # telemetry over time
    ax_thr = fig.add_subplot(gs[1, 0:2])  # throttle

    for ax, name, col, lat in ((ax_sB, "基线（解析制导）", MISS, b),
                               (ax_sR, "本发明（预测感知 + 残差 RL）", OKC, r)):
        ax.set_xlim(-xmax, xmax); ax.set_ylim(0, alt_max)
        ax.axvspan(-TOL_LAT, TOL_LAT, color=PRIMARY, alpha=0.18)
        ax.axhline(0, color="#4B5563", lw=2.0)
        ax.set_xlabel("水平 X (m)", fontsize=10.5)
        ax.set_ylabel("高度 (m)", fontsize=10.5)
        ax.set_title(name, fontsize=13, color=col, pad=8)
        ax.tick_params(labelsize=9.5, colors="#334155")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(alpha=0.18, lw=0.6)

    (trailB,) = ax_sB.plot([], [], color=MISS, lw=1.6, alpha=0.55)
    (rockB,) = ax_sB.plot([], [], marker="v", ms=11, color=MISS, zorder=6)
    (trailR,) = ax_sR.plot([], [], color=OKC, lw=1.6, alpha=0.55)
    (rockR,) = ax_sR.plot([], [], marker="v", ms=11, color=OKC, zorder=6)

    txtB = ax_sB.text(0.03, 0.93, "", transform=ax_sB.transAxes, fontsize=11.5,
                      color=MISS, va="top",
                      bbox=dict(fc="white", ec=MISS, alpha=0.92, boxstyle="round,pad=0.34"))
    txtR = ax_sR.text(0.03, 0.93, "", transform=ax_sR.transAxes, fontsize=11.5,
                      color=OKC, va="top",
                      bbox=dict(fc="white", ec=OKC, alpha=0.92, boxstyle="round,pad=0.34"))

    # telemetry panel: horizontal error (log) + speed
    ax_telem.set_yscale("log")
    ax_telem.set_ylim(1.0, 400)
    ax_telem.axhspan(0.1, TOL_LAT, color=PRIMARY, alpha=0.16)
    ax_telem.axhline(TOL_LAT, color=PRIMARY, lw=1.3, ls="--")
    ax_telem.plot(t_common, latB, color=MISS, lw=2.0, label="基线 水平偏差")
    ax_telem.plot(t_common, latR, color=OKC, lw=2.0, label="本发明 水平偏差")
    ax_telem.set_xlim(0, t_end); ax_telem.set_xlabel("时间 (s)", fontsize=10.5)
    ax_telem.set_ylabel("水平偏差 (m)", fontsize=10.5)
    ax_telem.set_title("偏差收敛（对数轴）", fontsize=12, color="#1F2A37", pad=8)
    ax_telem.tick_params(labelsize=9.5, colors="#334155")
    ax_telem.grid(alpha=0.18, lw=0.6)
    ax_telem.legend(fontsize=10, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax_telem.spines[s].set_visible(False)
    (mB,) = ax_telem.plot([], [], "o", color=MISS, ms=7, zorder=6)
    (mR,) = ax_telem.plot([], [], "o", color=OKC, ms=7, zorder=6)

    ax_thr.set_xlim(0, t_end); ax_thr.set_ylim(0, 1.05)
    ax_thr.axhline(0.35, color=MISS, lw=1.2, ls="--")
    ax_thr.text(t_end * 0.01, 0.37, "节流下限 35%", fontsize=9.5, color=MISS)
    ax_thr.plot(t_common, thrB, color=MISS, lw=1.9, label="基线 节流")
    ax_thr.plot(t_common, thrR, color=OKC, lw=1.9, label="本发明 节流")
    ax_thr.set_xlabel("时间 (s)", fontsize=10.5); ax_thr.set_ylabel("节流比", fontsize=10.5)
    ax_thr.set_title("发动机节流", fontsize=12, color="#1F2A37", pad=6)
    ax_thr.tick_params(labelsize=9.5, colors="#334155")
    ax_thr.grid(alpha=0.18, lw=0.6)
    ax_thr.legend(fontsize=10, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax_thr.spines[s].set_visible(False)

    sup = fig.suptitle("", fontsize=15, color=PRIMARY, y=0.975)

    def frame_init():
        return (trailB, rockB, trailR, rockR, txtB, txtR, mB, mR, sup)

    def update(k):
        trailB.set_data(pB[:k + 1, 0], pB[:k + 1, 1])
        rockB.set_data([pB[k, 0]], [pB[k, 1]])
        trailR.set_data(pR[:k + 1, 0], pR[:k + 1, 1])
        rockR.set_data([pR[k, 0]], [pR[k, 1]])
        landed = k >= len(t_common) - 1
        stB = "已着陆" if (landed and b["success"]) else ("着陆失败" if landed else "下降中")
        stR = "已着陆" if (landed and r["success"]) else ("着陆失败" if landed else "下降中")
        txtB.set_text(f"{stB}\n高度 {pB[k,1]:6.0f} m\n偏差 {latB[k]:6.2f} m  倾角 {tiltB[k]:4.1f}°")
        txtR.set_text(f"{stR}\n高度 {pR[k,1]:6.0f} m\n偏差 {latR[k]:6.2f} m  倾角 {tiltR[k]:4.1f}°")
        mB.set_data([t_common[k]], [latB[k]])
        mR.set_data([t_common[k]], [latR[k]])
        sup.set_text(f"同一风场与初始条件（seed={seed}）　　t = {t_common[k]:5.1f} s")
        return frame_init()

    writer = FFMpegWriter(fps=FPS, bitrate=4200,
                          codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-profile:v", "high"])
    with writer.saving(fig, str(out), dpi=100):
        for k in range(len(t_common)):
            update(k)
            writer.grab_frame(facecolor="white")
    plt.close(fig)
    print(f"wrote {out}  ({len(t_common)} frames, {t_end:.1f}s)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ppo_v3")
    ap.add_argument("--seed", default="12465")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    run = Path(args.run)
    ext = json.loads((run / "data" / "extra_traces.json").read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else run / "figures" / f"demo_ab_seed{args.seed}.mp4"
    build(ext[args.seed], args.seed, out, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
