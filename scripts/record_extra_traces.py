# -*- coding: utf-8 -*-
"""Record paired traces with the a_nom / a_rl / a_cmd decomposition.

The stock ``rollout_trace`` does not expose the split between the analytic
nominal command, the bounded RL residual and the post-shield command, and the
stock ``traces.json`` only ships 4 scenarios.  This script re-runs chosen paired
seeds (same wind, same initial conditions) on both controllers, records the
decomposition and writes ``extra_traces.json`` for the figures and the video.

Usage:
    python scripts/record_extra_traces.py --run runs/ppo_v3 --seeds 12465,12510
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zq3rl.config import Config            # noqa: E402
from zq3rl.env import RecoveryEnv          # noqa: E402
from zq3rl.ppo import PPOTrainer           # noqa: E402
from zq3rl.utils import set_global_seed    # noqa: E402


def record(env: RecoveryEnv, policy, use_residual: bool, seed: int) -> dict:
    """Roll one episode, capturing nominal / residual / commanded acceleration."""
    obs, _ = env.reset(seed=seed)
    rec = {k: [] for k in ("t", "pos", "vel", "tilt_deg", "throttle",
                           "a_nom", "a_rl", "a_cmd", "shield_clip",
                           "dist_est", "dist_pred", "true_dist")}

    # capture the two guidance stages by wrapping the controller
    orig_baseline = env.controller.compute_baseline
    orig_finalize = env.controller.finalize
    box = {}

    def cap_baseline(*a, **k):
        sol = orig_baseline(*a, **k)
        box["a_nom"] = np.asarray(sol.accel, dtype=float).copy()
        return sol

    def cap_finalize(sol, pred, residual, *a, **k):
        accel, cmd, rep = orig_finalize(sol, pred, residual, *a, **k)
        box["a_rl"] = np.asarray(residual, dtype=float).copy()
        box["a_cmd"] = np.asarray(accel, dtype=float).copy()
        return accel, cmd, rep

    env.controller.compute_baseline = cap_baseline
    env.controller.finalize = cap_finalize

    done = trunc = False
    while not (done or trunc):
        action = policy(obs) if policy is not None else np.zeros(3)
        obs, _r, done, trunc, info = env.step(action)
        st = env.state
        wind_v = env.wind.velocity(st.pos[1])
        true_dist = -0.5 * float(np.exp(-max(st.pos[1], 0.0) / 8500.0) * 1.225) \
            * np.linalg.norm(st.vel - wind_v) * (st.vel - wind_v) \
            * env.rocket.cd_a / st.mass
        rec["t"].append(env.t)
        rec["pos"].append(st.pos.copy())
        rec["vel"].append(st.vel.copy())
        rec["tilt_deg"].append(abs(st.tilt) / np.pi * 180.0)
        rec["throttle"].append(st.throttle)
        rec["a_nom"].append(box.get("a_nom", np.zeros(3)))
        rec["a_rl"].append(box.get("a_rl", np.zeros(3)))
        rec["a_cmd"].append(box.get("a_cmd", np.zeros(3)))
        rec["shield_clip"].append(float(bool(info["shield_clip"])))
        out = env.perception.output()
        rec["dist_est"].append(np.asarray(out.disturbance, float).copy())
        rec["dist_pred"].append(np.asarray(out.disturbance_pred, float).copy())
        rec["true_dist"].append(true_dist.copy())

    env.controller.compute_baseline = orig_baseline
    env.controller.finalize = orig_finalize

    out = {k: np.asarray(v) for k, v in rec.items()}
    out["success"] = bool(info["success"])
    out["lateral"] = float(info["lateral"])
    out["speed"] = float(info["speed"])
    out["tilt_final"] = float(info["tilt_deg"])
    out["fuel_used"] = float(info["fuel_used"])
    return out


def to_json(tr: dict) -> dict:
    def r3(a):
        return [round(float(x), 3) for x in np.asarray(a).ravel()]
    return {
        "t": r3(tr["t"]), "pos": r3(tr["pos"]), "vel": r3(tr["vel"]),
        "tilt_deg": r3(tr["tilt_deg"]), "throttle": r3(tr["throttle"]),
        "a_nom": r3(tr["a_nom"]), "a_rl": r3(tr["a_rl"]), "a_cmd": r3(tr["a_cmd"]),
        "shield_clip": r3(tr["shield_clip"]),
        "dist_est": r3(tr["dist_est"]), "dist_pred": r3(tr["dist_pred"]),
        "true_dist": r3(tr["true_dist"]),
        "n": int(len(tr["t"])), "success": tr["success"],
        "lateral": round(tr["lateral"], 3), "speed": round(tr["speed"], 3),
        "tilt_final": round(tr["tilt_final"], 3),
        "fuel_used": round(tr["fuel_used"], 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ppo_v3")
    ap.add_argument("--seeds", default="12465,12510")
    ap.add_argument("--seed0", type=int, default=12345,
                    help="first Monte-Carlo seed; episodes are replayed in order from 0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = Config()
    run_dir = Path(args.run)
    out_path = Path(args.out) if args.out else run_dir / "data" / "extra_traces.json"
    seed0 = int(args.seed0)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    #: episode index (0-based) whose reset seed equals the requested Monte-Carlo
    #: seed, i.e. the episode `evaluate.py` ran as ``seed0 + i``
    want = {s: s - seed0 for s in seeds}
    max_i = max(want.values())

    set_global_seed(seed0)
    env_rl = RecoveryEnv(cfg, seed=seed0, curriculum_level=1.0,
                         use_prediction=True, use_residual=True, use_sensors=True)
    trainer = PPOTrainer(env_rl, cfg.ppo, seed=seed0, device="cpu")
    trainer.load(str(run_dir / "models" / "final.pt"))
    trainer.net.eval()

    def policy(obs):
        a, _, _ = trainer.net.act(obs, deterministic=True)
        return a

    # The sensor suite binds its RNG in ``RecoveryEnv.__init__`` and keeps
    # consuming it across episodes, so a trajectory is only reproducible if the
    # episode is reached by replaying every earlier episode in order -- exactly
    # as ``evaluate.py`` did.  Replaying a single seed in isolation gives a
    # different (non-comparable) trajectory.
    store = {}
    for name, up, ur in (("baseline", False, False), ("residual_rl", True, True)):
        env = RecoveryEnv(cfg, seed=seed0, curriculum_level=1.0,
                          use_prediction=up, use_residual=ur, use_sensors=True)
        for i in range(max_i + 1):
            tag = f"seed {seed0 + i} {name:12s}"
            if i not in want.values():
                obs, _ = env.reset(seed=seed0 + i)
                d = t = False
                while not (d or t):
                    obs, _r, d, t, _info = env.step(policy(obs) if ur else np.zeros(3))
                continue
            tr = record(env, policy if ur else None, ur, seed0 + i)
            s = str(seed0 + i)
            store.setdefault(s, {})[name] = to_json(tr)
            print(f"{tag} success={tr['success']} lat={tr['lateral']:6.2f} spd={tr['speed']:5.2f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
