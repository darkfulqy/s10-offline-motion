"""Test a frozen simulator against the stock SDK. No physical I/O."""

import hashlib
import json
from pathlib import Path

from alternate import Candidate
from revision import Revision
from observe import LEGS, WHEELS, make_model, mj, np, run, step, summarize

PARAMS = json.loads(Path("frozen.json").read_text())
TRIALS = [
    ("nominal", 0.0, 0.0, 1.0, 0, 250),
    ("north", 1.1, 0.0, 1.0, 3921, 220),
    ("load", -1.33, 0.58, 1.0, 7485, 260),
    ("slip", 2.11, 0.0, 0.79, 7234, 230),
    ("grip", -0.15, 0.0, 1.14, 10423, 275),
    ("combined", -0.83, 0.42, 0.88, 7826, 240),
]


def setup(name, heading, payload, friction, seed, warm):
    m = make_model()
    base = m.body("base_link").id
    prior = m.body_mass[base]
    m.body_mass[base] += payload
    m.body_inertia[base] *= m.body_mass[base] / prior
    m.geom_friction[:, 0] *= friction
    mj.mj_setConst(m, mj.MjData(m))
    delta = None if not seed else np.random.default_rng(seed).normal(0, 0.003, 16)
    return m, dict(heading=heading, pose_delta=delta)


def reduce(d, lo, hi):
    r = summarize(d, lo, hi)
    r["peak_rms"] = max(r["rms_motor"])
    r["linear_excursion"] = np.ptp(
        np.cumsum(d["motion"][lo:hi] - r["body"], axis=0) * 0.02, axis=0
    ).tolist()
    r["min_height"] = float(np.min(d["xyz"][lo:hi, 2]))
    r["peak_leg_rate"] = float(abs(d["speed"][lo:hi][:, LEGS]).max())
    r["peak_wheel_rate"] = float(abs(d["speed"][lo:hi][:, WHEELS]).max())
    r["worst_position_step"] = float(
        abs(np.diff(d["action"][lo:hi, 1][:, LEGS], axis=0)).max()
    )
    return r


def record(m, q, options, warm, length, which):
    try:
        ref = {
            "stock": lambda: None,
            "candidate": lambda: Candidate(PARAMS),
            "revision": lambda: Revision(PARAMS),
        }[which]()
        d = run(m, q, record=True, mix=ref, **options)
        h = hashlib.sha256()
        for k in ("action", "xyz", "quat", "motion", "torque2"):
            h.update(d[k].tobytes())
        stop = warm + length
        return dict(
            whole=reduce(d, warm, stop + 150),
            on=reduce(d, warm, stop),
            steady=reduce(d, warm + 100, stop),
            after=reduce(d, stop + 50, stop + 150),
            digest=h.hexdigest(),
            end=d["xyz"][-1].tolist(),
            start=d["xyz"][warm - 1].tolist(),
            final=d["xyz"][stop - 1].tolist(),
        )
    except RuntimeError as e:
        return {"failed": str(e)}


def pair(m, options, warm, q, length, **meta):
    result = {"warm": warm, "duration": length, "steps_per_arm": len(q) * 20, **meta}
    for key in ("stock", "candidate", "revision"):
        result[key] = record(m, q, options, warm, length, key)
    print(json.dumps(result, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    for case in TRIALS:
        m, opts = setup(*case)
        for sign in [1, -1]:
            for axis in range(3):
                val = sign * 0.05
                warm = case[-1]
                pair(
                    m,
                    opts,
                    warm,
                    step(axis, val, warm, 550, 150),
                    550,
                    trial=case[0],
                    axis=axis,
                    target=val,
                )
