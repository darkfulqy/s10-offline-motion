"""Run the fixed, preregistered offline checks after choosing a candidate.

Results from this file must never enter the parameter search. It uses the same
unmodified policy and simulator for every input; no robot hardware is involved.
"""

from hashlib import sha256
from pathlib import Path
import json
import math
from multiprocessing import get_context

import numpy as np

from alternate import Candidate
from holdout import PARAMS, setup
from observe import DT, LEGS, step, run
from revision import Revision
from indicators import segments, paired

PLAN = Path("reserve.json")
assert (
    sha256(PLAN.read_bytes()).hexdigest()
    == "a143d550ac384c8a15ca6866045b7813645b1aa0850dc9e41e5540dc9a2ad08f"
)
PARAMETERS = json.loads(PLAN.read_text())


class Lag:
    def __init__(self, method, start, end):
        self.method = method
        self.start = start
        self.end = end
        self.previous = None

    def __call__(self, k, desired, action, data):
        if self.method is not None:
            self.method(k, desired, action, data)
        next_action = action.copy()
        if self.start <= k < self.end:
            action[:] = self.previous
        self.previous = next_action


def sequence(testcase, label, axis, amount):
    warm = testcase[-1]
    length = PARAMETERS["holdTicks"]
    values = step(axis, amount, warm, length, PARAMETERS["stopTicks"])
    if label == "reversal":
        values[warm + 200 : warm + 400, axis] = -amount
    return values


def rotation_angle(quaternions):
    return 2 * np.arcsin(np.minimum(1, np.linalg.norm(quaternions[:, 1:3], axis=1)))


def stats(traces, start, axis, label):
    end = start + PARAMETERS["holdTicks"]
    active = slice(start, end)
    s = slice(start + 100, end)
    if label == "reversal":
        # Three 4-second segments; retain 3 full seconds after each reversal.
        seconds = np.arange(600) % 200 >= 50
        s = np.arange(start, end)[seconds]
    velocity = traces["motion"][s, axis]
    v = velocity * np.sign(traces["target"][s, axis])
    inc = np.diff(traces["motion"][active, axis])
    seconds = v.reshape(-1, 50).mean(axis=1)
    loads = traces["torque2"][active]
    transition_loads = traces["torque2"][start : end + 100]
    path = traces["motion"][active]
    action = traces["action"][start - 1 : end + 100, 1][:, LEGS]
    all_motion = traces["motion"]
    profile = np.ascontiguousarray(np.column_stack((all_motion, traces["torque2"])))
    return {
        "mean_directed": float(v.mean()),
        "min_second": float(seconds.min()),
        "seconds": seconds.tolist(),
        "std_directed": float(v.std()),
        "mean_motion": traces["motion"][s].mean(axis=0).tolist(),
        "reverse_fraction": float(np.mean(v < 0)),
        "backward_travel": float(np.maximum(-v, 0).sum() * DT),
        "delta_v_rms": float(np.sqrt(np.mean(inc**2))),
        "max_motion": np.abs(path).max(axis=0).tolist(),
        "motor_rms": np.sqrt(np.mean(loads, axis=0)).tolist(),
        "motor_peak": np.max(traces["peak"][active], axis=0).tolist(),
        "rms_with_stop": np.sqrt(np.mean(transition_loads, axis=0)).tolist(),
        "max_tilt": float(rotation_angle(traces["quat"][active]).max()),
        "max_target_jump": float(np.max(np.abs(np.diff(action, axis=0)))),
        "stop_velocity": all_motion[end : end + 100].mean(axis=0).tolist(),
        "late_drift": all_motion[end + 100 :].mean(axis=0).tolist(),
        "trace_sha256": sha256(profile.tobytes()).hexdigest(),
    }


def perform(item):
    scenario, kind, axis, amount = item
    m, options = setup(*scenario)
    warm = scenario[-1]
    values = sequence(scenario, kind, axis, amount)
    assert values.shape == (warm + 800, 3)
    answer = {
        "condition": scenario[0],
        "kind": kind,
        "axis": axis,
        "target": amount,
        "input_sha256": sha256(values.tobytes()).hexdigest(),
        "steps_per_version": len(values) * 20,
    }
    for name, build in (
        ("stock", lambda: None),
        ("previous", lambda: Candidate(PARAMS)),
        ("revision", lambda: Revision(PARAMS)),
    ):
        mix = build()
        if kind == "delay":
            mix = Lag(mix, warm, warm + 600)
        try:
            traces = run(m, values, record=True, mix=mix, **options)
            answer[name] = stats(traces, warm, axis, kind)
            answer[name]["extra"] = segments(traces, warm, axis)

        except RuntimeError as err:
            answer[name] = {"failed": str(err)}
    limits = m.actuator_ctrlrange[:, 1]
    assert np.array_equal(limits, [50, 50, 50, 14] * 4)
    for name in ("previous", "revision"):
        if "extra" in answer["stock"] and "extra" in answer[name]:
            answer[name]["versus_stock"] = paired(
                answer["stock"]["extra"], answer[name]["extra"], limits
            )
    return answer


def cases():
    for case in PARAMETERS["test_cases"]:
        for axis in range(3):
            for amount in PARAMETERS["single_commands"]:
                yield case, "single", axis, amount
        if case[0] in ("r2", "r5", "r7", "r8"):
            for amount in PARAMETERS["single_commands"]:
                yield case, "delay", 1, amount
        if case[0] in ("r3", "r6"):
            yield case, "reversal", 1, 0.05


if __name__ == "__main__":
    selected = list(cases())
    assert len(selected) == 58
    with get_context("fork").Pool(3) as pool:
        for evidence in pool.imap(perform, selected):
            print(
                json.dumps(evidence, separators=(",", ":"), allow_nan=False), flush=True
            )
