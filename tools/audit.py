"""Audit saved simulation logs. Does not import the simulator or an actuator driver."""

from pathlib import Path
from hashlib import sha256
from statistics import median, mean
from collections import Counter
import math
import json
import sys

HERE = Path(__file__).resolve().parents[1]
VERSIONS = ("stock", "previous", "revision")
REFS = ("stock", "candidate", "revision")


def require(check, msg):
    if not check:
        raise ValueError(msg)


def load(folder, name):
    return [
        json.loads(line)
        for line in (folder / (name + ".jsonl")).read_text().splitlines()
    ]


def check_floats(x):
    if isinstance(x, float):
        require(math.isfinite(x), "non-finite metric")
    elif isinstance(x, dict):
        for v in x.values():
            check_floats(v)
    elif isinstance(x, list):
        for v in x:
            check_floats(v)


def aggregate(rows, version):
    data = [q[version] for q in rows]
    hi = [max(e["motor_rms"]) for e in data]
    diffs = (
        [v for row in rows for v in row[version]["versus_stock"]["rms_delta"]]
        if version != "stock"
        else []
    )
    summary = dict(
        trials=len(rows),
        steady_windows=sum(len(x["seconds"]) for x in data),
        correct_trials=sum(min(x["seconds"]) > 0 for x in data),
        correct_windows=sum(v > 0 for x in data for v in x["seconds"]),
        min_directed_1s=min(min(x["seconds"]) for x in data),
        median_directed_speed=median(e["mean_directed"] for e in data),
        median_speed_std=median(e["std_directed"] for e in data),
        mean_reverse_fraction=mean(e["reverse_fraction"] for e in data),
        max_segment_retreat=max(
            s["largest_drawdown"] for e in data for s in e["extra"]["segments"]
        ),
        max_tilt_rad=max(e["max_tilt"] for e in data),
        max_rms=max(hi),
        max_peak=max(max(e["motor_peak"]) for e in data),
        median_target_jump=median(e["max_target_jump"] for e in data),
        max_rms_higher=sum(m > max(q["stock"]["motor_rms"]) for m, q in zip(hi, rows)),
        peak_increase=sum(
            max(e["motor_peak"]) > max(q["stock"]["motor_peak"])
            for e, q in zip(data, rows)
        ),
        max_after_stop_drift=max(abs(e["late_drift"][0]) for e in data),
        count_same_motor_over_025=sum(a > 0.25 for a in diffs),
        compared_motors=len(diffs),
        largest_same_motor_increase=max(diffs, default=None),
    )
    return summary


def audit(folder):
    raw = (HERE / "src/reserve.json").read_bytes()
    require(
        sha256(raw).hexdigest()
        == "a143d550ac384c8a15ca6866045b7813645b1aa0850dc9e41e5540dc9a2ad08f",
        "plan changed",
    )
    for line in (HERE / "frozen.sha256").read_text().splitlines():
        expected, file = line.split(None, 1)
        require(
            sha256((HERE / file).read_bytes()).hexdigest() == expected,
            "changed " + file,
        )
    plan = json.loads(raw)
    rows = load(folder, "unseen21")
    expected = []
    for case in plan["test_cases"]:
        code = case[0]
        expected.extend(
            (code, "single", axis, sign)
            for axis in range(3)
            for sign in plan["single_commands"]
        )
        if code in ("r2", "r5", "r7", "r8"):
            expected.extend((code, "delay", 1, s) for s in plan["single_commands"])
        if code in ("r3", "r6"):
            expected.append((code, "reversal", 1, 0.05))
    keys = [(x["condition"], x["kind"], x["axis"], x["target"]) for x in rows]
    require(
        len(rows) == 58 and Counter(keys) == Counter(expected),
        "missing or repeated trial",
    )
    warm = {s[0]: s[-1] for s in plan["test_cases"]}
    for row in rows:
        check_floats(row)
        require(
            row["steps_per_version"] == (warm[row["condition"]] + 800) * 20,
            "wrong length",
        )
        nf = 9 if row["kind"] == "reversal" else 10
        for key in VERSIONS:
            x = row[key]
            require(
                "failed" not in x, f"{row['condition']} {key} failed: {x.get('failed')}"
            )
            require(
                len(x["seconds"]) == nf and min(x["seconds"]) == x["min_second"],
                "wrong duration",
            )
            require(
                math.isclose(
                    mean(x["seconds"]), x["mean_directed"], rel_tol=1e-8, abs_tol=1e-11
                ),
                "speed mismatch",
            )
            require(
                len(x["trace_sha256"]) == 64
                and len(x["extra"]["segments"]) == (3 if nf == 9 else 1),
                "incomplete record",
            )
            for field in ("motor_rms", "motor_peak", "rms_with_stop"):
                require(len(x[field]) == 16 and min(x[field]) >= 0, "invalid " + field)
            for a, b in zip(
                x["motor_rms"], x["extra"]["load_mean_square"], strict=True
            ):
                require(
                    math.isclose(a * a, b, rel_tol=1e-10, abs_tol=1e-12),
                    "mean-square mismatch",
                )
            if key != "stock":
                for a, b, v in zip(
                    x["motor_rms"],
                    row["stock"]["motor_rms"],
                    x["versus_stock"]["rms_delta"],
                    strict=True,
                ):
                    require(
                        math.isclose(a - b, v, rel_tol=1e-10, abs_tol=1e-12),
                        "motor mismatch",
                    )
    results = {}
    for kind, axis, label in [
        ("single", 0, "forward"),
        ("single", 1, "lateral"),
        ("single", 2, "turn"),
        ("delay", 1, "lateral_delay"),
        ("reversal", 1, "lateral_reversal"),
    ]:
        group = [x for x in rows if x["kind"] == kind and x["axis"] == axis]
        results[label] = {v: aggregate(group, v) for v in VERSIONS}
    old = []
    for name, count in [("three", 36), ("corners21", 34), ("extended21", 40)]:
        data = load(folder, name)
        require(len(data) == count, "prior count")
        old.extend(data)
    check_floats(old)
    for record in old:
        for k in REFS:
            require("failed" not in record[k], "prior failed")
            require(len(record[k]["on"]["rms_motor"]) == 16, "missing motor")
    held = [x for x in old[:70] if abs(x["target"]) == 0.05]
    mixed = [x for x in old if "command" in x]
    terrain = [x for x in old if x["trial"] in ("step", "ramp")]
    require(
        (len(held), len(mixed), len(terrain)) == (63, 12, 6), "prior workload changed"
    )
    original = {}
    for v in REFS:
        changes = [
            a - b
            for x in held
            for a, b in zip(
                x[v]["on"]["rms_motor"], x["stock"]["on"]["rms_motor"], strict=True
            )
        ]
        original[v] = dict(
            complete_terrain=sum(x[v]["final"][0] > 1.185 for x in terrain),
            mixed_direction=sum(
                all(
                    u == 0 or u * y > 0
                    for u, y in zip(x["command"], x[v]["steady"]["body"])
                )
                for x in mixed
            ),
            max_rms_higher=sum(
                x[v]["on"]["peak_rms"] > x["stock"]["on"]["peak_rms"] for x in held
            ),
            higher_by_motor=sum(delta > 0.25 for delta in changes),
            more_total=sum(
                x[v]["on"]["sum_tau2"] > x["stock"]["on"]["sum_tau2"] for x in held
            ),
            lateral_std_median=median(
                x[v]["steady"]["std"][1] for x in held if x["axis"] == 1
            ),
        )
    return dict(
        plan_sha=sha256(raw).hexdigest(),
        independent=results,
        previous_cases=original,
        steps_unseen=sum(x["steps_per_version"] for x in rows) * 3,
        steps_previous=sum(x["steps_per_arm"] for x in old) * 3,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    print(json.dumps(audit(root), ensure_ascii=False, indent=2, allow_nan=False))
