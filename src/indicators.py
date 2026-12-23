"""Offline time-series metrics for commands and actuator loads. No learned model."""

import numpy as np


def retreat(v, dt):
    """Distance travelled backwards and the largest loss from the running high."""
    v = np.asarray(v, dtype=float)
    if not (v.ndim == 1 and v.size and dt > 0 and np.isfinite(v).all()):
        raise ValueError("expected a nonempty finite speed vector and positive dt")
    distance = np.concatenate(([0.0], np.cumsum(v) * dt))
    return {
        "reverse_fraction": float(np.mean(v < 0)),
        "largest_drawdown": float((np.maximum.accumulate(distance) - distance).max()),
        "total_reverse": float((-np.minimum(v, 0)).sum() * dt),
    }


def segments(traces, start, axis, dt=0.02, ticks=600):
    """Active directed motion, transition peaks and residual motion on release."""
    end = start + ticks
    motion = traces["motion"]
    cmd = traces["target"][:, axis]
    loads, peak = traces["torque2"], traces["peak"]
    if (
        start < 100
        or len(cmd) < end + 150
        or peak.shape != (len(cmd), 16)
        or loads.shape != peak.shape
    ):
        raise ValueError("incomplete trace")
    if (
        dt != 0.02
        or not np.all(abs(cmd[start:end]) > 0)
        or not np.all(cmd[end : end + 150] == 0)
    ):
        raise ValueError("expected continuous nonzero hold and a released command")
    if not (
        np.isfinite(motion).all()
        and np.isfinite(peak).all()
        and np.isfinite(loads).all()
    ):
        raise ValueError("non-finite source")
    edges = (
        [start]
        + (1 + start + np.flatnonzero(np.diff(np.sign(cmd[start:end])))).tolist()
        + [end]
    )
    segment_stats = []
    for first, last in zip(edges[:-1], edges[1:], strict=True):
        directed = motion[first:last, axis] * np.sign(cmd[first:last])
        segment_stats.append(
            dict(begin_tick=first, end_tick=last, **retreat(directed, dt))
        )
    release = slice(end, end + 150)
    delta = loads[end + 100 : end + 150].mean(axis=0) - loads[start - 100 : start].mean(
        axis=0
    )
    return {
        "segments": segment_stats,
        "peak_by_transition": [peak[i : i + 50].max(axis=0).tolist() for i in edges],
        "load_mean_square": loads[start:end].mean(axis=0).tolist(),
        "stop_signed_body_integral": (motion[release].sum(axis=0) * dt).tolist(),
        "stop_absolute_body_integral": (
            np.abs(motion[release]).sum(axis=0) * dt
        ).tolist(),
        "last_second_load_delta": delta.tolist(),
    }


def paired(a, b, limits):
    """A is the stock control. B is the candidate, paired in the same simulation."""
    x, y = [np.array(z["load_mean_square"]) for z in (a, b)]
    p, q = [np.array(z["peak_by_transition"]) for z in (a, b)]
    limits = np.asarray(limits)
    if (
        limits.shape != (16,)
        or x.shape != (16,)
        or y.shape != (16,)
        or p.shape != q.shape
        or p.ndim != 2
        or p.shape[1] != 16
        or not np.all(np.isfinite(limits) & (limits > 0))
    ):
        raise ValueError("unmatched actuators or missing transitions")
    d = (q - p) / limits[None, :]
    return dict(
        max_load_indices=[int(x.argmax()), int(y.argmax())],
        rms_delta=(np.sqrt(y) - np.sqrt(x)).tolist(),
        max_load_delta_ratio=None if x.max() == 0 else float((y - x).max() / x.max()),
        worst_transition_delta_by_limit=float(d.max()),
        peak_delta_fraction=d.tolist(),
    )
