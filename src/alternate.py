"""Offline pose-reference experiment for MuJoCo. This is not robot firmware."""

import math
from dataclasses import dataclass

import numpy as np

from observe import DT, WHEELS

SIDE = np.array([1.0, -1.0, 1.0, -1.0])
FRONT = np.array([1.0, 1.0, -1.0, -1.0])


def ease(x):
    t = max(0.0, min(1.0, x))
    return t**3 * (10 + t * (-15 + 6 * t))


def foot(p, f):
    if p < f:
        return p / f - 0.5, 0.0
    u = (p - f) / (1 - f)
    return 0.5 + u * (1 - f) / f - ease(u) / f, math.sin(math.pi * u) ** 2


@dataclass(frozen=True)
class Shape:
    hip: float
    knee: float
    phases: str = "pair"
    period: float = 0.8
    support: float = 0.64
    lift: float = 0.0
    amplitude: float = 0.0
    shift: float = 0.0
    wheel: float = 1.0
    yaw_gain: float = 0.0
    offset: float = 0.0
    spread: float = 0.0
    hip_extra: float = 0.0
    phase_roll: float = 0.0

    def reference(self, seconds, velocity, rate):
        vx, vy, w = velocity
        p = (seconds / self.period) % 1
        delta = SIDE if self.phases == "same" else FRONT
        phases = (p + 0.25 * (1 - delta)) % 1
        carrier = np.array(
            [foot((t + self.shift) % 1.0, self.support)[0] for t in phases]
        )
        lift = np.array([foot(t, self.support)[1] for t in phases])
        target = np.zeros(16)
        stride = (
            (vy + 0.2277 * FRONT * w)
            * self.period
            * self.support
            * self.amplitude
            / 0.348
        )
        knee = self.knee + lift * self.lift
        target[::4] = (
            self.hip * SIDE
            + self.hip_extra
            + stride * carrier
            + SIDE * self.phase_roll * math.sin(2 * math.pi * p)
        )
        target[1::4] = -FRONT * (0.5 * knee + self.spread)
        target[2::4] = FRONT * knee
        # Steering changes the left/right difference only. Multiplying the
        # common translation by a steering gain causes severe overshoot.
        wheels = (-vx + 0.165 * SIDE * w * self.wheel) / 0.081
        wheels += self.offset * w + SIDE * 2 * math.tanh(self.yaw_gain * (w - rate) / 2)
        return target, wheels


class Candidate:
    """All signals are sampled from the in-process physics data only."""

    def __init__(self, profiles):
        self.profiles = tuple(Shape(**d) for d in profiles)
        self.seconds = 0.0
        self.fade = 0.0
        self.rate = 0.0
        self.filtered = np.zeros(3)

    def __call__(self, k, desired, act, data):
        self.rate += (1 - math.exp(-DT / 0.03)) * (data.sensordata[9] - self.rate)
        if k < 150:
            return
        amplitude = float(np.max(np.abs(desired)))
        gate = ease(amplitude / 0.02) * ease((0.155 - amplitude) / 0.075)
        if not self.fade and not gate:
            return
        if not self.fade:
            self.filtered[:] = desired
        self.fade = max(
            0.0,
            min(
                1.0, float(np.clip(gate, self.fade - DT / 0.46, self.fade + DT / 0.46))
            ),
        )
        if self.fade <= 0:
            self.seconds = 0.0
            return
        if gate > 0:
            self.filtered += 0.21 * (desired - self.filtered)
        # Preserve the reference near zero and smoothly saturate the swing
        # excursion at the edge of the low-speed range.
        v = self.filtered.copy()
        for i in [1, 2]:
            if abs(v[i]) > 0.055:
                v[i] = math.copysign(
                    0.055 + 0.009 * math.tanh((abs(v[i]) - 0.055) / 0.009), v[i]
                )
        # Forward motion needs no extra foot cycle. Keep the lateral
        # cycle when moving diagonally instead of averaging it away.
        side = ease(abs(v[1]) / 0.018)
        turn = (1 - side) * ease(abs(v[2]) / 0.018)
        weights = (1 - side - turn, side, turn)
        target = np.zeros(16)
        speed = np.zeros(4)
        for fraction, shape in zip(weights, self.profiles, strict=True):
            if fraction > 0:
                q, w = shape.reference(self.seconds, v, self.rate)
                target += fraction * q
                speed += fraction * w
        ratio = ease(self.fade)
        self.seconds += DT
        act[1] += ratio * (target - act[1])
        act[3, WHEELS] += ratio * (speed - act[3, WHEELS])
