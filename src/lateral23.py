"""Offline lateral-response model, used only with the headless physics simulator."""

from dataclasses import dataclass
import numpy as np
from alternate import Candidate, FRONT, SIDE, foot
from observe import DT


@dataclass(frozen=True)
class Cycle:
    ticks: int
    hip: float
    knee: float
    bias: float
    height: float
    length: float
    magnitude: float
    shift: float
    skew: float
    roll: float
    cosine: float
    pitch: float
    spread: float
    tilt: float
    smooth: float

    def bases(self, sign):
        table = []
        for tick in range(int(self.ticks)):
            t = tick / self.ticks
            phase = (t + 0.25 * (1 - SIDE * sign)) % 1
            angle = 2 * np.pi * t
            stance = 1 - self.length
            stride = np.array([foot((p + self.shift) % 1.0, stance)[0] for p in phase])
            swing = np.array([foot(p, stance)[1] for p in phase])
            sweep = self.magnitude * self.ticks * DT * stance / 0.348 * stride
            sway = SIDE * (
                self.roll * np.sin(angle) + self.cosine * np.cos(angle)
            ) + sign * self.pitch * np.sin(2 * angle)
            lift = (1 + self.skew * SIDE * sign) * self.height * swing
            table.append(np.stack([sway, lift, sweep]))
        waves = np.stack(table)
        return (1 - self.smooth) * waves + 0.5 * self.smooth * (
            np.roll(waves, 1, axis=0) + np.roll(waves, -1, axis=0)
        )


class Lateral:
    def __init__(self, cycle, base, scaling):
        self.c = cycle
        self.wave = {s: cycle.bases(s) for s in (-1, 1)}
        self.base = base
        self.scaling = scaling

    def reference(self, seconds, velocity, rate):
        _, vy, yaw = velocity
        target, wheels = self.base.reference(seconds, velocity, rate)
        side = 1 if vy >= 0 else -1
        c = self.c
        tick = round(seconds / DT) % int(c.ticks)
        sway, lift, sweep = self.wave[side][tick]
        intercept, gain = self.scaling[0 if side == 1 else 1]
        scale = min(1.10, intercept + gain * abs(vy))
        bend = c.knee + scale * lift + side * SIDE * c.tilt
        target[0::4] = SIDE * c.hip + side * c.bias + scale * sway + sweep * vy
        if yaw:
            # Preserve the opposing front and rear components of a turn. They
            # have to follow the lateral cycle rather than the old foot timing.
            turn_tick = (tick + 2) % int(c.ticks)
            turn_wave = self.wave[side][turn_tick][2]
            target[0::4] += 3.0 * 0.2277 * FRONT * yaw * turn_wave
        target[1::4] = -FRONT * (0.5 * bend + c.spread)
        target[2::4] = FRONT * bend
        return target, wheels


class OfflineTrial(Candidate):
    def __init__(self, params, cycle, scaling):
        super().__init__(params)
        base, lateral, yaw = self.profiles
        self.profiles = base, Lateral(cycle, lateral, scaling), yaw
