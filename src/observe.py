"""Run a fixed, offline MuJoCo loop. No ROS or physical robot drivers."""

import ctypes as c
import math
import os
from pathlib import Path

if not (
    Path("/.dockerenv").is_file()
    and os.environ.get("MUJOCO_GL") == "disable"
    and len(Path("/proc/net/route").read_text().splitlines()) == 1
    and not Path("/dev/input").exists()
    and not list(Path("/dev").glob("ttyUSB*"))
):
    raise RuntimeError("Run inside the offline simulator only")
import mujoco as mj
import numpy as np

XML = Path("/lab/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10.xml")
P0 = np.array(
    [
        0.05,
        -0.35,
        0.65,
        0.0,
        -0.05,
        -0.35,
        0.65,
        0.0,
        0.05,
        0.35,
        -0.65,
        0.0,
        -0.05,
        0.35,
        -0.65,
        0.0,
    ]
)
WHEELS = np.array([3, 7, 11, 15])
LEGS = np.setdiff1d(np.arange(16), WHEELS)
DS = 0.001
STEP = 20
DT = STEP * DS
lib = c.CDLL("/lab/reference.so")
ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
lib.evaluate.argtypes = [ptr] * 5
lib.evaluate.restype = c.c_int
lib.fresh.argtypes = []
lib.fresh.restype = c.c_int


def yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def make_model():
    model = mj.MjModel.from_xml_path(str(XML))
    assert (model.nq, model.nv, model.nu, model.nsensordata) == (23, 22, 16, 10)
    assert np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 17))
    model.opt.timestep = DS
    return model


def rotated(theta, dx, dy):
    cs, sn = math.cos(theta), math.sin(theta)
    return cs * dx + sn * dy, -sn * dx + cs * dy


def delta_angle(after, before):
    return (after - before + math.pi) % (2 * math.pi) - math.pi


def start(model, heading=0.0, pose_delta=None):
    # The track adds a floating object after the robot. Only the 16
    # actuator joints belong to the robot state and reference frame.
    if (
        model.nu != 16
        or model.nsensordata != 10
        or not np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 17))
        or not np.array_equal(model.jnt_qposadr[1:17], np.arange(7, 23))
        or not np.array_equal(model.jnt_dofadr[1:17], np.arange(6, 22))
    ):
        raise RuntimeError("unexpected robot joint layout")
    data = mj.MjData(model)
    data.qpos[2] = 0.428
    data.qpos[3:7] = [math.cos(heading * 0.5), 0, 0, math.sin(heading * 0.5)]
    data.qpos[7:23] = P0
    if pose_delta is not None:
        data.qpos[7:23] += pose_delta
    mj.mj_forward(model, data)
    if lib.fresh():
        raise RuntimeError("ONNX init failed")
    return data


def run(
    model,
    values,
    *,
    transform=None,
    heading=0.0,
    pose_delta=None,
    record=False,
    mix=None,
):
    data = start(model, heading, pose_delta)
    n = len(values)
    motion = np.zeros((n, 3))
    command = np.copy(values)
    orientation = np.zeros((n, 4))
    pos = np.zeros((n, 3))
    energy = np.zeros((n, 16))
    peak = np.zeros((n, 16))
    action = np.empty((5, 16))
    actual = np.empty((n, 5, 16)) if record else None
    raw = np.empty((n, 16))
    angles = np.empty((n, 16))
    for k, requested in enumerate(values):
        before = data.qpos[:3].copy()
        pre_yaw = yaw(data.qpos[3:7])
        if transform is not None:
            command[k] = transform(k, requested, data)
        if not np.isfinite(command[k]).all():
            raise RuntimeError("invalid simulation input")
        if lib.evaluate(command[k], data.qpos, data.qvel, data.sensordata, action):
            raise RuntimeError("invalid policy response")
        if mix is not None:
            mix(k, requested, action, data)
            if not np.isfinite(action).all():
                raise RuntimeError("bad simulated target")
        if record:
            actual[k] = action
        kp, q, kd, dq, tau = action
        offset = kp * q + kd * dq + tau
        for _ in range(STEP):
            data.ctrl[:] = offset - kp * data.qpos[7:23] - kd * data.qvel[6:22]
            mj.mj_step(model, data)
            force = data.actuator_force
            energy[k] += force * force
            np.maximum(peak[k], np.abs(force), out=peak[k])
        energy[k] /= STEP
        dx, dy, _ = data.qpos[:3] - before
        dyaw = delta_angle(yaw(data.qpos[3:7]), pre_yaw)
        motion[k, :2] = rotated(pre_yaw + dyaw / 2, dx / DT, dy / DT)
        motion[k, 2] = dyaw / DT
        pos[k] = data.qpos[:3]
        orientation[k] = data.qpos[3:7]
        raw[k] = data.qvel[6:22]
        angles[k] = data.qpos[7:23]
        if (
            not 0.25 < data.qpos[2] < 0.68
            or (data.qpos[4] ** 2 + data.qpos[5] ** 2) > 0.0155
            or abs(dyaw) > 0.25
            or not np.all(np.isfinite(raw[k]))
        ):
            raise RuntimeError(f"unstable simulated state at tick {k}")
    return dict(
        motion=motion,
        xyz=pos,
        quat=orientation,
        torque2=energy,
        peak=peak,
        command=command,
        target=values,
        angle=angles,
        speed=raw,
        action=actual,
    )


def summarize(result, lo, hi):
    x = slice(lo, hi)
    motion = result["motion"][x]
    second = (
        motion.reshape(-1, 50, 3).mean(axis=1) if len(motion) % 50 == 0 else np.empty(0)
    )
    q = result["quat"][x]
    tilt = 2 * np.arcsin(np.minimum(1, np.linalg.norm(q[:, 1:3], axis=1)))
    tau = result["torque2"][x]
    return {
        "body": motion.mean(axis=0).tolist(),
        "std": motion.std(axis=0).tolist(),
        "per_second": second.tolist(),
        "z": float(result["xyz"][x, 2].mean()),
        "z_std": float(result["xyz"][x, 2].std()),
        "max_tilt": float(tilt.max()),
        "rms_motor": np.sqrt(tau.mean(axis=0)).tolist(),
        "sum_tau2": float(tau.sum(axis=1).mean()),
        "max_tau": float(result["peak"][x].max()),
        "wheel_mean": result["speed"][x][:, WHEELS].mean(axis=0).tolist(),
        "rms_speed": float(np.sqrt(np.mean(result["speed"][x][:, LEGS] ** 2))),
    }


def step(axis, amount, warm=250, length=400, stop=150):
    v = np.zeros((warm + length + stop, 3))
    v[warm : warm + length, axis] = amount
    return v
