"""Boundary checks, nominal obstacles, entry ramps and held-out commands."""

from three import pair
from observe import XML, make_model, mj, np, step


def obstacles(height):
    template = mj.MjSpec.from_file(str(XML))
    template.worldbody.add_geom(
        name="test_step",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.085, 1.0, height / 2],
        pos=[1.10, 0.0, height / 2],
    )
    m = template.compile()
    m.opt.timestep = 0.001
    return m


def more():
    m = make_model()
    for name, axis, amount in [
        ("idle", 0, 0.0),
        ("run", 0, 0.4),
        ("rotation", 2, 0.3),
        ("side", 1, 0.35),
        ("scaled-x", 0, 0.075),
        ("scaled-y", 1, 0.025),
        ("scaled-turn", 2, 0.03),
    ]:
        pair(
            m,
            {},
            250,
            step(axis, amount, 250, 400, 150),
            400,
            trial=name,
            axis=axis,
            target=amount,
        )
    for height in [0.01, 0.02, 0.035, 0.05]:
        m = obstacles(height)
        pair(
            m,
            {},
            250,
            step(0, 0.42, 250, 500, 150),
            500,
            trial="step",
            height=height,
            axis=0,
            target=0.42,
        )
    for height in [0.015, 0.035]:
        m = obstacles(height)
        seq = step(0, 0.42, 250, 500, 150)
        seq[250:300, 0] = np.linspace(0.0, 0.42, 50)
        seq[700:750, 0] = np.linspace(0.42, 0.0, 50)
        pair(m, {}, 250, seq, 500, trial="ramp", height=height, axis=0, target=0.42)
    m = make_model()
    for axis in range(3):
        for v in (0.018, 0.036, 0.065, 0.09, 0.115, 0.14, 0.16):
            pair(
                m,
                {},
                240,
                step(axis, v, 240, 400, 150),
                400,
                trial="nearby",
                axis=axis,
                target=v,
            )
    for cmd in (
        [0.03, 0.04, 0.0],
        [0.05, 0.0, 0.05],
        [0.02, 0.02, 0.02],
        [0.04, -0.04, 0.0],
        [-0.05, 0.05, -0.045],
    ):
        seq = step(0, 0.0, 250, 500, 150)
        seq[250:750, :] = cmd
        pair(m, {}, 250, seq, 500, trial="multi", axis=0, target=0.0, command=cmd)
    seq = step(0, 0.0, 250, 600, 150)
    for j, n in enumerate((0.05, -0.05)):
        for axis in range(3):
            idx = 250 + 100 * (3 * j + axis)
            seq[idx : idx + 100, axis] = n
    pair(m, {}, 250, seq, 600, trial="switch", axis=0, target=0.0)


if __name__ == "__main__":
    more()
