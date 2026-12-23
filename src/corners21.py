"""Keep validation corners separate from the exploratory contact grid."""

from three import pair, setup
from observe import XML, mj, np, step


def checks():
    for label, h, extra, mu, seed, warm in [
        ("load-out", 0.37, 0.68, 0.83, 48306, 200),
        ("grip-out", 2.47, 0.22, 1.22, 60013, 287),
        ("diagonal-out", -2.34, 0.08, 0.73, 52380, 255),
        ("unloaded-out", 1.95, 0.0, 1.05, 20181, 230),
    ]:
        m, o = setup(label, h, extra, mu, seed, warm)
        for k in range(3):
            for v in [0.05, -0.05]:
                pair(
                    m,
                    o,
                    warm,
                    step(k, v, warm, 500, 150),
                    500,
                    trial=label,
                    axis=k,
                    target=v,
                )

    for axis in range(3):
        m = mj.MjModel.from_xml_path(str(XML.with_name("S10_track.xml")))
        # In this case the SDK's track mesh and overlay replace the flat scene.
        m.qpos0[:2] = [0.0, -2.5]
        m.opt.timestep = 0.001
        pair(
            m,
            dict(heading=np.pi / 2),
            250,
            step(axis, 0.05, 250, 500, 150),
            500,
            trial="track",
            axis=axis,
            target=0.05,
        )

    for case, cmd in enumerate(
        (
            (0.025, 0.031, 0.046),
            (-0.06, 0.027, -0.025),
            (0.046, -0.046, 0.02),
            (0.04, 0.07, -0.06),
            (0.05, 0.0, 0.05),
            (0.0, -0.042, 0.05),
            (0.02, 0.02, 0.02),
        )
    ):
        m, options = setup("joint", 0.91, 0.18, 0.90, 29048, 250)
        q = step(0, 0.0, 250, 450, 150)
        q[250:700] = cmd
        pair(
            m,
            options,
            250,
            q,
            450,
            trial="mixed-holdout",
            axis=0,
            target=0.0,
            command=cmd,
        )


if __name__ == "__main__":
    checks()
