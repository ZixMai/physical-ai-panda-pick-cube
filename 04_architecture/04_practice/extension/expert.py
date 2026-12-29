"""MuJoCo используется для генерации демонстраций обратной кинематики."""

from scene import evaluate, m, mj, np, site, torch

d = mj.MjData(m)
J = np.zeros((6, m.nv))


def pose(xyz, tilt=0.46, verbose=False):
    c, s = np.cos(tilt), np.sin(tilt)
    target = np.array([[c, 0, s], [0, -1, 0], [s, 0, -c]])
    mj.mj_resetDataKeyframe(m, d, 0)
    d.qpos[6] = 0.7854
    for _ in range(25):
        mj.mj_forward(m, d)
        R = d.site_xmat[site].reshape(3, 3)
        delta = np.concatenate(
            (xyz - d.site_xpos[site], np.cross(R.T, target.T).sum(0) * 0.5)
        )
        if np.linalg.norm(delta) < 0.00001:
            break
        mj.mj_jacSite(m, d, J[:3], J[3:], site)
        A = J[:, :7]
        change = A.T @ np.linalg.solve(A @ A.T + 0.0005 * np.eye(6), delta)
        d.qpos[:7] = np.clip(
            d.qpos[:7] + change / max(1, np.max(abs(change)) / 0.4),
            *m.actuator_ctrlrange[:7].T,
        )
    ctrl = d.qpos[:7] + d.qfrc_bias[:7] / m.actuator_gainprm[:7, 0]
    if verbose:
        print(
            "q",
            ctrl.round(3),
            "reached",
            d.site_xpos[site].round(4),
            "err",
            np.linalg.norm(delta).round(5),
            R.round(2),
        )
    return ctrl.copy()


def plan(box, goal):
    return np.array(
        [
            pose(box + [0, 0, 0.105]),
            pose(box),
            pose(box + [0, 0, 0.12]),
            pose(goal + [0, 0, 0.012]),
        ]
    )


class Policy:
    def __init__(self, planner=plan):
        self.planner = planner
        self.restart()

    def restart(self):
        self.t = 0
        self.init = m.keyframe("home").ctrl.copy()[:7]

    def __call__(self, obs):
        x = obs["state"].numpy().flatten()
        t = self.t
        if t == 1:
            self.path = self.planner(x[9:12].astype(float), x[9:12] + x[49:52])
        q = x[:8] + x[-8:]
        if t == 0:
            ctrl = self.init
        else:
            a, b, c, e = self.path
            ctrl = self.init + (a - self.init) * min(1.0, t / 39.0)
            for t0, t1, lo, hi in [(45, 57, a, b), (76, 95, b, c), (95, 132, c, e)]:
                if t >= t0:
                    u = min(1.0, (t - t0) / (t1 - t0))
                    ctrl = lo + (hi - lo) * u * u * (3 - 2 * u)
        self.t += 1
        return torch.tensor(
            np.r_[(ctrl - q[:7]) / 0.04, 1.0 if t < 65 else -1.0], dtype=torch.float32
        ).clip(-1, 1)


if __name__ == "__main__":
    for x in [0.5, 0.7, 0.8, 0.9]:
        for z in [0.03, 0.41]:
            pose([x, 0.15, z], verbose=True)
    evaluate(Policy(), range(100, 110), "pilot", True)
