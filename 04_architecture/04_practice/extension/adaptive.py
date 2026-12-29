"""Вариант с переменным наклоном для удалённых положений."""

from expert import Policy, evaluate, np, pose


def label(point):
    x, y, _z = point
    r = np.hypot(x, y)
    theta = 0.18 + 1.10 * (r - 0.5) + 0.25 * np.logaddexp(0.0, (r - 0.80) * 24.0) / 2.0
    return pose(point, tilt=theta)


def adaptive(box, goal):
    return np.stack(
        [label(p) for p in (box + [0, 0, 0.105], box, box + [0, 0, 0.12], goal)]
    )


if __name__ == "__main__":
    evaluate(Policy(adaptive), range(100, 150), "adaptive_dev", True)
