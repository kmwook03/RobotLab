import numpy as np

norm = np.linalg.norm


def measure(env):
    s = env.scene
    axis = env.env.controller.approach_axis()
    tilt = np.degrees(np.arccos(np.clip(-axis[2], -1, 1)))
    jaw = s.eef_rotation() @ env.env.controller._closing_local
    face = np.degrees(
        np.arccos(np.clip(np.max(np.abs((s.cube_rotation().T @ jaw)[:2])), 0, 1))
    )
    return np.r_[
        1000 * (env.env.controller.grasp_point() - s.cube_position()), tilt, face
    ]


def path_metrics(path, goal):
    # Split by measured horizontal progress. A premature diagonal lift or descent
    # creates either lateral column error or a height deviation over the traverse.
    p = np.asarray(path)
    xy = p[:, :2]
    travel = goal - xy[0]
    d = norm(travel)
    if d < 20:
        return 100.0, 100.0, 100.0
    progress = (xy - xy[0]) @ travel / d
    ids = np.flatnonzero(progress >= 0.10 * d)
    ends = np.flatnonzero(progress >= 0.90 * d)
    if not len(ids) or not len(ends):
        return 100.0, 100.0, 100.0
    i, j = ids[0], ends[0]
    z = float(np.median(p[i : j + 1, 2]))
    up = np.max(norm(xy[: i + 1] - xy[0], axis=1)[p[: i + 1, 2] < z - 1], initial=0.0)
    flat = np.max(np.abs(p[i : j + 1, 2] - z))
    down = np.max(norm(xy[j:] - xy[-1], axis=1)[p[j:, 2] < z - 1], initial=0.0)
    return float(up), float(flat), float(down)
