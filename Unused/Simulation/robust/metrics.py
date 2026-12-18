"""Original field perturbations and protocol 2 scoring."""

import numpy as np
from stable_baselines3 import SAC
from pick_place.judge import JudgeSnapshot, PickPlaceJudge
from field_env import Field
from geometry import measure
from cycle17_retry import Attempts, extra, totals

ref = np.array(
    [
        -1.9103305919176417,
        0.022358060747108832,
        4.21699423038057,
        35.1934118367864,
        8.42754044089971,
    ]
)


def seedset(start, n, c=1):
    return [("base" if c == 0 else "comp", c, i) for i in range(start, start + n)]


def judge_tests(env):
    cfg = env.env.judge.cfg
    assert (
        cfg.hold_time == 2
        and cfg.time_limit == 30
        and abs(cfg.goal_half_size - 0.025) < 1e-9
    )

    def replay(late=False, held=False, outside=False, push=False):
        j = PickPlaceJudge(cfg)
        for t, z, pinch, opened in [
            (1, 0.012, True, False),
            (28 + 0.004 * late, 0, held, not held),
            (30 + 0.004 * late, 0, held, not held),
        ]:
            coords = np.array(
                [
                    [a * 0.0125 + 0.013 * outside, b * 0.0125, c * 0.025 + z]
                    for a in [-1, 1]
                    for b in [-1, 1]
                    for c in [0, 1]
                ]
            )
            coords[:, :2] += cfg.goal_center_xy
            coords[:, 2] += cfg.surface_z
            r = j.update(
                JudgeSnapshot(
                    t,
                    coords,
                    np.eye(3),
                    0,
                    pinch and not push,
                    pinch and not push,
                    opened,
                )
            )
        return bool(r.success and t <= 30 + 1e-9)

    assert replay() and not any(
        replay(**{x: True}) for x in ("late", "held", "outside", "push")
    )


def summary(rows):
    ok = [x for x in rows if x["win"]]
    return dict(
        **totals(rows),
        n=len(rows),
        wins=len(ok),
        first=sum(x["first"] for x in rows),
        precise=sum(x["precise"] for x in rows),
        clean=sum(x["clean"] for x in rows),
        center3=sum(x["mm"] <= 3 for x in ok),
        joint=sum(x["strict"] for x in rows),
        valid=sum(x["valid"] for x in ok),
        score=round(float(np.mean([x["reward"] for x in rows])), 4),
        **{
            k: round(float(np.median(t)), 3)
            if (t := [x[k] for x in ok if k == "mm" or x["valid"]])
            else None
            for k in ("mm", "approach", "up", "flat", "down")
        },
    )


def utility(r):
    # Additional criteria never override the pass/fail judge.
    return (
        160 * r["win"]
        + 24 * r["first"]
        + 17 * r["precise"]
        + 10 * r["clean"]
        + 6 * np.exp(-r["push"] / 3)
        + r["win"]
        * (
            32 * np.exp(-0.5 * (r["mm"] / 4) ** 2)
            + 9 * (r["mm"] <= 3)
            + 15 * r["strict"]
            + (
                sum(12 * np.exp(-r[k] / 7) for k in ("approach", "up", "flat", "down"))
                if r["valid"]
                else -20
            )
            - min(8, r["slip"])
            - 0.12 * r["seconds"]
        )
    )


def play(e, m, job, predict=None, trace=False):
    mode, c, s = job
    ob, _ = e.reset(seed=s, options=dict(mode=mode, case=c))
    assert np.isfinite(ob).all()
    if predict is None:
        m.actor.load_state_dict(m.sub_router["experts"][e.route]["actor"], strict=False)
    attempts = Attempts()
    tips = []
    pose = None
    app = 100.0
    peak = 0.0
    tr = []
    cnt = 0
    while True:
        x = ob[:-1]
        a = m.predict(x, deterministic=True)[0] if predict is None else predict(x)
        assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1.00001
        if pose is None:
            tip = e.env.controller.grasp_point() * 1000
            tips.append(tip)
            if a[3] > 0:
                pose = measure(e)
                t = np.array(tips)
                high = np.flatnonzero(t[:, 2] >= tip[2] + 15)
                if len(high):
                    app = float(
                        np.linalg.norm(t[high[-1] :, :2] - tip[:2], axis=1).max()
                    )
        ob, r, end, _, row = e.step(a)
        if trace:
            tr.append((x.copy(), a.copy(), r))
        cnt += 1
        j = e.env._judge_result
        low_tip = high_tip = False
        if not attempts.lift:
            pt = e.env.controller.grasp_point() * 1000
            level = pt[2] - 1000 * e.scene.surface_z
            low_tip = (
                level <= 21
                and np.linalg.norm(pt[:2] - e.scene.cube_position()[:2] * 1000) <= 25
            )
            high_tip = level >= 32
        attempts.step(
            row["seconds"],
            bool(a[3] > 0),
            j.lifted,
            j.grasped,
            j.released,
            e.scene.contacts().cube_robot if attempts.opened else False,
            1000 * j.bottom_height,
            row["mm"],
            low_tip,
            high_tip,
        )
        peak = max(peak, j.hold_time)
        assert cnt < 800 and np.isfinite(ob).all() and np.isfinite(r)
        if end:
            break
    win = bool(row["is_success"] and row["seconds"] <= 30 + 1e-9)
    if win:
        assert (
            j.lifted
            and j.carried
            and j.released
            and j.resting
            and j.in_goal
            and j.hold_time >= 2 - 1e-9
        )
    first = bool(row["first"])
    clean = first and row["push_mm"] <= 2
    precise = bool(
        clean
        and pose is not None
        and np.linalg.norm(pose[:3] - ref[:3]) <= 3
        and abs(pose[3] - ref[3]) <= 5
        and pose[4] <= 10
    )
    u, f, d = [float(row[k + "_mm"]) for k in ("up", "flat", "down")]
    valid = bool(app < 100 and (u, f, d) != (100.0, 100.0, 100.0))
    z = dict(
        seed=s,
        case=c,
        mode=mode,
        initial=e.seed_pose.tolist(),
        kp=e.factor,
        steps=cnt,
        seconds=row["seconds"],
        win=win,
        first=first,
        clean=clean,
        precise=precise,
        approach=app,
        up=u,
        flat=f,
        down=d,
        valid=valid,
        push=float(e.push),
        slip=float(e.slip),
        mm=row["mm"],
        hold=peak,
        reason="late" if row["is_success"] and not win else row["reason"],
        strict=bool(
            win and precise and valid and max(app, u, f, d) <= 3 and row["mm"] <= 3
        ),
    )
    assert attempts.nclose == e.attempts
    z.update(attempts.result(win, first))
    z["reward_v1"] = float(utility(z))
    z["reward"] = z["reward_v1"] + extra(z)
    return (z, tr) if trace else z


def load_model(path):
    m = SAC.load(path, device="cpu")
    m.actor.eval()
    e = Field(m, "A")
    judge_tests(e)
    return m, e
