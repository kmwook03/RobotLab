"""Continue evolutionary search from a deployed policy, without touching it."""

import json, time, hashlib
import numpy as np
import torch
from metrics import load_model, SAC, play, summary, seedset


def read(path):
    return json.loads(path.read_text())


def put(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


def log(path, obj):
    with path.open("a") as stream:
        print(json.dumps(obj, allow_nan=False), file=stream)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def src(k):
    return policy


def setup(path, output):
    global policy, D, P
    policy = path
    D = P = output
    store.clear()
    torch.set_num_threads(1)


store = {}
N = 90


def config(model):
    return (
        [
            (a["actor"]["pose_bias.bias"].clone(), a["actor"]["speed_limit"].clone())
            for a in model.sub_router["experts"]
        ],
        model.actor.heads.bias.detach().clone(),
        [a["actor"]["jaw_pose.weight"].clone() for a in model.sub_router["experts"]],
        model.actor.router[-1].bias.detach().clone(),
        model.actor.landing_head.weight.detach().clone(),
    )


@torch.no_grad()
def tune(m, original, v):
    # Shared shifts of learned expert weights. No extra commands at inference.
    t = torch.tensor(v, dtype=torch.float32).clamp(-2, 2)
    p = t[:18].reshape(6, 3) * torch.tensor([0.55, 0.55, 0.42])
    delta = torch.zeros(9, 3)
    delta[1:7] = p
    delta[0] = p[0] * 0.65
    for a, (old, lim) in zip(m.sub_router["experts"], original[0]):
        a["actor"]["pose_bias.bias"] = (
            old
            + (
                delta * m.actor.step_to_normalized / torch.tensor([8.0, 8.0, 6.0])
            ).flatten()
        )
        speed = lim.clone()
        speed[1:7, :2] += t[18:24, None] * 0.085
        speed[1:7, 2] += t[24:30] * 0.085
        a["actor"]["speed_limit"] = speed.clamp(0.1, 1.4)
    for a, jaw in zip(m.sub_router["experts"], original[2]):
        w = jaw.clone().view(9, 3, 2)
        w[1:7] += (
            t[42:78].view(6, 3, 2)
            * (0.65 * m.actor.step_to_normalized / torch.tensor([8.0, 8.0, 6.0]))[
                :, None
            ]
        )
        a["actor"]["jaw_pose.weight"] = w.flatten(0, 1)
    m.actor.router[-1].bias.copy_(original[3])
    m.actor.router[-1].bias[1:7] += t[36:42] * 0.42
    m.actor.landing_head.weight.copy_(original[4])
    m.actor.landing_head.weight.view(9, 2, -1)[4:7, :, 1:7] += (
        t[78:90].reshape(2, 6) * 0.18
    )
    m.actor.heads.bias.copy_(original[1])
    m.actor.heads.bias.view(9, 4)[1:7, 3] += t[30:36] * 0.09


def run(arg):
    k, v, j = arg
    if k not in store:
        m, e = load_model(src(k))
        store[k] = (m, e, config(m))
    m, e, c = store[k]
    tune(m, c, v)
    return play(e, m, j)


def export(k, v, f):
    m = SAC.load(src(k), device="cpu")
    tune(m, config(m), v)
    temp = f.with_name("new_" + f.name)
    m.save(temp)
    temp.replace(f)


def testgroup(pool, k, v, jobs):
    return pool.map(run, [(k, v, j) for j in jobs], chunksize=1)


def compare(a, b):
    assert len(a) == len(b)
    assert all(
        (x["seed"], x["case"], x["initial"], x["kp"])
        == (y["seed"], y["case"], y["initial"], y["kp"])
        for x, y in zip(a, b)
    )


def search(pool, k, ix):
    f = D / (k + ".json")
    st = read(f) if f.exists() else dict(gen=0, v=[0.0] * N, sigma=0.17, stale=0)
    g = st["gen"]
    v = np.array(st["v"])
    scale = st["sigma"]
    rng = np.random.default_rng(170080000 + ix * 90000 + g)
    # Alternate first approach, transport, placement, and coupled optimization.
    mask = np.zeros(N)
    phase = (g + ix) % 4
    for i in [[0, 1], [2, 3], [3, 4, 5], range(6)][phase]:
        mask[3 * i : 3 * i + 3] = 1
        mask[[18 + i, 24 + i, 30 + i]] = 1
        if ix in (0, 2):
            mask[36 + i] = 1
        if ix in (1, 2):
            mask[42 + 6 * i : 48 + 6 * i] = 1
    if ix in (1, 2) and phase in (2, 3):
        mask[78:90] = 1
    eps = rng.normal(size=(6, N)) * mask
    axis_focus = phase in (1, 2) and (g // 4 + ix) % 2 == 0
    if axis_focus:
        # Probe broader speed changes for the lift/carry/lower transition.
        # Preserve the same policy parameterization and independent acceptance test.
        eps[:3, 18:30] *= min(9.0, 0.55 / scale)
        eps[3:5, :18] *= min(4.0, 0.24 / scale)
    vs = np.clip(np.vstack([v, v + scale * eps, v - scale * eps]), -2, 2)
    start = 510000000 + g * 100
    jobs = seedset(start, 10) + seedset(start + 10, 2, 2)
    rr = pool.map(run, [(k, t, j) for j in jobs for t in vs], chunksize=1)
    sub = [rr[i :: len(vs)] for i in range(len(vs))]
    for a in sub:
        compare(a, sub[0])

    def score(x):
        if x["win"] and x["valid"]:
            path = sum(np.exp(-x[t] / 8) for t in ["up", "flat", "down"])
            extra = [
                18 * path,
                20 * x["clean"] + 14 * x["precise"] + 18 * np.exp(-x["mm"] / 4),
                10 * path + 18 * np.exp(-x["mm"] / 4),
            ][ix]
        else:
            extra = 0
        if axis_focus:
            bonus = 0.0
            if x["win"] and x["valid"]:
                drift = x["up"] if phase == 1 else x["down"]
                bonus = 42 * np.exp(-drift / 10) + 18 * np.exp(-x["flat"] / 6)
                if phase == 2:
                    bonus += 12 * np.exp(-x["mm"] / 4)
            return x["reward"] + extra + bonus
        return (
            x["reward"]
            + extra
            + [
                14 * x["precise"] + 7 * x["clean"],
                15 * x["win"] * np.exp(-x["flat"] / 5),
                14 * x["win"] * np.exp(-x["mm"] / 4),
                0,
            ][phase]
        )

    scores = np.array([np.mean([score(x) for x in a]) for a in sub])
    grades = np.argsort(np.argsort(scores)) / 12 - 0.5
    grad = (grades[1:7] - grades[7:]) @ eps / 6
    challenger = np.clip(0.65 * vs[scores.argmax()] + 0.35 * (v + scale * grad), -2, 2)
    if scores.max() <= scores[0]:
        challenger = np.clip(v + 0.65 * scale * grad, -2, 2)
    adopted = False
    checked = False
    b = testgroup(pool, k, challenger, seedset(0, 10, 0))
    info = dict(
        model=k,
        axis_focus=axis_focus,
        generation=g,
        phase=phase,
        step_scale=scale,
        train=float(scores.max()),
        basic=summary(b),
    )
    if all(x["win"] for x in b):
        checked = True
        fresh = seedset(540000000 + g * 100, 32) + seedset(540000032 + g * 100, 8, 2)
        rr = pool.map(
            run, [(k, t, j) for j in fresh for t in (v, challenger)], chunksize=1
        )
        old, new = rr[::2], rr[1::2]
        compare(old, new)
        a = summary(old)
        z = summary(new)
        info.update(old=a, new=z)
        # Keep total success and limit regression in each objective.
        adopted = (
            z["one_pass"] >= a["one_pass"]
            and z["wins"] >= a["wins"]
            and z["first"] >= a["first"] - 1
            and z["precise"] >= a["precise"] - 1
            and z["center3"] >= a["center3"] - 2
            and z["score"] > a["score"] + 0.35
        )
        if adopted and ix == 1:
            adopted = z["clean"] >= a["clean"] and z["center3"] >= a["center3"]
        if adopted:
            ref_basic = summary(testgroup(pool, k, v, seedset(0, 10, 0)))
            info["previous_basic"] = ref_basic
            adopted = info["basic"]["one_pass"] >= ref_basic["one_pass"]
        if adopted:
            v = challenger
            save = P / k
            save.mkdir(exist_ok=True)
            name = save / f"g{g:05d}.zip"
            export(k, v, name)
            m, e = load_model(name)
            assert [play(e, m, ("base", 0, i)) for i in (0, 1)] == b[:2]
            e.close()
            put(
                name.with_suffix(".json"),
                dict(
                    basic=b,
                    control=old,
                    candidate=new,
                    weights=v.tolist(),
                    sha=digest(name),
                ),
            )
            info["file"] = name.name
    # Preserve promising clean basic runs separately, without promoting rejected models.
    if not adopted and checked and info["basic"]["one_pass"] == 10 and z["wins"] >= 34:
        reserve = P / "reserve"
        reserve.mkdir(exist_ok=True)
        out = reserve / f"{k}_{g:05d}.zip"
        export(k, challenger, out)
        put(
            out.with_suffix(".json"),
            dict(
                basic=b,
                candidate=new,
                control=old,
                sha=digest(out),
                weights=challenger.tolist(),
                adopt=False,
            ),
        )
        info["reserve"] = out.name
    stale = 0 if adopted else st["stale"] + 1
    scale = max(
        0.055, min(0.68, scale * (1.06 if adopted else (0.94 if checked else 0.84)))
    )
    if stale and stale % 12 == 0:
        scale = 0.28
    put(f, dict(gen=g + 1, v=v.tolist(), sigma=scale, stale=stale))
    info["adopt"] = bool(adopted)
    log(P / "search.jsonl", info)
    print(
        time.ctime(),
        k,
        g,
        "basic",
        info["basic"]["wins"],
        "one_pass",
        info["basic"]["one_pass"],
        "adopt",
        adopted,
        "sigma",
        round(scale, 3),
        flush=True,
    )
