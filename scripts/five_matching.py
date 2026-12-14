"""Full-volume, independently selected T2, ADC, HBV candidates."""

import json

import numpy as np

from scripts.run_five_hypotheses import OUT, logistic, project, rotate


def volumes(cases):
    x, xyz, hashes, depth = [], [], [], []
    for k in cases:
        with np.load(OUT / "volume" / (k + ".npz")) as f:
            x.append(f["t"].transpose(1, 0, 2))
            xyz.append(f["xyz"].transpose(1, 0, 2))
            hashes.append(f["hashes"].tolist())
            depth.append(f["depth"].tolist())
    assert all(len(set(col)) == len(cases) for col in zip(*hashes, strict=True))
    (OUT / "volumes.json").write_text(json.dumps(dict(hashes=hashes, depth=depth)))
    return np.stack(x), np.stack(xyz)


def transport(cost):
    # Unit mass per row/column for barycentric projection onto T2 support.
    kernel = np.exp(-cost / 0.5)
    v = np.ones_like(cost[:, :1, :])
    for step in range(500):
        u = 1 / (kernel @ v.transpose(0, 2, 1))
        v = 1 / (u.transpose(0, 2, 1) @ kernel)
        if step % 10 == 9:
            plan = u * kernel * v
            if np.max(abs(plan.sum(2) - 1)) < 1e-5:
                break
    assert np.max(abs(plan.sum(2) - 1)) < 0.005
    return plan / plan.sum(2, keepdims=True)


def unit(x):
    return x / np.linalg.norm(x, axis=2, keepdims=True).clip(min=1e-10)


def pairs(z, xyz, method, r=None):
    ref = z[:, :, 0]
    views = [ref]
    offsets = []
    for j in (1, 2):
        other = z[:, :, j]
        delta = xyz[:, :, 0, None] - xyz[:, None, :, j]
        mm = np.linalg.norm(delta, axis=-1)
        cost = np.minimum((mm / 20) ** 2, 9)
        if r is not None:
            semantic = 1 - unit(ref @ r[0]) @ unit(other @ r[j]).transpose(0, 2, 1)
            cost = cost + semantic
        if method in ("physical", "semantic"):
            idx = (mm if method == "physical" else semantic).argmin(2)
            v = other[np.arange(len(z))[:, None], idx]
            offsets.append(np.take_along_axis(mm, idx[:, :, None], axis=2)[:, :, 0])
        else:
            plan = transport(cost)
            v = plan @ other
            offsets.append((plan * mm).sum(2))
        views.append(v)
    return np.stack(views, axis=2), np.stack(offsets, axis=2)


def match(x, xyz, n, y):
    K = x.shape[1]
    z = project(x.reshape(-1, 3, 384), np.arange(len(x) * K) < n * K).reshape(len(x), K, 3, 16)

    def score(v):
        a = v.reshape(len(z), K, -1)
        f = np.c_[a.mean(1), a.std(1)]
        return logistic(0.01).fit(f[:n], y).predict_proba(f[n:])[:, 1]

    def fusion(v, r):
        return sum(v[:, :, i] @ r[i] for i in range(3)) / 3

    p = {"raw": score(z), "ensemble": np.mean([score(z[:, :, j]) for j in range(3)], axis=0)}
    for j, s in enumerate(("T2", "ADC", "HBV")):
        p[s] = score(z[:, :, j])
    m = {}
    a, dist = pairs(z, xyz, "physical")
    m["physical"] = dist[n:]
    r = rotate(a[:n])
    p["physical"] = score(fusion(a, r))
    p["physical_raw"] = score(a)
    b, d = pairs(z, xyz, "semantic", r)
    p["semantic"] = score(fusion(b, rotate(b[:n])))
    m["semantic"] = d[n:]
    v, d = pairs(z, xyz, "ot")
    p["ot_raw"] = score(v)
    p["ot_spatial_gpa"] = score(fusion(v, rotate(v[:n])))
    for i in range(3):
        v, d = pairs(z, xyz, "ot", r)
        r = rotate(v[:n])
        p[["ot_gpa", "second", "iterative"][i]] = score(fusion(v, r))
    p["iterative_concat"] = score(v)
    m["iterative"] = d[n:]
    return p, m
