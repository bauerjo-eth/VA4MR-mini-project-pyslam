"""Score finished runs:  PYTHONPATH=. python depth_slam/evaluate.py --runs "0[67]_mono_*" [--csv file]

Window (version 1) and limit come from lock.json.

ate, rte       m and %; one Sim(3) alignment for the whole run. rte: pieces of 100..800 m, as in KITTI
..._DA3        after the scale drift was removed with predicted depth (depthglue.slam); _causal: past keyframes only;
               _median: version 1, the scale is a running median instead of fuse_scale
..._shuf, _flat  the same with depth of another frame / with one depth per image: controls
rot            rotation error in degrees after 100 frames
ate_true_len   ate if every step had its true length: the part of the error that is not scale
metric_scale   true size / size after the correction; 1 = metres
drift          largest / smallest map scale over blocks of 100 frames
bad20, bad50   % of map observations whose depth is more than 20 / 50 % off the stereo depth (scale of the keyframe removed)
..._kept       the same among the observations below the limit; good20_lost: price of it
auc            how well |log(map depth / predicted depth)| finds them; 0.5 = guessing"""
import argparse, csv, json
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
from depthglue import fuse_scale, local_scale, point_error, rescale, smooth_scale, turn      # pip install -e ../geomatch/depthglue

KITTI = Path("datasets/kitti_odometry/dataset")
DEPTH = Path("depth_slam/depth/depth-anything_DA3METRIC-LARGE")
LOCK = json.loads(Path(__file__).with_name("lock.json").read_text())


def align(x, y):
    """Sim(3) with y ~ s R x + t (Umeyama 1991)."""
    mx, my = x.mean(0), y.mean(0)
    U, D, Vt = np.linalg.svd((y - my).T @ (x - mx) / len(x))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((x - mx) ** 2).sum(1).mean()
    return s, R, my - s * R @ mx


def ate(x, y):
    s, R, t = align(x, y)
    return np.sqrt(((s * x @ R.T + t - y) ** 2).sum(1).mean()), s


def rte(T, G, scale):
    """Mean end point error / length over pieces of 100..800 m that start at every 10th pose."""
    T = T.copy(); T[:, :3, 3] *= scale
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1))]
    errors = []
    for length in range(100, 900, 100):
        for a in range(0, len(T), 10):
            b = np.searchsorted(dist, dist[a] + length)
            if b < len(T):
                E = np.linalg.inv(np.linalg.inv(G[a]) @ G[b]) @ np.linalg.inv(T[a]) @ T[b]
                errors.append(np.linalg.norm(E[:3, 3]) / length)
    return 100 * np.mean(errors) if errors else np.nan


def rotation_error(T, G, n=100):
    """Mean rotation error in degrees between poses n frames apart."""
    E = np.einsum("nji,njk->nik", G[:-n, :3, :3], G[n:, :3, :3]), np.einsum("nji,njk->nik", T[:-n, :3, :3], T[n:, :3, :3])
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", *E) - 1) / 2, -1, 1))).mean() if len(T) > n else np.nan


def stereo_depth(job):
    """Depth from the left-right image pair at given pixels, NaN where the two directions disagree."""
    seq, frame, uv = job
    cv2.setNumThreads(1)
    l, r = (cv2.imread(str(KITTI / "sequences" / seq / f"image_{c}" / f"{frame:06d}.png"), 0) for c in (0, 1))
    sgbm = cv2.StereoSGBM_create(0, 128, 5, P1=200, P2=800, uniquenessRatio=10, speckleWindowSize=100,
                                 speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)      # as in depthglue
    d = sgbm.compute(l, r).astype(np.float32) / 16
    back = sgbm.compute(r[:, ::-1], l[:, ::-1])[:, ::-1].astype(np.float32) / 16
    u, v = np.rint(uv).astype(int).T
    u, v = u.clip(0, l.shape[1] - 1), v.clip(0, l.shape[0] - 1)
    x = d[v, u]
    ok = (x > 1) & (np.abs(back[v, (u - np.rint(x).astype(int)).clip(0)] - x) < 1)
    P = [np.array(line.split()[1:], float).reshape(3, 4) for line in
         (KITTI / "sequences" / seq / "calib.txt").read_text().splitlines()[:2]]
    return np.where(ok, -P[1][0, 3] / np.where(ok, x, 1), np.nan)


def predicted(seq, frame, uv, source="DA3"):
    """Predicted depth in metres for every observation. Controls: shuffled (depth of a frame half a sequence away),
    flat (one value per image)."""
    folder = DEPTH / f"kitti{seq}"
    n = len(list(folder.glob("*.npy")))
    line = (KITTI / "sequences" / seq / "calib.txt").read_text().split("\n")[0].split()
    out = np.full(len(frame), np.nan)
    for f in np.unique(frame).astype(int):
        d = np.load(folder / f"frame_{(f + n // 2) % n if source == 'shuffled' else f:06d}.npy", mmap_mode="r")
        m = frame == f
        u, v = np.rint(uv[m]).astype(int).T
        out[m] = np.median(d[::8, ::8]) if source == "flat" else d[v.clip(0, d.shape[0] - 1), u.clip(0, d.shape[1] - 1)]
    return out * float(line[1]) * 504 / d.shape[1] / 300                  # DA3-METRIC output to metres (its README)


def score(path, pool=None, window=LOCK["window"], limit=LOCK["limit"]):
    seq, check, start = path.stem.rsplit("_", 2)
    d = np.load(path)
    row = dict(seq=seq, check=check, start=int(start), tracked=100 * len(d["ids"]) / int(d["frames"]), s_per_frame=d["times"].mean())
    if len(d["ids"]) < 50:
        return row
    ids, T = d["ids"].astype(int) + int(start), d["poses"]              # pySLAM counts from the first frame of the run
    G = np.tile(np.eye(4), (len(ids), 1, 1))
    G[:, :3] = np.loadtxt(KITTI / f"poses/{seq}.txt").reshape(-1, 3, 4)[ids]
    row["ate"], s = ate(T[:, :3, 3], G[:, :3, 3])
    row["rte"] = rte(T, G, s)
    row["rot"] = rotation_error(T, G)
    step, true = np.diff(T[:, :3, 3], axis=0), np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1)
    step *= (true / np.maximum(np.linalg.norm(step, axis=1), 1e-9))[:, None]
    row["ate_true_len"] = ate(np.vstack([T[:1, :3, 3], T[0, :3, 3] + np.cumsum(step, axis=0)]), G[:, :3, 3])[0]
    p = d["map_points"]
    for source, name in (("DA3", "scaled"), ("shuffled", "shuffled"), ("flat", "flat")):
        z = predicted(seq, p[:, 0], p[:, 1:3], source)
        frames, k = local_scale(p[:, 0], p[:, 3], z)
        if len(k) < 5:
            continue
        turns = turn(ids, T[:, :3, :3], frames)
        T2 = T.copy(); T2[:, :3, 3] = rescale(ids, T[:, :3, 3], frames, fuse_scale(k, turns))
        row[f"ate_{name}"], s2 = ate(T2[:, :3, 3], G[:, :3, 3])
        row[f"rte_{name}"] = rte(T2, G, s2)
        if source == "DA3":
            row["metric_scale"] = s2
            T2[:, :3, 3] = rescale(ids, T[:, :3, 3], frames, fuse_scale(k, turns, causal=True))
            row["ate_causal"] = ate(T2[:, :3, 3], G[:, :3, 3])[0]
            row["ate_median"] = ate(rescale(ids, T[:, :3, 3], frames, smooth_scale(k, window)), G[:, :3, 3])[0]
            blocks = [np.median(k[frames // 100 == b]) for b in np.unique(frames // 100)]
            row["drift"] = max(blocks) / min(blocks)
        row["_" + name] = point_error(p[:, 0], p[:, 3], z, frames, k)
    if pool is not None:
        some = np.isin(p[:, 0], np.unique(p[:, 0])[::4])                   # stereo check on every 4th keyframe
        parts = [np.flatnonzero(some & (p[:, 0] == f)) for f in np.unique(p[some, 0])]
        z = pool.map(stereo_depth, [(seq, int(p[i[0], 0]), p[i, 1:3]) for i in parts], chunksize=4)
        true = np.full(len(p), np.nan)
        for i, x in zip(parts, z):
            true[i] = x
        e = point_error(p[:, 0], p[:, 3], true, *local_scale(p[some, 0], p[some, 3], true[some]))
        ok = np.isfinite(e); row["checked"] = int(ok.sum())
        for share in (20, 50):
            bad = (e > np.log(1 + share / 100))[ok]
            row[f"bad{share}"] = 100 * bad.mean()
            for name in ("scaled", "shuffled", "flat"):
                q = row["_" + name][ok]; order = np.argsort(q); b = bad[order]
                row[f"auc{share}_{name}"] = (b * np.cumsum(~b)).sum() / (b.sum() * (~b).sum())
            keep = row["_scaled"][ok] < limit
            row[f"bad{share}_kept"], row[f"good{share}_lost"] = 100 * bad[keep].mean(), 100 * (~keep)[~bad].mean()
        row["limit_5_percent"] = np.quantile(row["_scaled"][ok][e[ok] <= np.log(1.2)], 0.95)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="depth_slam/results")
    ap.add_argument("--csv")
    ap.add_argument("--runs", default="*", help="e.g. '0[67]_mono_*'")
    ap.add_argument("--no-map", action="store_true", help="skip the slow stereo check of the map points")
    a = ap.parse_args()
    with Pool(8) as pool:
        paths = sorted(Path(a.folder).glob(f"{a.runs}.npz"))
        rows = pool.map(score, paths, chunksize=1) if a.no_map else [score(p, pool) for p in paths]
    keys = ["tracked", "ate", "ate_scaled", "ate_causal", "ate_median", "ate_shuffled", "ate_flat", "ate_true_len", "rot", "rte", "rte_scaled", "metric_scale", "drift",
            "bad20", "bad20_kept", "good20_lost", "auc20_scaled", "auc20_shuffled", "auc20_flat", "bad50", "bad50_kept",
            "auc50_scaled", "auc50_shuffled", "auc50_flat", "limit_5_percent", "checked", "s_per_frame"]
    show = [k for k in keys if any(k in r for r in rows)]
    print(f"{'run':24}" + "".join(f"{k.replace('shuffled', 'shuf').replace('scaled', 'DA3'):>14}" for k in show))
    for r in rows:
        print(f"{r['seq'] + ' ' + r['check'] + ' ' + str(r['start']):24}" + "".join(f"{r.get(k, np.nan):14.2f}" for k in show))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, ["seq", "check", "start"] + keys, extrasaction="ignore"); w.writeheader()
            w.writerows({k: round(float(v), 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
