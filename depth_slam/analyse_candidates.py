"""Of the points pySLAM adds to the map, which are wrong, and does the depth score find them?
    PYTHONPATH=. python depth_slam/analyse_candidates.py depth_slam/results/06_log_0.npz ...
Wrong: depth more than 20 % off the stereo depth, relative to the median of the keyframe."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from evaluate import stereo_depth


def graded(path, pool, step=2):
    """score and wrong? of every point that entered the map and has stereo depth"""
    seq = Path(path).stem.split("_")[0]
    c = np.load(path)["candidates"]
    c = c[c[:, 10] == 1]
    frames = np.unique(c[:, 0]).astype(int)[::step]
    parts = [c[c[:, 0] == f] for f in frames]
    out = []
    for p, z in zip(parts, pool.map(stereo_depth, [(seq, f, p[:, 2:4]) for f, p in zip(frames, parts)], chunksize=4)):
        r = np.log(p[:, 6] / z); ok = np.isfinite(r)
        if ok.sum() >= 20:
            e = np.abs(r[ok] - np.median(r[ok]))
            out.append(np.column_stack([p[ok, 8], e, z[ok]]))
    return np.concatenate(out)


if __name__ == "__main__":
    with Pool(8) as pool:
        for path in sys.argv[1:]:
            s, e, z = graded(path, pool).T
            print(f"\n{Path(path).stem}: {len(s)} points checked, median depth error {100 * np.median(e):.1f} %")
            for limit in (0.2, 0.5):
                bad = e > np.log(1 + limit)
                order = np.argsort(s); b = bad[order]
                auc = (b * np.cumsum(~b)).sum() / (b.sum() * (~b).sum())
                print(f"  > {limit:.0%} off: {bad.mean():.1%} of the points, AUC {auc:.3f}")
                for t in (1, 1.5, 2, 3, 4):
                    k = s < t
                    print(f"     score < {t}: keeps {k[~bad].mean():.0%} of the good, removes {(~k)[bad].mean():.0%} of the bad, bad share left {bad[k].mean():.1%}")
