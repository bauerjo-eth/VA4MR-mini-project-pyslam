"""Every bundle adjustment of a short run is solved twice: fast_ba against pySLAM's own.
    PYTHONPATH=. python depth_slam/test_fast_ba.py [--input depth]"""
import sys
sys.argv = ["run.py", "06", "--max-frames", "80", "--slow-ba", "--out", "/tmp/fast_ba_test"] + sys.argv[1:]
import numpy as np, run
from run import fast_ba, optimizer_g2o
original, worst = optimizer_g2o.local_bundle_adjustment, []


def both(keyframes, points, keyframes_ref=None, *args, **kw):
    kfs, pts, owner, poses, xyz, chi2, bad = fast_ba.solve(keyframes, points, keyframes_ref)
    err, share = original(keyframes, points, keyframes_ref, *args, **kw)
    T = np.array([np.r_[kf.Tcw()[:3, :3].ravel(), kf.Tcw()[:3, 3]] for kf in kfs])
    X = np.array([p.pt()[:3] for p in pts])
    worst.append((np.abs(T - poses).max(), np.median(np.linalg.norm(X - xyz, axis=1)), abs(bad.mean() - share), abs(chi2[~bad].mean() - err)))
    return err, share


optimizer_g2o.local_bundle_adjustment = both
exit_, run.os._exit = run.os._exit, lambda code: None
run.main()
w = np.array(worst)
print(f"{len(w)} adjustments; largest difference: pose {w[:, 0].max():.1e}, median point {w[:, 1].max():.1e}, "
      f"share of outliers {w[:, 2].max():.1e}, chi2 {w[:, 3].max():.1e}", file=sys.stderr, flush=True)
exit_(int(w[:, 0].max() > 1e-4))
