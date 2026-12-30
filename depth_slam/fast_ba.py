"""Faster drop-in for optimizer_g2o.local_bundle_adjustment (pinhole): the same g2o problem, built in
one C++ call (fast_ba.cpp). `solve` only computes; `local_bundle_adjustment` also writes the result back."""
import threading
import numpy as np
from pyslam.slam.feature_tracker_shared import FeatureTrackerShared
from pyslam.utilities.geometry import poseRt

try:
    import fast_ba_native
except ImportError:
    fast_ba_native = None


def solve(keyframes, points, keyframes_ref=(), rounds=10):
    ref = set(keyframes_ref or ())
    kfs = [kf for kf in keyframes if not kf.is_bad()] + [kf for kf in keyframes_ref or () if not kf.is_bad()]
    kfs = list(dict.fromkeys(kfs))
    pts = [p for p in points if p is not None and not p.is_bad()]
    index = {kf: i for i, kf in enumerate(kfs)}
    sigma, uv, octave = FeatureTrackerShared.feature_manager.inv_level_sigmas2, [kf.kpsu for kf in kfs], [kf.octaves for kf in kfs]
    right = [kf.kps_ur for kf in kfs]
    owner, edges = [], []
    for i, p in enumerate(pts):
        for kf, k in p.observations():
            j = index.get(kf)
            if j is None or kf.is_bad():
                continue
            x = uv[j][k]
            owner.append((p, kf, k)); edges.append((i, j, x[0], x[1], sigma[octave[j][k]], -1 if right[j] is None else right[j][k]))
    T = [kf.Tcw() for kf in kfs]
    cam = kfs[0].camera
    out = fast_ba_native.adjust(
        np.array([np.r_[t[:3, :3].ravel(), t[:3, 3]] for t in T], float), np.array([kf.kid * 2 for kf in kfs], np.int32),
        np.array([kf.kid == 0 or kf in ref for kf in kfs], np.int32), np.array([p.pt()[:3] for p in pts], float).reshape(-1, 3),
        np.array([p.id * 2 + 1 for p in pts], np.int32), np.array(edges, float).reshape(-1, 6), cam.fx, cam.fy, cam.cx, cam.cy, cam.bf or 0.0, rounds)
    poses, xyz, chi2, front = out
    limit = np.where(np.array(edges, float).reshape(-1, 6)[:, 5] >= 0, 7.815, 5.991)
    return kfs, pts, owner, poses, xyz, chi2, ~np.isfinite(chi2) | (chi2 > limit) | (front == 0)


def local_bundle_adjustment(keyframes, points, keyframes_ref=None, fixed_points=False, verbose=False, rounds=10,
                            abort_flag=None, mp_abort_flag=None, map_lock=None):
    kfs, pts, owner, poses, xyz, chi2, bad = solve(keyframes, points, keyframes_ref, rounds)
    with map_lock or threading.RLock():
        for e in np.flatnonzero(bad):
            p, kf, k = owner[e]
            if kf.get_point_match(k) is not None:
                p.remove_observation(kf, k, map_no_lock=True)
        for kf, x in zip(kfs, poses):
            kf.update_pose(poseRt(x[:9].reshape(3, 3), x[9:]))
            kf.lba_count += 1
        for p, x in zip(pts, xyz):
            p.update_position(x.copy())
            p.update_normal_and_depth(force=True)
    return chi2[~bad].sum() / max((~bad).sum(), 1), bad.sum() / max(len(bad), 1)
