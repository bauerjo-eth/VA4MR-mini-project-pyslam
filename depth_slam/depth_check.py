"""Ablation: check every NEW map point against the depth a network predicts for the same pixel, inside the mapping.
Rejecting here starves the tracking (see README); the final method checks the finished map instead.

pySLAM triangulates a point from two keyframes and keeps it if it reprojects well. A match that slid along
the epipolar line reprojects perfectly and still gets the wrong depth. The predicted depth can see that:

    error  = | log(triangulated depth / (k * predicted depth)) |        larger of the two keyframes
    k      = median(map depth / predicted depth) of the points the keyframe already tracks
    score  = error / sqrt(SIGMA_DEPTH^2 + SIGMA_PX^2 / disparity^2)

k is needed because a monocular map has no metric scale. The second term is the uncertainty of the
triangulation itself: far points with little parallax may disagree more."""
from pathlib import Path
import numpy as np

SIGMA_DEPTH, SIGMA_PX = 0.10, 1.0                # 10 % depth error of the network, 1 px keypoint error
MIN_POINTS = 20                                  # fewer tracked points: k is unknown, keep everything

# mode: (which depth, reject?). log = only record the scores
MODES = {"log": ("own", False), "da3": ("own", True), "shuffled": ("other", True)}


class DepthCheck:
    def __init__(self, folder, mode, threshold):
        self.source, self.reject = MODES[mode]
        self.threshold = threshold
        self.files = sorted(Path(folder).glob("*.npy"))
        self.last = None
        self.rows = []                           # frame 1, frame 2, u1, v1, u2, v2, z1, z2, score, passed the check,
                                                 # entered the map (it also has to pass pySLAM's own checks)

    def predicted(self, kf, uv):
        i = kf.img_id if self.source == "own" else (kf.img_id + len(self.files) // 2) % len(self.files)
        depth = np.load(self.files[i], mmap_mode="r")
        u, v = np.rint(uv).astype(int).T
        return np.array(depth[v.clip(0, depth.shape[0] - 1), u.clip(0, depth.shape[1] - 1)])

    def scale(self, kf):
        """k of one keyframe, or None."""
        tracked = [(i, p.pt()) for i, p in enumerate(kf.get_points()) if p is not None and not p.is_bad()]
        if len(tracked) < MIN_POINTS:
            return None
        i, xyz = np.array([t[0] for t in tracked]), np.array([t[1] for t in tracked])
        ratio = in_camera(kf, xyz)[:, 2] / self.predicted(kf, kf.kps[i])
        return np.median(ratio[ratio > 0]) if (ratio > 0).sum() >= MIN_POINTS else None

    def __call__(self, kf1, kf2, xyz, i1, i2):
        """True for every point that may enter the map."""
        self.finish_last()
        k1, k2 = self.scale(kf1), self.scale(kf2)
        if k1 is None or k2 is None:
            return np.ones(len(xyz), bool)
        x1, x2 = in_camera(kf1, xyz), in_camera(kf2, xyz)
        uv1, uv2 = kf1.kps[i1], kf2.kps[i2]
        with np.errstate(all="ignore"):
            error = np.maximum(np.abs(np.log(x1[:, 2] / (k1 * self.predicted(kf1, uv1)))),
                               np.abs(np.log(x2[:, 2] / (k2 * self.predicted(kf2, uv2)))))
            rays1, rays2 = xyz - kf1.Ow(), xyz - kf2.Ow()
            sin = np.linalg.norm(np.cross(rays1, rays2), axis=1) / np.linalg.norm(rays1, axis=1) / np.linalg.norm(rays2, axis=1)
            score = np.nan_to_num(error / np.hypot(SIGMA_DEPTH, SIGMA_PX / (kf1.camera.fx * sin)), nan=1e3, posinf=1e3)
        good = score < self.threshold if self.reject else np.ones(len(xyz), bool)
        self.rows.append(np.column_stack([np.full(len(xyz), kf1.img_id), np.full(len(xyz), kf2.img_id), uv1, uv2,
                                          x1[:, 2], x2[:, 2], score, good, np.zeros(len(xyz))]))
        self.last = kf1, i1
        return good

    def finish_last(self):
        if self.last:
            kf, idx = self.last
            self.rows[-1][:, 10] = [kf.get_point_match(i) is not None for i in idx]
            self.last = None


def in_camera(kf, xyz):
    T = kf.Tcw()
    return xyz @ T[:3, :3].T + T[:3, 3]
