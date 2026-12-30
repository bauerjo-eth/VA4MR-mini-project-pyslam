"""Trajectories and map scale of finished runs:  PYTHONPATH=. python depth_slam/figures.py 09_mono_0 10_mono_0 --out slam.pdf"""
import argparse
from pathlib import Path
import matplotlib, numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from depthglue import fuse_scale, local_scale, rescale, turn
from evaluate import KITTI, align, ate, predicted

INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"             # as in geomatch/depthglue
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": INK,
                     "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "axes.grid": True, "grid.color": "#ececec",
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.4})
ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()

fig, axes = plt.subplots(2, len(a.runs), figsize=(6.3, 3.5), height_ratios=[2.2, 1], squeeze=False)
for (top, low), name in zip(axes.T, a.runs):
    seq = name[:2]
    d = np.load(f"depth_slam/results/{name}.npz")
    ids, T, p = d["ids"].astype(int) + int(name.rsplit("_")[-1]), d["poses"], d["map_points"]
    x = T[:, :3, 3]
    g = np.loadtxt(KITTI / f"poses/{seq}.txt").reshape(-1, 3, 4)[ids, :, 3]
    frames, raw = local_scale(p[:, 0], p[:, 3], predicted(seq, p[:, 0], p[:, 1:3]))
    k = fuse_scale(raw, turn(ids, T[:, :3, :3], frames))
    top.plot(g[:, 0], g[:, 2], color=GREY, lw=2.6, alpha=0.5, label="ground truth")
    for y, c, label in ((x, ORANGE, "pySLAM"), (rescale(ids, x, frames, k), BLUE, "pySLAM + predicted depth")):
        s, R, t = align(y, g)
        y2 = s * y @ R.T + t
        top.plot(y2[:, 0], y2[:, 2], color=c, label=label)
        print(name, label, f"ATE {ate(y, g)[0]:.2f} m")
    top.set_aspect("equal", "datalim"); top.set_title(f"KITTI {seq}", fontsize=8, color=INK); top.set_xlabel("x (m)")
    w = 50                                                                      # true scale: length of 50 frames in the map / in metres
    length = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(y, axis=0), axis=1))] for y in (x, g)]
    true = (length[0][w:] - length[0][:-w]) / np.maximum(length[1][w:] - length[1][:-w], 1e-6)
    moving = length[1][w:] - length[1][:-w] > 5
    low.plot(ids[w // 2:w // 2 + len(true)][moving], (true / np.median(true[moving]))[moving], color=GREY, lw=2.6, alpha=0.5, label="ground truth")
    low.plot(frames, raw / np.median(k), color=BLUE, lw=0.5, alpha=0.45)
    low.plot(frames, k / np.median(k), color=BLUE)
    low.set_xlabel("frame"); low.set_xlim(0, ids[-1])
axes[0, 0].set_ylabel("z (m)"); axes[1, 0].set_ylabel("map scale (relative)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.53, -0.05))
fig.tight_layout(pad=0.4)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, bbox_inches="tight", dpi=200)
