"""One monocular pySLAM run on a KITTI sequence, without viewer or loop closing.

    PYSLAM_USE_CPP=false PYTHONPATH=. python depth_slam/run.py 06 --check da3 --start 0

Mapping runs in the tracking thread, so a result does not depend on how busy the computer is.
Writes <out>/<seq>_<name>_<start>.npz: poses (camera to world), ids (frames since --start), the final map points,
one row per new point that was tested, frame times, number of frames without a pose."""
import argparse, os, resource, sys, time
from pathlib import Path
from types import SimpleNamespace

os.environ["PYSLAM_USE_CPP"] = "false"           # the check lives in the Python core
import cv2, numpy as np, yaml

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--input", default="mono", choices=["mono", "depth", "flat", "shuffled", "stereo"],
                help="mono: images only. depth: predicted depth as virtual right image. flat/shuffled: controls")
ap.add_argument("--baseline", type=float, default=0.54, help="m, virtual baseline: the smaller, the less the depth counts")
ap.add_argument("--check", default="off", help="see depth_check.py")
ap.add_argument("--threshold", type=float, default=2.0)
ap.add_argument("--name", help="name of the run in the result file")
ap.add_argument("--start", type=int, default=0, help="first frame; pySLAM is deterministic here, so repeats start later")
ap.add_argument("--max-frames", type=int, default=0)
ap.add_argument("--slow-ba", action="store_true", help="pySLAM's own bundle adjustment even if fast_ba is built")
ap.add_argument("--kf-gap", type=int, default=1, help="min. frames between keyframes")
ap.add_argument("--features", default="ORB2")
ap.add_argument("--num-features", type=int, default=2000)
ap.add_argument("--kitti", default="datasets/kitti_odometry/dataset")
ap.add_argument("--depth", default="depth_slam/depth")
ap.add_argument("--out", default="depth_slam/results")
a = ap.parse_args()

import pyslam.config                             # noqa: F401  (sets the library paths)
from pyslam.config_parameters import Parameters
Parameters.kLocalMappingOnSeparateThread = False
Parameters.kUseLoopClosing = False
Parameters.kUseParallelProcessLBA = False
Parameters.kDoVolumetricIntegration = False
Parameters.kDoSparseSemanticMappingAndSegmentation = False
DA3 = "depth-anything_DA3METRIC-LARGE"
from pyslam.io.dataset_types import SensorType
from pyslam.local_features.feature_tracker_configs import FeatureTrackerConfigs
from pyslam.slam import Slam, camera_from_config
from pyslam.slam.slam_commons import SlamState
from pyslam.slam import optimizer_g2o
from depth_check import DepthCheck, in_camera
import fast_ba


def settings(seq):
    s = int(seq)
    name = "KITTI00-02" if s <= 2 else "KITTI03" if s == 3 else "KITTI04-12"
    return yaml.safe_load(Path(f"settings/{name}.yaml").read_text())


def map_points(slam):
    """What the final map says: frame, u, v, depth for every point of every keyframe."""
    rows = []
    for kf in slam.map.get_keyframes():
        seen = [(i, p.pt()) for i, p in enumerate(kf.get_points()) if p is not None and not p.is_bad()]
        if seen:
            i, xyz = np.array([s[0] for s in seen]), np.array([s[1] for s in seen])
            rows.append(np.column_stack([np.full(len(i), kf.img_id), kf.kps[i], in_camera(kf, xyz)[:, 2]]))
    return np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, 4), np.float32)


def focal_scale(camera):
    """DA3-METRIC output to metres: focal length at the network's 504 px input / 300 (its README)."""
    return (camera.fx + camera.fy) / 2 * 504 / max(camera.width, camera.height) / 300


def main():
    cv2.setNumThreads(2); cv2.setRNGSeed(0); np.random.seed(0)
    images = sorted((Path(a.kitti) / "sequences" / a.seq / "image_0").glob("*.png"))
    images = list(enumerate(images))[a.start:]
    images = images[:a.max_frames or None]
    tracker = FeatureTrackerConfigs.get_config_from_name(a.features)
    tracker["num_features"] = a.num_features
    if a.features == "ORB2":
        tracker["deterministic"] = True
    sensor = {"mono": SensorType.MONOCULAR, "stereo": SensorType.STEREO}.get(a.input, SensorType.RGBD)
    conf = settings(a.seq)
    conf["Camera.height"], conf["Camera.width"] = cv2.imread(str(images[0][1]), 0).shape      # KITTI03.yaml is one pixel off
    if sensor == SensorType.RGBD:
        conf["Camera.bf"] = a.baseline * conf["Camera.fx"]
        conf["ThDepth"] = conf["ThDepth"] * 0.54 / a.baseline          # points up to 21.5 m may come from depth alone
    camera = camera_from_config(SimpleNamespace(cam_settings=conf, sensor_type=sensor, DistCoef=np.zeros(5)))
    depth_files = sorted((Path(a.depth) / DA3 / f"kitti{a.seq}").glob("*.npy"))
    if fast_ba.fast_ba_native and not a.slow_ba:
        optimizer_g2o.local_bundle_adjustment = fast_ba.local_bundle_adjustment
    slam = Slam(camera, tracker, None, None, sensor, headless=True)
    slam.tracking.min_frames_between_kfs = a.kf_gap       # mapping is never busy here, so every frame would become one
    check = None
    if a.check != "off":
        check = DepthCheck(Path(a.depth) / DA3 / f"kitti{a.seq}", a.check, a.threshold)
        slam.local_mapping.new_point_check = check
    times, lost, recent = [], 0, []
    for n, (i, path) in enumerate(images):
        img, right, depth = cv2.imread(str(path)), None, None
        if a.input == "stereo":
            right = cv2.imread(str(path).replace("image_0", "image_1"))
        elif a.input != "mono":
            j = i if a.input != "shuffled" else (i + len(depth_files) // 2) % len(depth_files)
            depth = np.load(depth_files[j]) * focal_scale(camera)
            if a.input == "flat":
                depth[:] = np.median(depth)
        t = time.perf_counter()
        slam.track(img, right, depth, i, i * 0.1)
        times.append(time.perf_counter() - t)
        # Free what old frames hold: several MB of images each and, with depth, ~1000 temporary points per frame.
        recent.append(slam.tracking.f_cur)
        if len(recent) > 30:
            f = recent.pop(0)
            f.img = f.img_right = f.depth_img = None
            f.points = np.full(len(f.points), None) if f.points is not None else None
        for kf in list(slam.map.get_last_keyframes(60))[:-30] if n % 10 == 0 else []:
            kf.img = kf.img_right = kf.depth_img = None
        lost += slam.tracking.state != SlamState.OK
        if n % 100 == 0:
            print(f"### {a.seq} {a.input} {a.check} {a.start}: frame {n}, {np.mean(times[-100:]):.2f} s/frame, "
                  f"{slam.map.num_points()} points, {slam.map.num_keyframes()} keyframes, "
                  f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == 'darwin' else 2**20):.1f} GB", file=sys.stderr, flush=True)
    if check:
        check.finish_last()
    poses, _, ids = slam.get_final_trajectory()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out) / f"{a.seq}_{a.name or (a.input if a.input != 'mono' else a.check)}_{a.start}.npz", poses=np.array(poses), ids=np.array(ids),
                        times=np.array(times), lost=lost, frames=len(images), map_points=map_points(slam),
                        candidates=np.concatenate(check.rows).astype(np.float32) if check and check.rows else np.zeros((0, 11)))
    print(f"### done: {len(poses)}/{len(images)} poses, {lost} lost, {np.mean(times):.2f} s/frame", file=sys.stderr, flush=True)
    os._exit(0)                                  # pySLAM keeps helper processes alive otherwise


if __name__ == "__main__":
    main()
