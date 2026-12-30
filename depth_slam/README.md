# Predicted depth for monocular pySLAM

Runs pySLAM on KITTI without a viewer, removes scale drift and wrong map points afterwards with Depth Anything 3, and
scores everything against KITTI poses and stereo depth (trajectory error checked against `evo`). The method is `depthglue/slam.py` in the geomatch repository
(branch `grfust/depthglue`); pySLAM itself is used unchanged.

    pip install -e ../geomatch/depthglue
    (cd ../geomatch; PYTHONPATH=. python depthglue/experiments/05_predict_depth.py 06 ../pyslam-depth/depth_slam/depth)   # 1 min, 2 GB per 1100 frames
    PYTHON=python sh depth_slam/build_fast_ba.sh                                        # optional, 3x faster mapping
    PYTHONPATH=. python depth_slam/run.py 06 --name mono                                # 10 min, about 2 GB memory
    PYTHONPATH=. python depth_slam/evaluate.py --runs "06_mono_*"

| File | Content |
|---|---|
| `run.py` | one run; result: poses, map points, timing. Mapping runs in the tracking thread, so results repeat exactly |
| `evaluate.py` | all scores and controls |
| `fast_ba.cpp`, `fast_ba.py` | pySLAM's local bundle adjustment with the graph built in C++; `test_fast_ba.py` checks that both give the same numbers |
| `depth_check.py`, `run.py --input depth` | ablations: depth *inside* pySLAM, as a veto or as a virtual right image |
| `figures.py` | trajectories and map scale |
| `lock.json` | what was fixed before which sequences were scored |
| `results/*.csv` | all scores; the runs themselves (0.8 GB) are not in git |
| `batch.sh` | several runs in parallel |

The only change to pySLAM is an optional check in `pyslam/slam/local_mapping.py` (off by default), needed for the first ablation.
