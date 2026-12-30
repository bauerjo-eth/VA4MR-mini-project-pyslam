#!/bin/sh
# Optional: about 5x faster local bundle adjustment for run.py. Without it run.py uses pySLAM's own.
cd "$(dirname "$0")" && R=.. && PY=${PYTHON:-python}
G=$R/thirdparty/g2opy
EIGEN=$(for d in /opt/homebrew/include/eigen3 /usr/include/eigen3 /usr/local/include/eigen3; do [ -d $d ] && echo $d && break; done)
[ "$(uname)" = Darwin ] && LINK="-undefined dynamic_lookup" || LINK="-Wl,--unresolved-symbols=ignore-all"
${CXX:-c++} -O3 -DNDEBUG -std=c++17 -fPIC -shared -fvisibility=hidden $LINK $($PY -c "import sysconfig;print('-I'+sysconfig.get_paths()['include'])") \
  -I$R/cpp/pybind11/include -I$G -I$G/build -I$EIGEN fast_ba.cpp $G/lib/libg2o_types_sba.a $G/lib/libg2o_types_slam3d.a \
  $G/lib/libg2o_solver_eigen.a $G/lib/libg2o_core.a $G/lib/libg2o_stuff.a \
  -o fast_ba_native$($PY -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))") && echo built
