#!/usr/bin/env bash
# Compile the CUDA extensions of the AnyGrasp environment (conda only).
#
#   build_ext.sh minkowski   SRC   MinkowskiEngine (chenxi-wang fork) with openblas
#   build_ext.sh pointnet2   SDK   the SDK's pointnet2 module
#   build_ext.sh graspnetapi SRC   graspnetAPI and grasp_nms
#
# Runs inside the conda env (`hitool install` puts its bin/ first on PATH and sets
# CONDA_PREFIX). The CUDA 12.1 toolkit of environment.yml is used (CUDA_HOME=$CONDA_PREFIX),
# so the extensions match torch's cu121 build whatever the system nvcc is. nvcc 12.1 needs a
# host gcc of version 12 or older: CC/CXX if set, else the first of gcc-12, gcc-11, gcc-10,
# gcc that is old enough. TORCH_CUDA_ARCH_LIST and MAX_JOBS are honoured if set.
set -euo pipefail

die() { echo "build_ext.sh: $*" >&2; exit 1; }

[ $# -eq 2 ] || die "usage: build_ext.sh minkowski|pointnet2|graspnetapi DIR"
what=$1
dir=$2
[ -d "$dir" ] || die "$dir not found"
[ -n "${CONDA_PREFIX:-}" ] || die "CONDA_PREFIX is not set; run this through \`hitool install anygrasp --env conda\`"
python=$CONDA_PREFIX/bin/python
[ -x "$python" ] || die "$python not found"

export CUDA_HOME=$CONDA_PREFIX
nvcc=$CUDA_HOME/bin/nvcc
[ -x "$nvcc" ] || die "$nvcc not found: the env has no CUDA toolkit (environment.yml lists nvidia/label/cuda-12.1.1::cuda-toolkit)"
nvcc_version=$("$nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
[ "$nvcc_version" = "12.1" ] || die "$nvcc is CUDA $nvcc_version, need 12.1 (torch 2.4.1+cu121)"
export PATH=$CUDA_HOME/bin:$PATH

gcc_major() { "$1" -dumpversion 2>/dev/null | cut -d. -f1; }
if [ -z "${CC:-}" ]; then
  for c in gcc-12 gcc-11 gcc-10 gcc; do
    if command -v "$c" >/dev/null && [ "$(gcc_major "$c")" -le 12 ] 2>/dev/null; then
      export CC=$(command -v "$c") CXX=$(command -v "${c/gcc/g++}" || true)
      break
    fi
  done
  [ -n "${CC:-}" ] && [ -n "${CXX:-}" ] && [ -x "$CXX" ] \
    || die "no gcc/g++ of version 12 or older found (nvcc 12.1 needs one); install gcc-10 and g++-10 (apt install gcc-10 g++-10) or set CC and CXX"
fi
[ "$(gcc_major "$CC")" -le 12 ] 2>/dev/null || die "CC=$CC is gcc $(gcc_major "$CC"); nvcc 12.1 needs gcc 12 or older"
export MAX_JOBS=${MAX_JOBS:-8}
echo "build_ext.sh $what: nvcc $nvcc_version, CC=$CC, CXX=$CXX, MAX_JOBS=$MAX_JOBS"

case $what in
  minkowski)
    [ -f "$CONDA_PREFIX/include/cblas.h" ] && ls "$CONDA_PREFIX"/lib/libopenblas.so >/dev/null 2>&1 \
      || die "openblas headers or library missing in $CONDA_PREFIX (environment.yml lists anaconda::openblas-devel)"
    cd "$dir"
    # setup.py parses its own --blas* options, so it is run directly (not through pip).
    # --force_cuda: build the CUDA kernels even when no GPU is visible during the build.
    "$python" setup.py install --force_cuda \
      --blas_include_dirs="$CONDA_PREFIX/include" \
      --blas_library_dirs="$CONDA_PREFIX/lib" \
      --blas=openblas
    ;;
  pointnet2)
    [ -f "$dir/pointnet2/setup.py" ] || die "$dir/pointnet2/setup.py not found (is $dir the AnyGrasp SDK?)"
    "$python" -m pip install --no-build-isolation --no-deps "$dir/pointnet2"
    ;;
  graspnetapi)
    [ -f "$dir/setup.py" ] || die "$dir/setup.py not found (is $dir graspnetAPI?)"
    # grasp_nms is an sdist that needs numpy and Cython at build time (both in the env).
    "$python" -m pip install --no-build-isolation grasp_nms==1.0.2 "$dir"
    ;;
  *)
    die "unknown target $what (minkowski, pointnet2 or graspnetapi)"
    ;;
esac
