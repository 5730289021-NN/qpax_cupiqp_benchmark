#!/usr/bin/env bash
# Build cpu/bench_cpu.cpp against PIQP, quadprog and eigen-qld, three times:
#   build/cpu-base/bench_cpu   -O3 (x86-64 baseline: SSE2, 128-bit vectors)
#   build/cpu-avx2/bench_cpu   -O3 -mavx2 -mfma (256-bit vectors)
#   build/cpu-avx512/bench_cpu -O3 + AVX-512 F/CD/VL/DQ/BW (512-bit vectors; needs an AVX-512 CPU to run)
# The sources are cloned at the pinned commits below into third_party/.
# Needs g++, gcc, gfortran (QLD is Fortran) and Eigen 3.4 headers (EIGEN_INC).
#
#   scripts/build_cpu.sh            # all variants
#   VARIANTS=avx2 scripts/build_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PIQP_REV=0fec7e7471cd72cdbcfc47c16dd847faf0bddbac
QUADPROG_REV=d37244a8737fb6ddd9d445088220c5e4d66ef283
EIGEN_QLD_REV=2cd9592734007b5b2e4b504089f4504094c8a198
EIGEN_INC=${EIGEN_INC:-/usr/include/eigen3}
VARIANTS=${VARIANTS:-"base avx2 avx512"}

fetch() {  # fetch <dir> <github repo> <rev>
  local dir=third_party/$1
  if [[ ! -d $dir/.git ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "https://github.com/$2.git"
  fi
  if [[ $(git -C "$dir" rev-parse -q --verify HEAD || true) != "$3" ]]; then
    git -C "$dir" fetch -q --depth 1 origin "$3"
    git -C "$dir" checkout -q FETCH_HEAD
  fi
}
fetch piqp PREDICT-EPFL/piqp $PIQP_REV
fetch quadprog quadprog/quadprog $QUADPROG_REV
fetch eigen-qld jrl-umi3218/eigen-qld $EIGEN_QLD_REV

for v in $VARIANTS; do
  case $v in
    base) ARCH="" ;;
    avx2) ARCH="-mavx2 -mfma" ;;
    avx512) ARCH="-mavx2 -mfma -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw" ;;
    *) echo "unknown variant $v" >&2; exit 2 ;;
  esac
  FLAGS="-O3 -DNDEBUG $ARCH"
  out=build/cpu-$v
  mkdir -p "$out"
  echo "=== $v: $FLAGS"
  objs=()
  for f in solve.QP.c qr-update.c linear-algebra.c; do
    gcc $FLAGS -c third_party/quadprog/quadprog/$f -o "$out/${f%.c}.o"; objs+=("$out/${f%.c}.o")
  done
  gfortran $FLAGS -std=legacy -c third_party/eigen-qld/src/QLD/f/QLD.f -o "$out/QLD_f.o"; objs+=("$out/QLD_f.o")
  for f in QLD QLDDirect; do
    g++ -std=c++17 $FLAGS -I third_party/eigen-qld/src -isystem "$EIGEN_INC" \
      -c third_party/eigen-qld/src/$f.cpp -o "$out/$f.o"; objs+=("$out/$f.o")
  done
  g++ -std=c++17 $FLAGS -I third_party/piqp/include -I third_party/eigen-qld/src -isystem "$EIGEN_INC" \
    cpu/bench_cpu.cpp "${objs[@]}" -lgfortran -o "$out/bench_cpu"
  echo "$FLAGS" > "$out/FLAGS"
done
