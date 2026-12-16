#!/usr/bin/env bash
# Build the mamba-ssm wheel for OUR GPUs only (used by the build-mamba-wheel CI job).
#
# Why: mamba-ssm's setup.py compiles its CUDA kernels for ~8 GPU generations (sm_53 ... sm_90),
# each in fp32/fp16/bf16, real and complex, and prints verbose compiler output. That took more than
# 3 hours and overflowed the 4 MB job-log limit. Our BiMamba jobs only run on the RTX 3080 (sm_86)
# and RTX 4090 (sm_89), so we download the source, keep just those two targets, silence the
# verbose ptxas output, switch the C++ standard to C++20 (required by PyTorch 2.14), and build. The full compiler log is kept as a job artifact (build.log).
#
# Env: MAMBA_VERSION (optional pin), MAMBA_ARCHS (default "86 89"), MAX_JOBS (parallel compiles).
set -euo pipefail
ARCHS="${MAMBA_ARCHS:-86 89}"
OUT="$PWD/wheels"
SRC=/tmp/mamba_src
mkdir -p "$OUT" "$SRC"

echo "== downloading mamba-ssm source ${MAMBA_VERSION:-(latest)}"
pip download --no-deps --no-binary :all: --no-build-isolation -d "$SRC" "mamba-ssm${MAMBA_VERSION:+==$MAMBA_VERSION}"
cd "$SRC"
tar xzf mamba_ssm-*.tar.gz
cd "$(find . -maxdepth 1 -type d -name 'mamba_ssm-*' | head -1)"

echo "== restricting GPU targets to: $ARCHS"
MAMBA_ARCHS="$ARCHS" python - <<'PY'
import os, re
s = open("setup.py").read()
lines, out, n = s.splitlines(), [], 0
for ln in lines:
    stripped = ln.strip()
    # drop every existing -gencode flag (keep the line count / block structure with `pass`)
    if "arch=compute_" in stripped or re.fullmatch(r'cc_flag\.append\(\s*["\']-gencode["\']\s*\)', stripped):
        out.append(ln[: len(ln) - len(ln.lstrip())] + "pass"); n += 1
        continue
    out.append(ln)
    if re.fullmatch(r"cc_flag\s*=\s*\[\s*\]", stripped):
        ind = ln[: len(ln) - len(ln.lstrip())]
        for a in os.environ["MAMBA_ARCHS"].split():
            out.append(f'{ind}cc_flag += ["-gencode", "arch=compute_{a},code=sm_{a}"]')
s = "\n".join(out) + "\n"
# PyTorch 2.14's headers require C++20, but mamba-ssm's setup.py still asks for C++17
s = s.replace("-std=c++17", "-std=c++20")
s = re.sub(r'["\']--ptxas-options=-v["\']\s*,?', "", s)      # no per-kernel register printouts
s = re.sub(r'["\']-Xptxas=-v["\']\s*,?', "", s)
open("setup.py", "w").write(s)
compile(s, "setup.py", "exec")
assert "arch=compute_" in s, "could not find `cc_flag = []` in setup.py: the GPU targets were not set"
print(f"removed {n} gencode lines; now:")
print("\n".join(l for l in s.splitlines() if "gencode" in l))
PY

echo "== building (full compiler output goes to build.log)"
export MAMBA_FORCE_BUILD=TRUE MAMBA_SKIP_CUDA_BUILD=FALSE
start=$(date +%s)
if ! pip wheel --no-build-isolation --no-deps -w "$OUT" . > "$CI_PROJECT_DIR/build.log" 2>&1; then
  echo "BUILD FAILED. Compiler error lines in build.log:"
  grep -n -i -E "error|undefined|fatal" "$CI_PROJECT_DIR/build.log" | grep -v -E "^\s*$" | head -60 || true
  echo "---- last 30 lines ----"; tail -30 "$CI_PROJECT_DIR/build.log"; exit 1
fi
echo "== built in $(( ($(date +%s) - start) / 60 )) min:"; ls -la "$OUT"
