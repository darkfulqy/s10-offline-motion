#!/usr/bin/env bash
# Only the offline container accesses the simulator. The workspace is never mounted.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -ne 3 ]]; then
    echo 'usage: bash run.sh SDK_GIT_DIR LINUX_ARM64_PYTHON_SITE_PACKAGES NEW_RESULT_DIR' >&2
    exit 64
fi
source_repo=$1
libraries=$2
output=$3
test ! -e "$output"
test -d "$libraries/mujoco"
test -d "$libraries/numpy"
if [ "$(uname)" = Darwin ];then pmset -g batt | grep -q "AC Power" || { echo "AC power required for this replay" >&2; exit 87; };fi
base=aebe93a7db39ecfec01af40ba269b8456b733d94
git -C "$source_repo" cat-file -e "$base^{commit}"
test "$(docker info --format '{{.Architecture}}')" = aarch64
cid=$(docker run --pull=never --rm -di --network none --platform linux/arm64 \
    --security-opt no-new-privileges --cap-drop ALL --memory 2900m --memory-swap 2900m \
    --cpus 4 --pids-limit 150 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/lab/py \
    -e MUJOCO_GL=disable -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    ros@sha256:72ddfbf080e5aa3f12270626523dbfd8f38a2becb494ef19d40850196bf33adb \
    bash --noprofile --norc)
close_simulation() { docker stop -t 2 "$cid" >/dev/null 2>&1 || true; }
trap close_simulation EXIT
test "$(docker inspect --format '{{.HostConfig.NetworkMode}}' "$cid")" = none
test "$(docker inspect --format '{{len .Mounts}}' "$cid")" = 0
docker exec "$cid" mkdir -p /lab/py /lab/output
git -C "$source_repo" archive "$base" src/S10_sdk_deploy | docker exec -i "$cid" tar --no-same-owner -xf - -C /lab
COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C "$libraries" . | docker exec -i "$cid" tar --no-same-owner -xf - -C /lab/py
for name in reference.cpp observe.py holdout.py alternate.py frozen.json three.py corners21.py extended21.py revision.py lateral23.py lateral-frozen.json unseen21.py reserve.json indicators.py metrics_test.py; do
    docker cp "$here/src/$name" "$cid:/lab/$name"
done
exit_code=0
docker exec -w /lab "$cid" bash -euo pipefail -c '
test "$(wc -l < /proc/net/route)" = 1
test ! -e /dev/input
python3 -c "import mujoco,numpy;assert mujoco.__version__==\"3.3.7\" and numpy.__version__==\"1.26.4\""
cd /lab/src/S10_sdk_deploy
echo "92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d  policy/policy.onnx" | sha256sum -c -
echo "7855e80eb93e55f6bff63dbce195210ee0febf80de6cdfa40baaff6f55f43804  S10_description/s10_mjcf/mjcf/S10.xml" | sha256sum -c -
lib="$PWD/third_party/onnxruntime/arm"
g++ -std=gnu++17 -O3 -DNDEBUG -fPIC -shared -Irun_policy -Iinclude/types -Iinclude/utils \
    -Ithird_party/eigen -I"$lib/include" /lab/reference.cpp -o /lab/reference.so \
    -Wl,-rpath,"$lib/lib" -L"$lib/lib" -lonnxruntime -lpthread -ldl \
    > /lab/output/build.log 2>&1
cd /lab
{
    uname -m
    grep "^PRETTY_NAME" /etc/os-release
    python3 --version
    g++ --version | head -1
    python3 -c "import mujoco, numpy;print(mujoco.__version__,numpy.__version__)"
    sha256sum *.py *.cpp *.json
} >output/environment.txt
python3 -B metrics_test.py >output/metrics_test.txt 2>&1
for suite in three corners21 extended21 unseen21;do
    echo "Running $suite in private physics world"
    python3 -B "$suite.py" >"output/$suite.jsonl" 2>"output/$suite.stderr"
    wc -l "output/$suite.jsonl"
done' || exit_code=$?
docker cp "$cid:/lab/output" "$output"
exit "$exit_code"
