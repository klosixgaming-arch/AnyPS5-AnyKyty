#!/usr/bin/env bash
set -uo pipefail
build=$(cd "${1:?usage: lavapipe_tests.sh <build directory> [output directory]}" && pwd)
out=${2:-$build/lavapipe}
mkdir -p "$out"
out=$(cd "$out" && pwd)
root=$(cd "$(dirname "$0")/.." && pwd)
skip_file=$root/tools/lavapipe_skip.txt
allowed_file=$root/tools/lavapipe_allowed_skips.txt
known_file=$root/tools/lavapipe_validation_known.txt

icd=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -n 1)
if [ -z "$icd" ]; then
  echo "error: the lavapipe driver (mesa-vulkan-drivers) is not installed" >&2
  exit 2
fi
export VK_ICD_FILENAMES=$icd
export ANYPS5_REQUIRE_VULKAN=1
export ANYPS5_NO_SHADER_CACHE=1
export GALLIUM_OVERRIDE_CPU_CAPS=avx
unset DISPLAY WAYLAND_DISPLAY

vulkaninfo --summary > "$out/vulkaninfo.txt" 2>&1 || true
if ! grep -q llvmpipe "$out/vulkaninfo.txt"; then
  echo "error: the Vulkan device is not llvmpipe" >&2
  cat "$out/vulkaninfo.txt" >&2
  exit 2
fi
grep -E 'deviceName|apiVersion|driverName|driverInfo|subgroupSize' "$out/vulkaninfo.txt" | head -n 8

tests='^(kyty_shim_.*|guest_gpu_fault|guest_host_write_filter|agc_kyty_shaders)$'
excluded=$(grep -vE '^\s*(#|$)' "$skip_file" 2>/dev/null | cut -f1 | paste -sd'|')
lavapipe_non_gpu='kyty_shim_memory|kyty_shim_memory_plain_reads'
if [ -n "$excluded" ]; then
  excluded="${excluded}|${lavapipe_non_gpu}"
else
  excluded="${lavapipe_non_gpu}"
fi
exclude_args=(-E "^(${excluded})$")

sysctl_args=(-w vm.unprivileged_userfaultfd=1 vm.max_map_count=2147483642 kernel.core_pattern=core)
if [ "$(id -u)" = 0 ]; then
  sysctl "${sysctl_args[@]}" >/dev/null 2>&1 || true
elif sudo -n true 2>/dev/null; then
  sudo -n sysctl "${sysctl_args[@]}" >/dev/null 2>&1 || true
fi
ulimit -c 0

status=0
echo "::group::functional pass on lavapipe"
ctest --test-dir "$build" -R "$tests" "${exclude_args[@]}" --output-on-failure --timeout 300 --no-tests=error \
  --output-junit "$out/ctest.xml" --output-log "$out/ctest.log" || status=1
echo "::endgroup::"
python3 -I "$root/tools/check_skips.py" --json --allowed "$allowed_file" "$out/ctest.xml" > "$out/skips.json" || status=1
python3 -I - "$out/skips.json" <<'PY' | tee "$out/skips.txt" || status=1
import json
import sys

report = json.load(open(sys.argv[1]))
unexpected = report["unexpected"]
for item in report["skips"]:
    print(f"skipped: {item['name']}: {'expected' if item['name'] not in unexpected else 'UNEXPECTED'}")
for name in unexpected:
    print(f"error: {name} skipped for a reason lavapipe does not explain")
sys.exit(1 if unexpected else 0)
PY
if [ -n "$excluded" ]; then
  echo "tests left out because lavapipe lacks what they need (tools/lavapipe_skip.txt):"
  grep -vE '^\s*(#|$)' "$skip_file" | cut -f1,2 | sed 's/\t/: /' 
fi

echo "::group::validation pass on lavapipe (Khronos validation layer, synchronization validation)"
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
export VK_LOADER_DEBUG=layer
export VK_LAYER_VALIDATE_SYNC=1
export KYTY_VULKAN_VALIDATION=1
vulkaninfo --summary > "$out/validation-layer-smoke.log" 2>&1 || status=1
ctest --test-dir "$build" -R "$tests" "${exclude_args[@]}" --output-on-failure --timeout 600 --no-tests=error \
  --test-output-size-passed 0 --test-output-size-failed 0 \
  --output-junit "$out/validation.xml" --output-log "$out/validation.log" > "$out/validation.out" 2>&1 || status=1
echo "::endgroup::"
python3 -I "$root/tools/lavapipe_validation_report.py" "$out/validation.xml" "$out/validation.log" --known "$known_file" --layer-smoke "$out/validation-layer-smoke.log" --summary "$out/validation-summary.md" || status=1
python3 -I "$root/tools/check_skips.py" --json --allowed "$allowed_file" "$out/validation.xml" > "$out/validation-skips.json" || status=1
python3 -I - "$out/ctest.xml" "$out/validation.xml" "$out/skips.json" "$out/validation-skips.json" <<'PY' || status=1
import json
import sys
import xml.etree.ElementTree as ET

functional = {case.get("name") for case in ET.parse(sys.argv[1]).getroot().iter("testcase")}
validation = {case.get("name") for case in ET.parse(sys.argv[2]).getroot().iter("testcase")}
functional_skips = {case["name"] for case in json.load(open(sys.argv[3], encoding="utf-8"))["skips"]}
validation_report = json.load(open(sys.argv[4], encoding="utf-8"))
validation_skips = {case["name"] for case in validation_report["skips"]}
problems = [f"missing validation test: {name}" for name in sorted(functional - validation)]
problems += [f"unexpected validation test: {name}" for name in sorted(validation - functional)]
problems += [f"validation-only skip: {name}" for name in sorted(validation_skips - functional_skips)]
problems += [f"{name} skipped for a reason lavapipe does not explain" for name in sorted(validation_report["unexpected"])]
for problem in problems:
    print(f"error: {problem}")
sys.exit(bool(problems))
PY
cat "$out/validation-summary.md"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  cat "$out/validation-summary.md" >> "$GITHUB_STEP_SUMMARY"
fi
exit $status
