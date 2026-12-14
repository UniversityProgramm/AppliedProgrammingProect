#!/usr/bin/env bash
set -euo pipefail

wav=${1:-${SMOKE_WAV:-}}
if [[ -z "$wav" || ! -f "$wav" ]]; then
    printf 'Usage: bash scripts/smoke.sh /path/to/real.wav\n' >&2
    exit 2
fi
base=${BASE_URL:-http://localhost:8080}
result=$(mktemp)
trap 'rm -f "$result"' EXIT
status=$(curl -sS -o "$result" -w '%{http_code}' -F "file=@${wav};type=audio/wav" "$base/api/analyze")
if [[ "$status" != 200 ]]; then
    printf 'Analysis returned HTTP %s\n' "$status" >&2
    exit 1
fi
python3 - "$result" <<'PY'
import json, sys
with open(sys.argv[1], encoding='utf-8') as f:
    value = json.load(f)
allowed = {'good', 'broken', 'heavyload'}
assert all(value.get(key) in allowed for key in ('svm', 'spectral', 'cnn'))
print('Analysis returned all three labels')
PY
status=$(curl -sS -o /dev/null -w '%{http_code}' -F 'file=@-;filename=invalid.wav;type=audio/wav' "$base/api/analyze" <<< 'not a wav')
[[ "$status" == 422 ]] || { printf 'Invalid WAV returned HTTP %s\n' "$status" >&2; exit 1; }
curl -fsS "$base/" -o /dev/null
printf 'Invalid WAV rejected and UI available\n'
