#!/usr/bin/env bash
# Re-runs the resumable edupub downloader until nothing is pending, so a file
# that exhausts its retries in one pass is simply picked up again in the next
# (its .part is kept and continued with a Range request). Stops after MAX_PASSES
# to avoid spinning forever on a permanently unavailable file.
#
#   bash scripts/run_edupub_until_done.sh            (from backend/)
cd "$(dirname "$0")/.." || exit 1
PY=./venv/Scripts/python.exe
MAX_PASSES=${MAX_PASSES:-80}

pending() {
  "$PY" - <<'EOF'
import json, sys
sys.path.insert(0, "scripts")
import download_edupub as d
entries = json.load(open("eval/real_documents/edupub/manifest.json", encoding="utf-8"))
print(sum(1 for e in entries if e["status"] in ("listed", "failed") and not d.is_tamil(e)))
EOF
}

for i in $(seq 1 "$MAX_PASSES"); do
  left=$(pending)
  echo "=== pass $i: $left file(s) pending ($(date +%H:%M:%S)) ==="
  [ "$left" = "0" ] && echo "ALL DONE" && exit 0
  PYTHONIOENCODING=utf-8 "$PY" -u scripts/download_edupub.py --download --workers 3
  sleep 30
done
echo "stopped after $MAX_PASSES passes"
