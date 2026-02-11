#!/usr/bin/env bash
set -euo pipefail

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
  PYTHON=".venv/Scripts/python.exe"
else
  echo "Не найден интерпретатор в .venv (.venv/bin/python ili .venv/Scripts/python.exe)"
  exit 1
fi

BASE_URL="${DOCUMENT_QA_URL:-http://localhost:8000}"
TEST_SET="${TEST_SET:-tests/eval_cases.json}"
INGEST_DOC="${INGEST_DOC:-}"
OUT_FILE="${OUT_FILE:-eval_results_curl.json}"
SUMMARY_FILE="${SUMMARY_FILE:-eval_summary_curl.json}"
TIMEOUT_SEC="${TIMEOUT_SEC:-180}"

"$PYTHON" - "$BASE_URL" "$TEST_SET" "$INGEST_DOC" "$OUT_FILE" "$SUMMARY_FILE" "$TIMEOUT_SEC" <<'PY'
import json
import subprocess
import sys
from pathlib import Path


def _decode_bytes(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except Exception:
        return data.decode("cp1251", errors="replace")


def curl_json(method: str, url: str, timeout: int, data: dict | None = None):
    cmd = [
        "curl",
        "--noproxy",
        "*",
        "-sS",
        "-X",
        method,
        url,
        "--max-time",
        str(timeout),
        "-H",
        "Accept: application/json",
    ]
    if data is not None:
        cmd.extend(
            [
                "-H",
                "Content-Type: application/json",
                "--data",
                json.dumps(data, ensure_ascii=False),
            ]
        )
    proc = subprocess.run(cmd, capture_output=True, text=False)
    return proc.returncode, _decode_bytes(proc.stdout), _decode_bytes(proc.stderr)


def curl_ingest(url: str, doc_path: str, timeout: int):
    cmd = [
        "curl",
        "--noproxy",
        "*",
        "-sS",
        "-X",
        "POST",
        url,
        "--max-time",
        str(timeout),
        "-F",
        f"files=@{doc_path}",
        "-F",
        "clear_existing=true",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=False)
    return proc.returncode, _decode_bytes(proc.stdout), _decode_bytes(proc.stderr)


base_url, test_set, ingest_doc, out_file, summary_file, timeout_s = sys.argv[1:7]
timeout = int(timeout_s)

# Health check
rc, out, err = curl_json("GET", f"{base_url}/health", timeout=20)
if rc != 0:
    raise SystemExit(f"Health check curl failed: {err.strip()}")
try:
    health = json.loads(out or "{}")
except Exception:
    raise SystemExit(f"Health check returned non-JSON: {out[:500]}")
print(f"/health: {health}")

# Optional ingest
if ingest_doc:
    doc = Path(ingest_doc)
    if not doc.exists():
        raise SystemExit(f"INGEST_DOC not found: {ingest_doc}")
    rc, out, err = curl_ingest(f"{base_url}/ingest", str(doc), timeout=timeout)
    if rc != 0:
        raise SystemExit(f"/ingest curl failed: {err.strip()}")
    try:
        ingest_resp = json.loads(out or "{}")
    except Exception:
        raise SystemExit(f"/ingest returned non-JSON: {out[:1000]}")
    if "detail" in ingest_resp:
        raise SystemExit(f"/ingest error: {ingest_resp}")
    print(f"/ingest: {ingest_resp}")

with open(test_set, encoding="utf-8") as f:
    cases = json.load(f)

results: list[dict] = []
for case in cases:
    case_id = str(case.get("case_id", ""))
    query = str(case.get("query", ""))
    expected_answer_in_doc = bool(case.get("answer_in_document", True))

    rc, out, err = curl_json(
        "POST",
        f"{base_url}/query",
        timeout=timeout,
        data={"query": query},
    )
    if rc != 0:
        results.append(
            {
                "case_id": case_id,
                "query": query,
                "success": False,
                "error": f"curl_error: {err.strip()}",
                "answer": "",
                "citations": [],
                "answer_not_in_document": None,
                "expected_answer_in_doc": expected_answer_in_doc,
                "not_in_doc_flag_correct": False,
            }
        )
        continue

    try:
        data = json.loads(out or "{}")
    except Exception:
        results.append(
            {
                "case_id": case_id,
                "query": query,
                "success": False,
                "error": f"non_json_response: {out[:500]}",
                "answer": "",
                "citations": [],
                "answer_not_in_document": None,
                "expected_answer_in_doc": expected_answer_in_doc,
                "not_in_doc_flag_correct": False,
            }
        )
        continue

    if "detail" in data:
        results.append(
            {
                "case_id": case_id,
                "query": query,
                "success": False,
                "error": f"api_error: {data.get('detail')}",
                "answer": "",
                "citations": [],
                "answer_not_in_document": None,
                "expected_answer_in_doc": expected_answer_in_doc,
                "not_in_doc_flag_correct": False,
            }
        )
        continue

    answer_not_in_document = bool(data.get("answer_not_in_document", False))
    results.append(
        {
            "case_id": case_id,
            "query": query,
            "success": True,
            "error": None,
            "answer": str(data.get("answer", "")),
            "citations": list(data.get("citations", [])),
            "answer_not_in_document": answer_not_in_document,
            "expected_answer_in_doc": expected_answer_in_doc,
            "not_in_doc_flag_correct": (answer_not_in_document == (not expected_answer_in_doc)),
        }
    )

total = len(results)
success_count = sum(1 for r in results if r["success"])
flag_correct = sum(1 for r in results if r["not_in_doc_flag_correct"])
summary = {
    "cases": total,
    "success_rate": (success_count / total) if total else 0.0,
    "not_in_doc_flag_correct": (flag_correct / total) if total else 0.0,
    "failed_cases": [r["case_id"] for r in results if not r["success"]],
}

with open(out_file, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print(f"Saved detailed results: {out_file}")
print(f"Saved summary: {summary_file}")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY
