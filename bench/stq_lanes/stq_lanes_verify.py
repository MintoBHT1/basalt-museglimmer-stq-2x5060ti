#!/usr/bin/env python
# Verify STQ prompt two-lane + sliced-produce optimization against the 63e6b93ef baseline.
# Usage: python stq_lanes_verify.py verify|abba
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = r"E:\AI\basalt\work\rebased"
MODEL = r"C:\Users\29727\Downloads\Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt"
PY = r"E:\AI\basalt\dist\basalt-v0.11.0-windows-x64\.venv\Scripts\python.exe"
PORT = 8022
BENCH = r"C:\Users\29727\WorkBuddy\2026-12-25-18-03-53\gen5_ab\gen5_ab_bench.py"
OUTDIR = os.path.join(ROOT, "stq_lanes")
os.makedirs(OUTDIR, exist_ok=True)

BASE_EXE = os.path.join(ROOT, r"port\bin\basalt-63e6b93ef.exe")
CAND_EXE = os.path.join(ROOT, r"port\bin\basalt-stq-lanes.exe")
ARGS = ["serve", MODEL, "--python", PY, "--alias", "muse393", "--host", "127.0.0.1", "--port", str(PORT),
        "--gpu", "0,1", "--gpu-mode", "tensor", "--kv", "int8",
        "--max-context", "1048576", "--spec", "16", "--vision", "dynamic",
        "--max-running", "2", "--reasoning-effort", "medium", "--grammar", "--gbnf-grammar", "on"]

GBNF = "root ::= [a-z0-9 ,.;'!?-]+"
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    },
}

LONG_PARA = (
    "The passage repeatedly describes a small village at the edge of a wide green valley where the market opened "
    "each morning at dawn. Merchants arranged crates of pears and folded linen along the narrow stone street, "
    "while children carried buckets of water from the fountain near the old oak tree. Beyond the ridge, a river "
    "turned slowly toward the sea, and visitors often paused on the bridge to watch the distant towers catch the "
    "light of the afternoon. "
)

REQS = [
    ("short14", {"messages": [{"role": "user", "content": "What is the capital of France? Answer with one word."}],
                 "temperature": 0, "max_tokens": 14}),
    ("mid300", {"messages": [{"role": "user", "content": "Compute 3 + 6. Reply with just the number."}],
                "temperature": 0, "max_tokens": 20}),
    ("long600", {"messages": [{"role": "user", "content": LONG_PARA + "\nSummarize the setting in one sentence."}],
                 "temperature": 0, "max_tokens": 64}),
    ("multi_chunk_5k", {"messages": [{"role": "user", "content": (LONG_PARA * 24) +
                                      "\nWhere does the river turn, and what do visitors watch from the bridge?"}],
                        "temperature": 0, "max_tokens": 64}),
    ("topk20", {"messages": [{"role": "user", "content": "Write a short paragraph about autumn leaves changing color."}],
                "temperature": 0.7, "top_p": 1.0, "top_k": 20, "seed": 7, "max_tokens": 60}),
    ("logprobs", {"messages": [{"role": "user", "content": "Write a Python function that reverses a string."}],
                  "temperature": 0, "max_tokens": 40, "logprobs": True, "top_logprobs": 3}),
    ("gbnf", {"messages": [{"role": "user", "content": "Write three sentences about the Eiffel Tower in Paris."}],
              "temperature": 0, "max_tokens": 60, "grammar": GBNF}),
    ("json_schema", {"messages": [{"role": "user", "content": "What is the weather in Paris today?"}],
                     "temperature": 0, "max_tokens": 120, "tools": [WEATHER], "tool_choice": "auto"}),
]


def kill_all():
    for exe in ("basalt.exe", "basalt-headsplit.exe", "basalt-bench.exe",
                "basalt-63e6b93ef.exe", "basalt-stq-lanes.exe"):
        subprocess.run(["taskkill", "/F", "/IM", exe], capture_output=True)
    time.sleep(2)


def wait_ready(timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % PORT, timeout=3) as r:
                d = json.loads(r.read().decode())
            if d["data"] and d["data"][0].get("status", {}).get("value") == "loaded":
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def start(exe, label):
    kill_all()
    logp = os.path.join(OUTDIR, "serve_%s.log" % label)
    lf = open(logp, "wb")
    srv = subprocess.Popen([exe] + ARGS, stdout=lf, stderr=subprocess.STDOUT)
    ok = wait_ready()
    print("READY", label, ok, flush=True)
    if not ok:
        raise RuntimeError("server not ready: " + label)
    time.sleep(3)
    return srv, lf


def post(req):
    body = json.dumps(req).encode("utf-8")
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                               data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=900) as resp:
        return json.loads(resp.read().decode())


def norm(d):
    ch = d["choices"][0]
    rec = {"finish": ch.get("finish_reason"), "message": ch.get("message", {})}
    if ch.get("logprobs"):
        rec["logprobs"] = ch["logprobs"]
    if "usage" in d:
        rec["usage"] = {k: v for k, v in d["usage"].items() if k != "completion_tokens_seconds"}
    return rec


def verify():
    res = {}
    for label, exe in (("base", BASE_EXE), ("cand", CAND_EXE)):
        srv, lf = start(exe, label)
        res[label] = {}
        for name, req in REQS:
            t0 = time.time()
            try:
                d = post(req)
                res[label][name] = norm(d)
                txt = (d["choices"][0]["message"].get("content") or "")
                print("REQ", label, name, "%.2fs" % (time.time() - t0),
                      "pt", d.get("usage", {}).get("prompt_tokens"),
                      "sha", hashlib.sha256(txt.encode()).hexdigest()[:12],
                      "out", repr(txt[:70]), flush=True)
            except Exception as e:
                res[label][name] = {"error": "%s: %s" % (type(e).__name__, e)}
                print("REQ", label, name, "ERROR", res[label][name], flush=True)
        kill_all()
        lf.close()
    ok = True
    for name, _ in REQS:
        a, b = res["base"][name], res["cand"][name]
        same = a == b
        ok &= same
        print("====", name, "SAME:", same, flush=True)
        if not same:
            print(" BASE:", json.dumps(a, ensure_ascii=False)[:800])
            print(" CAND:", json.dumps(b, ensure_ascii=False)[:800])
    print("ALL_SAME", ok, flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "verify.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return ok


def abba():
    runs = [("base_a1", BASE_EXE), ("cand_b1", CAND_EXE), ("cand_b2", CAND_EXE), ("base_a2", BASE_EXE)]
    summary = []
    for label, exe in runs:
        logp = os.path.join(OUTDIR, "serve_abba_%s.log" % label)
        outp = os.path.join(OUTDIR, "abba_%s.json" % label)
        start(exe, "abba_" + label)
        rc = subprocess.call([sys.executable, BENCH, str(PORT), label, logp, outp, "6"])
        print("BENCH", label, "rc", rc, flush=True)
        summary.append({"label": label, "rc": rc, "out": outp})
        kill_all()
    json.dump(summary, open(os.path.join(OUTDIR, "abba_summary.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if phase == "verify":
        sys.exit(0 if verify() else 1)
    elif phase == "abba":
        abba()
    else:
        raise SystemExit("unknown phase: " + phase)
