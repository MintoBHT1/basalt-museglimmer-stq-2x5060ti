#!/usr/bin/env python
# PR1 prompt ABBA on 8b7222076 (1d5ec0265 + P1): A = split, B = tensor, same exe. Port 8022.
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
OUTDIR = os.path.join(ROOT, "pr1_split_abba", "prompt")
os.makedirs(OUTDIR, exist_ok=True)

EXE = os.path.join(ROOT, r"port\bin\basalt-p1-8b7222076.exe")
RUNS = [
    ("split_a1", "split"),
    ("tensor_b1", "tensor"),
    ("tensor_b2", "tensor"),
    ("split_a2", "split"),
]

def wait_ready(timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % PORT, timeout=3) as r:
                d = json.loads(r.read().decode())
            if d["data"][0].get("status", {}).get("value") == "loaded":
                return True
        except Exception:
            pass
        time.sleep(2)
    return False

def kill_all():
    for exe in ("basalt.exe", "basalt-headsplit.exe", "basalt-bench.exe", "basalt-p1-8b7222076.exe", "basalt-63e6b93ef.exe"):
        subprocess.run(["taskkill", "/F", "/IM", exe], capture_output=True)
    time.sleep(2)

summary = []
for label, mode in RUNS:
    logp = os.path.join(OUTDIR, "serve_%s.log" % label)
    outp = os.path.join(OUTDIR, "%s.json" % label)
    kill_all()
    cmd = [EXE, "serve", MODEL, "--python", PY, "--alias", "muse393", "--host", "127.0.0.1",
           "--port", str(PORT), "--gpu", "0,1", "--gpu-mode", mode, "--kv", "int8",
           "--max-context", "1048576", "--spec", "16", "--vision", "dynamic",
           "--max-running", "2", "--reasoning-effort", "medium"]
    with open(logp, "wb") as lf:
        srv = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    ok = wait_ready()
    print("READY", label, mode, ok, flush=True)
    if not ok:
        kill_all()
        sys.exit("server not ready: " + label)
    time.sleep(5)
    rc = subprocess.call([sys.executable, BENCH, str(PORT), label, logp, outp, "6"])
    print("BENCH", label, "rc", rc, flush=True)
    summary.append({"label": label, "mode": mode, "rc": rc, "out": outp})
    kill_all()

json.dump(summary, open(os.path.join(OUTDIR, "summary.json"), "w"), indent=1)
print("DONE", flush=True)
