#!/usr/bin/env python
# Long-prompt ABBA: baseline 63e6b93ef vs STQ two-lane + sliced produce.
# Uncached prompts of 8192 / 16384 tokens, max_tokens=1 so wall time is prompt time.
import json
import os
import random
import sys
import time
import urllib.request

sys.path.insert(0, r"E:\AI\basalt\work\rebased")
import stq_lanes_verify as v

OUTDIR = os.path.join(v.ROOT, "stq_lanes", "long_abba")
os.makedirs(OUTDIR, exist_ok=True)

UNIT = (
    "The harbor master kept a ledger of wooden crates, brass keys, and folded maps beside the lamp. "
    "Each morning the ferries arrived with salt, paper, and letters from the inland towns, and the clerks "
    "copied every entry twice before the bells rang across the square. "
)
RUNS = [("base_a1", v.BASE_EXE), ("cand_b1", v.CAND_EXE),
        ("cand_b2", v.CAND_EXE), ("base_a2", v.BASE_EXE)]
SIZES = [8192, 16384]


def make_prompt(tokens, tag):
    rnd = random.Random(hash(tag) & 0xFFFFFFFF)
    head = " ".join("note%d:%d" % (i, rnd.randrange(100000)) for i in range(24)) + "\n"
    body = (UNIT * ((tokens // len(UNIT.split())) + 4))
    return head + body[:tokens * 5]


def one(tag, size):
    text = make_prompt(size, tag)
    req = {"model": "muse393", "messages": [{"role": "user", "content": text}],
           "temperature": 0, "max_tokens": 1, "stream": False}
    body = json.dumps(req).encode("utf-8")
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % v.PORT,
                               data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=900) as resp:
        d = json.loads(resp.read().decode())
    dt = time.time() - t0
    return {"tag": tag, "size": size, "seconds": round(dt, 3),
            "prompt_tokens": d.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": d.get("usage", {}).get("completion_tokens")}


res = {}
for label, exe in RUNS:
    v.start(exe, "long_" + label)
    res[label] = []
    for r in range(3):
        for size in SIZES:
            tag = "%s_%d_%d" % (label, r, size)
            rec = one(tag, size)
            res[label].append(rec)
            print("RUN", label, rec, flush=True)
    v.kill_all()

json.dump(res, open(os.path.join(OUTDIR, "abba.json"), "w", encoding="utf-8"), indent=1)
print("DONE", flush=True)
