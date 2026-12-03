#!/usr/bin/env python3
"""feat.py PORT NTOK : thinking-on request, then one prompt of about NTOK tokens (context check)."""
import json, sys, time, urllib.request, urllib.error, random
port = int(sys.argv[1]); ntok = int(sys.argv[2])
def ask(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try: d = json.loads(urllib.request.urlopen(req, timeout=7000).read())
    except urllib.error.HTTPError as e: print("HTTP", e.code, e.read()[:300]); raise SystemExit(1)
    return d, time.time() - t0
d, el = ask({"model": "x", "messages": [{"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Think it through."}],
             "max_tokens": 600, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True}})
m = d["choices"][0]["message"]
print("thinking:", len(m.get("reasoning_content") or ""), "chars of reasoning; answer:", (m.get("content") or "")[:120].replace("\n", " "), flush=True)
rnd = random.Random(7)
words = "the system reads each record and writes a summary line for the operator while the queue drains and workers report status".split()
lines = [f"[{i:06d}] " + " ".join(rnd.choice(words) for _ in range(9)) + "." for i in range(int(ntok / 15.03))]
lines[len(lines) // 3] += " SECRET-CODE is PELICAN-4417."
d, el = ask({"model": "x", "messages": [{"role": "user", "content": "Here is a log.\n" + "\n".join(lines) + "\nWhat is the SECRET-CODE, and which record number comes last?"}],
             "max_tokens": 60, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
print("context:", d["usage"]["prompt_tokens"], "prompt tokens in", f"{el:.0f}s ->", (d["choices"][0]["message"].get("content") or "")[:160].replace("\n", " "), flush=True)
