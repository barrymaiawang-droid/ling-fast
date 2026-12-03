#!/usr/bin/env python3
"""cuts.py PORT : long prompts (several user turns -> several restore points), greedy 120 tokens; then a follow-up that
shares all but the end of the prompt (served from a restore point).  Prints text hashes and timings."""
import json, sys, time, urllib.request, hashlib, random
port = int(sys.argv[1])
def ask(msgs, mt=120):
    body = {"model": "x", "messages": msgs, "max_tokens": mt, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); d = json.loads(urllib.request.urlopen(req, timeout=900).read()); el = time.time() - t0
    t = d["choices"][0]["message"].get("content") or ""
    return hashlib.sha1(t.encode()).hexdigest()[:12], d["usage"], el
def filler(n, seed):
    rnd = random.Random(seed)
    words = "the system reads each record and writes a summary line for the operator while the queue drains and workers report status".split()
    return "\n".join(f"[{i:05d}] " + " ".join(rnd.choice(words) for _ in range(9)) + "." for i in range(n // 12))
for seed, n in ((1, 3000), (2, 9000)):
    base = [{"role": "system", "content": "You are a careful log analyst."},
            {"role": "user", "content": "Here is part one of a log.\n" + filler(n, seed)},
            {"role": "assistant", "content": "Noted. Send the next part."},
            {"role": "user", "content": "Part two.\n" + filler(n // 2, seed + 10) + "\nWhich record number comes last in part two? Then describe the log in two sentences."}]
    h, u, el = ask(base)
    print(f"A{seed} {h} prompt {u['prompt_tokens']} out {u['completion_tokens']} {el:.2f}s", flush=True)
    b2 = [dict(m) for m in base]
    b2[-1]["content"] = b2[-1]["content"].rsplit("\n", 1)[0] + "\nHow many records are in part two? Answer with one number and one sentence."
    h, u, el = ask(b2)
    print(f"B{seed} {h} prompt {u['prompt_tokens']} out {u['completion_tokens']} {el:.2f}s  cached {u.get('prompt_tokens_details', {})}", flush=True)
