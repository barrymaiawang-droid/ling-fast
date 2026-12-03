#!/usr/bin/env python3
"""Cold prompt-reading probe: pf.py PORT NTOK_APPROX [repeat]. Prints prompt tokens, TTFT and tok/s."""
import json, sys, time, urllib.request, uuid, random
port = int(sys.argv[1]); ntok = int(sys.argv[2]); rep = int(sys.argv[3]) if len(sys.argv) > 3 else 1
url = f"http://127.0.0.1:{port}/v1/chat/completions"
words = ("def return value index buffer the of and in to list map error result while for if else class import "
         "token model layer state output input size count time data file path name type key node edge graph").split()
for r in range(rep):
    rnd = random.Random(uuid.uuid4().int)
    text = f"<!-- {uuid.uuid4()} -->\n" + " ".join(rnd.choice(words) for _ in range(ntok)) + "\nReply with OK."
    body = {"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": 4, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for line in resp:
            s = line.decode().strip()
            if not s.startswith("data:"): continue
            s = s[5:].strip()
            if s == "[DONE]": break
            d = json.loads(s)
            if d.get("usage"): usage = d["usage"]
            ch = d.get("choices") or []
            if ch and first is None and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content")):
                first = time.time() - t0
    pt = usage["prompt_tokens"] if usage else -1
    print(f"prompt {pt} tok  TTFT {first:.2f} s  -> {pt/first:.1f} tok/s", flush=True)
