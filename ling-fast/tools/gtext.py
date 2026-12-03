#!/usr/bin/env python3
"""gtext.py PORT [max_tokens] : fixed prompts, greedy, thinking off -> one line each: sha1 of the text, tokens."""
import json, sys, urllib.request, hashlib
port = int(sys.argv[1]); mt = int(sys.argv[2]) if len(sys.argv) > 2 else 200
qs = ["Write a Python function that merges two sorted lists into one sorted list, with a docstring and three tests.",
      "Write a C function that reverses a singly linked list in place, then explain it step by step.",
      "Explain how a hash table handles collisions, in three paragraphs.",
      "Write a JavaScript debounce function with a cancel method and show an example of use."]
for i, q in enumerate(qs, 1):
    body = {"model": "x", "messages": [{"role": "user", "content": q}], "max_tokens": mt, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    t = d["choices"][0]["message"].get("content") or ""
    print(i, hashlib.sha1(t.encode()).hexdigest()[:12], d["usage"]["completion_tokens"], flush=True)
