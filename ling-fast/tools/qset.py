#!/usr/bin/env python3
"""The fixed quality prompt set (8 code, 5 prose, 3 tool call, 3 long context, 1 picture).
qset.py PORT ids          : max_tokens 1, for a server started with LINGFAST_DUMP_IDS (the engine writes token ids)
qset.py PORT text OUT.json: greedy answers (120 tokens, thinking off) saved to OUT.json"""
import json, sys, urllib.request, random
port = int(sys.argv[1]); mode = sys.argv[2]; outp = sys.argv[3] if len(sys.argv) > 3 else None
import base64, struct, zlib
url = f"http://127.0.0.1:{port}/v1/chat/completions"
def filler(n, seed):
    rnd = random.Random(seed)
    words = ("the system reads each record and writes a summary line for the operator while the queue drains and "
             "workers report status to the controller which keeps a table of jobs sorted by priority and age").split()
    lines = []
    for i in range(n // 12):
        lines.append(f"[{i:05d}] " + " ".join(rnd.choice(words) for _ in range(9)) + ".")
    return "\n".join(lines)
code = ["Write a Python function that merges two sorted lists into one sorted list.",
        "Write a C function that reverses a singly linked list in place.",
        "Implement binary search in Rust over a slice of i32, returning Option<usize>.",
        "Write a SQL query that returns the top 3 customers by total order value per country.",
        "Write a Python class implementing an LRU cache with get and put.",
        "Write a JavaScript debounce function with a cancel method.",
        "Write a Go function that counts word frequencies in a string and returns the top N.",
        "Explain what this does and fix the bug: def avg(xs): return sum(xs) / len(xs) if xs else None; print(avg([]) + 1)"]
prose = ["Explain how a hash table handles collisions, in two paragraphs.",
         "Write a short story opening about a lighthouse keeper who finds a letter.",
         "Summarise the causes of the First World War in about 150 words.",
         "Describe the water cycle to a ten-year-old.",
         "Compare renting and buying a home; give three points each."]
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "search_files", "description": "Search files by glob pattern",
          "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}}]
toolq = ["What is the weather in Lisbon in celsius?", "Find all Python files under src.", "Is it raining in Oslo right now?"]
longq = [(3000, 11), (9000, 12), (20000, 13)]
jobs = []
for q in code: jobs.append(("code", {"messages": [{"role": "user", "content": q}]}))
for q in prose: jobs.append(("prose", {"messages": [{"role": "user", "content": q}]}))
for q in toolq: jobs.append(("tool", {"messages": [{"role": "user", "content": q}], "tools": tools}))
for n, sd in longq:
    jobs.append(("long", {"messages": [{"role": "user", "content": "Here is a job log.\n" + filler(n, sd) +
                                         "\nWhich record number comes last, and what is the log about? Answer briefly."}]}))
def png(w=224, h=224):   # a red disc on white with a blue bar under it, no library needed
    rows = b""
    for y in range(h):
        row = b"\x00"
        for x in range(w):
            if (x - 112) ** 2 + (y - 90) ** 2 < 60 ** 2: row += b"\xe0\x20\x20"
            elif 170 < y < 200 and 30 < x < 194: row += b"\x20\x40\xd0"
            else: row += b"\xff\xff\xff"
        rows += row
    def ch(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(rows)) + ch(b"IEND", b"")
if mode == "text":
    url_img = "data:image/png;base64," + base64.b64encode(png()).decode()
    jobs.append(("picture", {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url_img}},
        {"type": "text", "text": "Describe this picture: what shapes and colours do you see?"}]}]}))
res = []
for i, (kind, body) in enumerate(jobs, 1):
    body.update({"model": "x", "max_tokens": 1 if mode == "ids" else 120, "temperature": 0.0,
                 "chat_template_kwargs": {"enable_thinking": False}})
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    m = d["choices"][0]["message"]
    res.append({"kind": kind, "prompt_tokens": d.get("usage", {}).get("prompt_tokens"), "text": m.get("content") or "",
                "tool_calls": m.get("tool_calls")})
    print(i, kind, d.get("usage", {}).get("prompt_tokens"), (m.get("content") or str(m.get("tool_calls")))[:70].replace("\n", " "), flush=True)
if outp: json.dump(res, open(outp, "w"), indent=1)
