#!/usr/bin/env python3
"""mkvocab.py OUT [N] : token ids by frequency over local code and prose (seed list for LINGFAST_DRAFT_VOCAB)."""
import os, sys, collections
sys.path.insert(0, os.path.expanduser("~/ling-fast/engine/tools"))
import strata_tokenizer as ST
tk = ST.Tokenizer.from_dir(os.path.expanduser("~/models/Ling-3.2-air-Maya-GGUF/maya-ling/tokenizer"))
out, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 65536
ext = {".py", ".js", ".ts", ".tsx", ".c", ".h", ".cpp", ".hpp", ".cu", ".go", ".rs", ".java", ".sh", ".md", ".txt", ".json", ".html", ".css", ".sql", ".yml", ".toml", ".rst"}
roots = [os.path.expanduser(p) for p in ("~/ling-fast/engine/src", "~/ling-fast/engine/docs", "~/ling-fast/engine/tools", "~/ling-fast/engine/tests", "/usr/lib/python3*/", "/usr/share/doc")]
import glob
cnt = collections.Counter(); per = collections.Counter(); total = 0; budget = 12_000_000
for r in roots:
    for root in glob.glob(r):
        for d, _, fs in os.walk(root):
            if "site-packages" in d or "__pycache__" in d: continue
            for f in fs:
                e = os.path.splitext(f)[1]
                if e not in ext and not d.startswith("/usr/share/doc"): continue
                if per[e] > budget // 6: continue
                p = os.path.join(d, f)
                try:
                    if os.path.getsize(p) > 400_000: continue
                    s = open(p, encoding="utf-8").read()
                except Exception: continue
                per[e] += len(s); total += len(s)
                cnt.update(tk.encode(s))
        if total > budget: break
ids = [i for i, _ in cnt.most_common(N)]
open(out, "w").write("\n".join(map(str, ids)) + "\n")
tot = sum(cnt.values()); 
for k in (4096, 8192, 16384, 32768, 65536):
    print(k, "covers %.4f" % (sum(c for _, c in cnt.most_common(k)) / tot))
print("chars", total, "tokens", tot, "distinct", len(cnt), dict(per.most_common(8)))
