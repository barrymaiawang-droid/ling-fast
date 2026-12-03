import json,sys,time,urllib.request,hashlib
port=int(sys.argv[1])
for q in ["请用中文详细解释哈希表如何处理冲突，分三段说明。","用中文写一篇关于秋天的短文，大约三百字。"]:
    b={"model":"x","messages":[{"role":"user","content":q}],"max_tokens":300,"temperature":0.0,"chat_template_kwargs":{"enable_thinking":False}}
    t=time.time();d=json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600).read());el=time.time()-t
    x=d["choices"][0]["message"].get("content") or ""
    print("zh",hashlib.sha1(x.encode()).hexdigest()[:12],d["usage"]["completion_tokens"],"%.1f tok/s"%(d["usage"]["completion_tokens"]/el))
