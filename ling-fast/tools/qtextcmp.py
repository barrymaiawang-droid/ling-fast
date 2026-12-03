import json, sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
def norm(x):
    if x["tool_calls"]: return json.dumps([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in x["tool_calls"]], sort_keys=True)
    return x["text"]
same=0
for i,(x,y) in enumerate(zip(a,b),1):
    tx,ty=norm(x),norm(y); eq=tx==ty; same+=eq
    k=0
    while k<min(len(tx),len(ty)) and tx[k]==ty[k]: k+=1
    print(i, x["kind"], x["prompt_tokens"], "SAME" if eq else f"differs after {k} of {len(tx)} chars")
print("same:", same, "of", len(a))
