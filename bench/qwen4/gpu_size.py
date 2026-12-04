import sys, re, collections
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
exp = collections.Counter(); other = collections.Counter(); emb = 0
for t in r.tensors:
    n, b = t.name, int(t.n_bytes)
    m = re.match(r"blk\.(\d+)\.", n)
    if n.startswith("token_embd") or "per_layer_token_embd" in n: emb += b; continue
    if m and "_exps" in n: exp[int(m.group(1))] += b
    elif m: other[int(m.group(1))] += b
    else: other[-1] += b
G=2**30
print(f"token_embd (CPU) {emb/G:.2f} GiB; non-layer (output etc.) {other[-1]/G:.2f} GiB")
print(f"dense per layer: sum {sum(v for k,v in other.items() if k>=0)/G:.2f} GiB (incl. MTP blk.40 {other.get(40,0)/G:.2f})")
print(f"experts per layer: min {min(exp.values())/G:.3f} max {max(exp.values())/G:.3f} GiB, layers {len(exp)} (MTP blk.40 {exp.get(40,0)/G:.3f})")
for nc in range(30,41):
    gpu = other[-1] + sum(v for k,v in other.items() if k>=0 and k<40) + sum(v for k,v in exp.items() if k>=nc and k<40)
    print(f"NCMOE {nc}: weights on GPU {gpu/G:.2f} GiB")
