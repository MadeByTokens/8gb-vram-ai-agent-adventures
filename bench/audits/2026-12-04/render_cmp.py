# Renders Qwen's and Unsloth's Qwen4 chat templates on the same conversations and counts differences.
# The {% generation %} tag (training loss mask) is treated as a plain scope.
import sys, jinja2, itertools
from jinja2 import nodes
from jinja2.ext import Extension
class Gen(Extension):
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Scope(body, lineno=lineno)

def rx(m): raise ValueError(m)
def load(p):
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Gen, jinja2.ext.loopcontrols])
    env.globals["raise_exception"] = rx
    env.globals["strftime_now"] = lambda f: "2026-12-04"
    return env.from_string(open(p).read())
import jinja2.sandbox
a, b = load(sys.argv[1]), load(sys.argv[2])
tools = [{"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
convs = {
 "plain": [{"role":"system","content":"sys"},{"role":"user","content":"hi"},{"role":"assistant","content":"hello","reasoning_content":"think a"},{"role":"user","content":"again"}],
 "noreason": [{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":"again"}],
 "tools": [{"role":"user","content":"read x"},{"role":"assistant","content":"","reasoning_content":"need file","tool_calls":[{"type":"function","function":{"name":"read","arguments":{"path":"x"}}}]},{"role":"tool","content":"data"},{"role":"assistant","content":"done","reasoning_content":"ok"},{"role":"user","content":"thanks"}],
}
n=0; bad=0
for (cn,msgs), eff, pt, agp, tl in itertools.product(convs.items(), [None,"xhigh","high","low","off"], [None,True,False], [True,False], [None,tools]):
    kw = dict(messages=msgs, add_generation_prompt=agp, bos_token="", eos_token="<|im_end|>")
    if eff is not None: kw["reasoning_effort"]=eff
    if pt is not None: kw["preserve_thinking"]=pt
    if tl: kw["tools"]=tl
    ra = rb = None
    try: ra = a.render(**kw)
    except Exception as e: ra = "EXC:"+str(e)
    try: rb = b.render(**kw)
    except Exception as e: rb = "EXC:"+str(e)
    n+=1
    if ra!=rb:
        bad+=1
        if bad<=3: print("DIFF", cn, eff, pt, agp, bool(tl)); print(repr(ra[-300:])); print(repr(rb[-300:]))
print(f"{n} renders, {bad} differ")
print("sample (effort off, plain, generation prompt):"); kw=dict(messages=convs["plain"],add_generation_prompt=True,reasoning_effort="off"); print(a.render(**kw)[-200:])
