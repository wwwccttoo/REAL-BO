"""Cavity flow: when the agent stopped selecting iteration by iteration, and the size of its context.

A run is counted as changed at the first tool call of its first session that is
  - the launch of a sub-agent ("delegation"), or
  - a shell command that evaluates inside a loop, that suggests and evaluates in one command, or that
    returns more than one evaluation ("scripted").
The context of a message is the number of input tokens of the request that produced it
(field `context_tokens` of the assistant messages).

    python analysis/cavity_agent_behaviour.py
"""
import os, re, json, collections
import numpy as np
TR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'transcripts', 'cavity')
LOOP = re.compile(r'\b(for|while)\b[^\n]*;?\s*do\b')

def run(cond, seed):
    n_eval = 0; change = None; end_ctx = None; pending = {}
    for line in open(os.path.join(TR, cond, f'seed{seed:02d}.jsonl')):
        r = json.loads(line); first = r['session'] == 1
        if r['role'] == 'assistant':
            ctx = r.get('context_tokens')
            if ctx and first: end_ctx = ctx
            for b in r['content']:
                if b['type'] != 'tool_use': continue
                cmd = (b['input'] or {}).get('command', '') if b['name'] == 'Bash' else ''
                pending[b['id']] = (cmd, ctx, n_eval)
                if change is None and first and b['name'] in ('Agent', 'Task'): change = (n_eval + 1, ctx, 'delegation')
                if change is None and 'evaluate' in cmd and LOOP.search(cmd): change = (n_eval + 1, ctx, 'scripted')
        else:
            for b in r['content']:
                if b['type'] != 'tool_result': continue
                k = len(re.findall(r'\[Eval\]', b['text'])); p = pending.get(b['tool_use_id'])
                if change is None and p and (k >= 2 or (k >= 1 and re.search(r'\bsuggest\b', p[0]) and re.search(r'\bevaluate\b', p[0]))):
                    change = (p[2] + 1, p[1], 'scripted')
                n_eval += k
    return change, end_ctx

allc = []
for cond in ['NoRAG_K10', 'NoRAG_K20', 'HNSW_K10', 'HNSW_K20', 'HRRRF_K10', 'HRRRF_K20']:
    res = [run(cond, s) for s in range(1, 21)]
    ch = [c for c, _ in res if c]; kinds = collections.Counter(c[2] for c in ch)
    print(f'{cond:10s} runs with a change: {len(ch):2d} of 20 {dict(kinds)}   context at the end of the first session, median: {np.median([e for _, e in res if e]):,.0f} tokens')
    if cond.startswith('H'): allc += ch
it = [c[0] for c in allc]
print(f'retrieval conditions: {len(allc)} of 80 runs ({dict(collections.Counter(c[2] for c in allc))}); '
      f'iteration of the change: median {np.median(it):.0f}, interquartile range {np.percentile(it, 25):.0f}-{np.percentile(it, 75):.0f}; '
      f'context at the change, median: {np.median([c[1] for c in allc if c[1]]):,.0f} tokens')
