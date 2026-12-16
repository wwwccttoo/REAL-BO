"""Use of the retrieval tool in the agent runs: queries that returned passages per iteration, and passages
read per run, counted from the transcripts (a passage is one numbered result of a query).

    python analysis/retrieval_usage.py
"""
import os, re, json
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
HEADER = re.compile(r'^\[(\d+)\]\s+(.+?)\s+\((?:score|rrf)[^)\n]*\)\s*$', re.M)
for problem in ['plasma', 'cavity', 'control']:
    for cond in ['HNSW_K10', 'HNSW_K20', 'HRRRF_K10', 'HRRRF_K20']:
        q = []; p = []; per_query = []
        for s in range(1, 21):
            res = json.load(open(os.path.join(ROOT, problem, 'results', cond, f'seed{s:02d}.json')))
            nq = npass = 0
            for line in open(os.path.join(ROOT, 'transcripts', problem, cond, f'seed{s:02d}.jsonl')):
                for b in json.loads(line)['content']:
                    if b['type'] == 'tool_result':
                        n = len(HEADER.findall(b['text']))
                        if n: nq += 1; npass += n; per_query.append(n)
            q.append(nq / res['n_iterations']); p.append(npass)
        pq = np.array(per_query)
        print(f'{problem:8s}{cond:10s} queries with passages per iteration {np.mean(q):.1f}   passages per run {np.mean(p):.0f}'
              f'   passages per query: median {np.median(pq):.0f}, middle half {np.percentile(pq, 25):.0f}-{np.percentile(pq, 75):.0f}')
