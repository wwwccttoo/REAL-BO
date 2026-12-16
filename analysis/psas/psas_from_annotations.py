"""Parameter-Space Alignment Score from the annotated sample of retrieved passages.

annotated_passages.json holds 120 passages per problem, drawn at random from the passages retrieved in the
runs of the paper. For each design variable (or group of variables of the same kind) a label says whether
the passage reports a numerical value of it: "presc" (value in a prescriptive statement, weight 2),
"in" (value inside the bounds, weight 1.5), "out" (value outside the bounds, weight 1) or "none" (0).
The passage text is cut to its first 300 characters here; the labels were assigned on the full passage.

    python analysis/psas/psas_from_annotations.py
"""
import os, json, math
W = {'presc': 2.0, 'in': 1.5, 'out': 1.0, 'none': 0.0}
HERE = os.path.dirname(os.path.abspath(__file__))

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

data = json.load(open(os.path.join(HERE, 'annotated_passages.json')))
for problem in ['plasma', 'cavity', 'control']:
    rows = [d for d in data if d['problem'] == problem]
    labels = [{k: v for k, v in d['labels'].items() if v in W} for d in rows]
    score = [sum(W[v] for v in l.values()) for l in labels]
    n = len(rows); k = sum(s > 0 for s in score); presc = sum(any(v == 'presc' for v in l.values()) for l in labels)
    lo, hi = wilson(k, n)
    print(f'{problem:8s} n={n}  mean PSAS {sum(score) / n:.2f}  passages with a value {k} ({100 * k / n:.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)'
          f'  with a prescriptive statement {presc} ({100 * presc / n:.0f}%)')
    if problem == 'control':
        cats = {}
        for d in rows: cats[d['tuning_rule_category']['cat']] = cats.get(d['tuning_rule_category']['cat'], 0) + 1
        rule = cats['rule_ultimate'] + cats['rule_other']; any_ = rule + cats['value']; usable = cats['value'] + cats['rule_ultimate']
        print(f"         classification by reading: value {cats['value']}, rule in K_u and T_u only {cats['rule_ultimate']}, "
              f"rule in other quantities {cats['rule_other']}, none {cats['none']}")
        for name, k_ in [('tuning rule as a formula', rule), ('value or rule', any_), ('value or rule the agent can evaluate', usable)]:
            lo, hi = wilson(k_, n)
            print(f'         {name}: {k_} ({100 * k_ / n:.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)')
    # regular-expression rules against the labels, per passage and variable
    tp = fp = fn = 0; det = 0
    for d, l in zip(rows, labels):
        rule = set(d['rule_based']['weights']); truth = {k_ for k_, v in l.items() if v != 'none'}
        tp += len(rule & truth); fp += len(rule - truth); fn += len(truth - rule); det += bool(rule) and bool(truth)
    prec = f'{tp / (tp + fp):.2f}' if tp + fp else 'n/a'; rec = f'{tp / (tp + fn):.2f}' if tp + fn else 'n/a'
    print(f'         regular-expression rules against the labels: precision {prec}, recall {rec} '
          f'({tp} true, {fp} false detections, {fn} missed); {det} of {k} passages with a value detected')
