"""Automatic rules for the Parameter-Space Alignment Score (PSAS).

Passage-level PSAS:  PSAS(p) = sum_i delta_i(p) * w_i(p), where delta_i(p) = 1 if a numerical value of
design variable v_i appears in passage p, and
    w_i = 2    if a value of v_i appears in a sentence with prescriptive wording,
    w_i = 1.5  else if a value of v_i lies within the bounds [l_i, u_i],
    w_i = 1    otherwise.
Detection is by regular expressions on the full text of a retrieved passage (`score_passage`). The
results for the plasma runs are in rule_based_plasma_runs.json, and the result for each annotated passage
is in annotated_passages.json (field `rule_based`).
"""
import os, re, json, glob, hashlib
import numpy as np

NUM = r'(-?\d+(?:\.\d+)?)'
PRESCRIPTIVE = re.compile(
    r'\b(optim(?:al|um|ized|ised)|best|lowest|highest|minimum energy|maximum (?:yield|efficiency|production)|'
    r'recommend(?:ed|s)?|should be|tuning rule|is preferred|most efficient)\b', re.I)

def sentences(text):
    return [s for s in re.split(r'(?<=[.!?;])\s+|\n+', text) if s.strip()]

# Each variable: list of (regex with one numeric group, context regex or None, unit->factor fn), bounds
def _f(x): return float(x)
END = r'(?=\s*(?:s\b|sec\b|seconds?\b|min\b|minutes?\b|h\b|[,;.)\]]|and\b|$))'   # number must end the expression (optionally with a time unit)
PROBLEMS = {
 'plasma': {
   'current':  dict(bounds=(20, 70),   pats=[(re.compile(NUM + r'\s*mA\b'), None, _f)]),
   'gap':      dict(bounds=(2, 15),    pats=[
       (re.compile(NUM + r'\s*mm\b'), re.compile(r'\bgap\b|inter-?electrode|electrode (?:distance|spacing|separation)|discharge (?:gap|distance)|distance between (?:the )?electrodes|\bg\d?\s*=', re.I), _f),
       (re.compile(NUM + r'\s*cm\b'), re.compile(r'\bgap\b|inter-?electrode|electrode (?:distance|spacing|separation)|discharge (?:gap|distance)|distance between (?:the )?electrodes', re.I), lambda x: float(x) * 10.0)]),
   'flow':     dict(bounds=(0.5, 7.0), pats=[
       (re.compile(NUM + r'\s*(?:slm\b|slpm\b|lpm\b|l\s*n?\s*/\s*min\b|l\s*n?\s*min\s*\S{0,2}\s*1\b)', re.I), None, _f),
       (re.compile(NUM + r'\s*sccm\b', re.I), None, lambda x: float(x) / 1000.0)]),
   # oxygen fraction: the percentage must stand next to O2 / oxygen (within 25 characters), not merely in the same sentence
   'O2':       dict(bounds=(0, 20.95), pats=[
       (re.compile(NUM + r'\s*%\s*(?:of\s+)?(?:vol\.?\s*)?(?:O\s?2\b|oxygen)', re.I), None, _f),
       (re.compile(r'(?:O\s?2|oxygen)\s*(?:fraction|content|concentration|percentage|ratio)?\s*(?:of|was|is|=|:|at)?\s*(?:about|around|approximately)?\s*' + NUM + r'\s*%', re.I), None, _f)]),
 },
 'cavity': {
   'wall_coeff': dict(bounds=(-0.65, 0.65), pats=[(re.compile(r'\ba\s?_?\{?[1-4]\}?\s?,?\s?[RL]?\s*=\s*' + NUM + END), re.compile(r'wall', re.I), _f)]),
   'Lambda':     dict(bounds=(-0.75, 0.75), pats=[
       (re.compile(r'(?:speed ratio|velocity ratio)\s*(?:=|of|is|was)?\s*(?:Λ|\\?Lambda)?\s*=?\s*' + NUM + END, re.I), re.compile(r'\blids?\b', re.I), _f),
       (re.compile(r'(?:Λ|\\?Lambda)\s*=\s*' + NUM + END), re.compile(r'speed ratio|velocity ratio|lid (?:speed|velocit)|two lids|both lids', re.I), _f)]),
 },
 'control': {
   'Kp':    dict(bounds=(1e-4, 0.5), pats=[
       (re.compile(r'\bK\s?_?\{?[pcPC]\}?\d?\s*=\s*' + NUM + END), None, _f),
       (re.compile(r'\bK\s*=\s*' + NUM + END), re.compile(r'controller (?:parameters|gain|settings)', re.I), _f),
       (re.compile(r'(?:proportional|controller) gain\s*(?:of|is|was|=)\s*(?:about|approximately)?\s*' + NUM + END, re.I), None, _f)]),
   'tau_i': dict(bounds=(1, 100),    pats=[
       (re.compile(r'(?:τ|tau|T|t)\s?_?\{?[iI]\}?\s*=\s*' + NUM + END), None, _f),
       (re.compile(r'(?:integral|reset) time\s*(?:of|is|was|=)\s*(?:about|approximately)?\s*' + NUM + r'(?=\s*(?:s\b|sec\b|seconds?\b|min\b|minutes?\b))', re.I), None, _f),
       (re.compile(r'\bt\s?i\s+' + NUM + r'\s*s\b'), None, _f)]),
 },
}

def score_passage(text, spec):
    """Return (psas, {var: weight}, n_numeric_mentions)."""
    w = {}; n_mentions = 0
    for var, d in spec.items():
        lo, hi = d['bounds']; best = 0.0
        for sent in sentences(text):
            for pat, ctx, conv in d['pats']:
                if ctx is not None and not ctx.search(sent):
                    continue
                for m in pat.finditer(sent):
                    try: val = conv(m.group(1))
                    except Exception: continue
                    n_mentions += 1
                    if PRESCRIPTIVE.search(sent): cand = 2.0
                    elif lo <= val <= hi:        cand = 1.5
                    else:                        cand = 1.0
                    best = max(best, cand)
        if best > 0: w[var] = best
    return sum(w.values()), w, n_mentions

RUNLOG = re.compile(r'^\s*(?:\[(?:Eval|Save|Oracle|Suggest|BO)\]|=== ?ITER|Picking idx|Data points|Best J|Best obj|Best cond|Init method|Config\s*:|Dim / params|\s*It\s+a1L|\s*#\s+Kp1|Candidates?\b.*:|Iteration \d+)', re.M)
HEADER = re.compile(r'^\[(\d+)\]\s+(.+?)\s+\((?:score|rrf)[^)\n]*\)\s*$', re.M)

def tool_results(path):
    for line in open(path, errors='ignore'):
        line = line.strip()
        if not line.startswith('{'): continue
        try: d = json.loads(line)
        except Exception: continue
        m = d.get('message', d)
        c = m.get('content') if isinstance(m, dict) else None
        if not isinstance(c, list): continue
        for b in c:
            if isinstance(b, dict) and b.get('type') == 'tool_result':
                cc = b.get('content')
                if isinstance(cc, list): cc = ' '.join(x.get('text', '') for x in cc if isinstance(x, dict))
                yield str(cc)

def passages(path):
    """All retrieved passages (one per numbered result) in a transcript, in order, with paper name."""
    out = []
    for t in tool_results(path):
        hs = list(HEADER.finditer(t))
        for k, h in enumerate(hs):
            end = hs[k + 1].start() if k + 1 < len(hs) else len(t)
            body = t[h.end():end]
            cut = RUNLOG.search(body)          # output of other commands run in the same tool call (BO evaluation, status table)
            if cut: body = body[:cut.start()]
            out.append((h.group(2).strip(), body.strip()))
    return out
