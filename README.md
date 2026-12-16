# REAL-BO: code, results and agent transcripts

Material for the manuscript on REAL-BO (retrieval-enhanced agent-in-the-loop Bayesian optimization) by
K. Shao, G. Makrygiorgos, T. Zhang, X. Pei and A. Mesbah: the code of the three case studies, the results of the
420 optimization runs, the transcripts of the 360 agent runs, and the scripts behind the statistics,
tables and figures of the paper.

## Contents

```
plasma/      plasma reactor (4 variables): BO loop, DNN surrogate, retrieval pipelines
cavity/      obstacle cavity flow (9 variables): BO loop, flow simulator, retrieval pipelines
control/     controller tuning (4 variables): BO loop, plant simulation, retrieval pipelines
             each with results/<condition>/seedNN.json, one JSON file per run
transcripts/ one JSON-lines file per agent run: transcripts/<problem>/<condition>/seedNN.jsonl;
             runs.csv summarizes them
analysis/    scripts and data behind the numbers, tables and figures
requirements.txt
```

Conditions: `PureBO`, and `NoRAG`, `HNSW`, `HRRRF` at `K10` and `K20` candidates per iteration.
Each condition has 20 seeds; all conditions of a problem share the Sobol initial points of a seed.

| Problem | Initial points | Iterations | Goal |
|---|---|---|---|
| plasma | 5 | 20 | minimize energy cost (GJ/tN) |
| cavity | 8 | 50 | maximize J |
| control | 5 | 20 | minimize J |

## Reproducing the numbers of the paper

| Script (in `analysis/`) | What it gives |
|---|---|
| `paper_statistics.py` | result tables: means, paired differences, confidence intervals, p-values, values at every iteration |
| `figures.py` | convergence curves and box plots (`paper_figures/` holds the figure files of the paper) |
| `control_long_integral_time.py` | table of long-integral-time selections |
| `appj_plant_characteristics.py` | step response, ultimate gains and period, relative gain array of the plasma-jet model |
| `retrieval_usage.py` | queries per iteration and passages per run |
| `cavity_agent_behaviour.py` | cavity runs: iteration and context size at which the agent stopped selecting iteration by iteration |
| `psas/psas_from_annotations.py` | PSAS, fractions of passages with a value, classification of the control passages, check of the automatic rules |
| `check_objectives.py` | re-evaluates all 7,000 stored plasma and control points with the code of this repository |

Three files hold numbers that were computed on the full text of the retrieved passages, which is not
part of this repository: `psas/rule_based_plasma_runs.json` (automatic PSAS per plasma condition, rules in
`psas/psas_rules.py`), `cavity_passage_topics.json` (cavity passages that mention cavities or the
Reynolds number) and `corpus_statistics.json` (words per chunk).

The cavity objective needs the flow solver; the initial points of a seed are recomputed with
`cavity/simulator/run_cavity.sh ../run_iter.py init --state s.pkl --n_init 8 --seed 1`.

## Result files

The results of a problem are in `<problem>/results/<condition>/seedNN.json`. Each file holds the design points `X`, the objective values `y` (in the units and sign of the paper),
and, where the acquisition optimizer returned a batch, the candidates of every iteration and the index of
the selected one.

## Running the loop

One iteration consists of `suggest` (fit the GP, optimize qNEI for a joint batch of K candidates),
the choice of one candidate, and `evaluate`:

```
cd plasma
python run_iter.py init     --state s.pkl --n_init 5 --seed 1
python run_iter.py suggest  --state s.pkl --cands c.pkl --n 10
python run_iter.py evaluate --state s.pkl --cands c.pkl --idx 3
python run_iter.py status   --state s.pkl
```

`control/run_iter_control_v2.py` takes the same commands; for the cavity flow, call
`cavity/simulator/run_cavity.sh ../run_iter.py ...`. The Pure BO baselines are `plasma/run_pure_bo.py`,
`cavity/run_pure_bo.py` and `control/run_purebo_v2.py`.

In the agent conditions the choice is made by an LLM agent that follows the interface document of its
condition (`<problem>/interface_documents/<condition>.md`). These files are the text the agents read,
taken verbatim from the transcripts (one version per condition, read by all 20 seeds), so they keep the
original wording, including folder names and document counts of the working copy; the indexed corpora
are those of the table below.

## Literature corpora and indices

The corpora consist of published articles and textbooks, which cannot be redistributed. This repository
therefore contains, for each problem,

- `corpus_documents.csv`: the indexed documents (file names as indexed) with their numbers of chunks;
- `index_configs/`: the configuration of each index (embedding model, chunk windows);
- the scripts that build the indices from text files (`build_*.py`) and that query them (`query_*.py`).

| Problem | Documents | Chunks (HNSW index) | Child / parent chunks (HR-RRF index) |
|---|---|---|---|
| plasma | 127 | 13,927 | 13,927 / 4,583 |
| cavity | 140 | 29,581 | 29,581 / 9,792 |
| control | 295 | 68,014 | 68,014 / 22,520 |

To run a retrieval condition, convert your copies of the documents to text, build the indices with the
build scripts (the folder names at the top of each script must be set), and place the index folders next
to the query scripts.

## Transcripts

Each line is one message of an agent session: role, time, model, context size in tokens, and the content
blocks (text, reasoning, tool calls, tool results). The agents were Claude Opus 4.6 (`claude-opus-4-6`)
run as sub-agents of a Claude Code session. The files were prepared as follows.

- Local paths were replaced by paths relative to this repository, and messages of the host program that
  list its tools and settings were removed.
- Each retrieved passage is cut to its source line and the first 300 characters of its text, and the
  parent context of the HR-RRF pipeline is omitted, because the passages are excerpts of copyrighted
  documents. The number of omitted characters is stated.
- A run is the sequence of all sessions that evaluated its state file, in time order (field `session`).

`transcripts/runs.csv` lists, for every run, the number of sessions, the models, and how many of its
iterations have their objective value in the transcript. For the cavity runs:

- 36 of the 120 agent runs consist of more than one session. In 26 of them (all in retrieval conditions)
  the agent itself launched a sub-agent for the remaining iterations. In the other 10 the first session
  ended before iteration 50 and a new session, not started by the agent of that run, continued from the
  same state file.
- In six runs of `HRRRF_K20` some iterations were evaluated by Claude Sonnet 4.6 sub-agents.
- For two runs of `HRRRF_K20` the last iterations are in no session log (seed 6: iterations 48 to 50;
  seed 16: iterations 31 to 50). Their results are in `cavity/results/`.

## PSAS

`analysis/psas/annotated_passages.json` holds the 120 randomly drawn retrieved passages per problem with
their labels and with the result of the automatic rules for the same passage (the text is cut to 300
characters; the labels were assigned on the full passage by an LLM annotator, Claude Fable 5.2).
`psas_rules.py` contains the automatic rules.

## Changes with respect to the code as run

Files were renamed or moved into the three problem folders and local paths were made relative. Entry
points and options that the runs did not use were removed. The result pickles were exported to JSON
without changing a value. The cavity simulator is a snapshot of the Double-Lid-Cavity package (see
`cavity/simulator/UPSTREAM.md`).

## License and citation

The code, result files and analysis scripts are released under the MIT License (see `LICENSE`).
The cavity simulator in `cavity/simulator/` is a snapshot of the Double-Lid-Cavity package, which its
author distributes under the MIT License (see `cavity/simulator/UPSTREAM.md`). The retrieved passages
quoted in the transcripts and in `analysis/psas/annotated_passages.json` are short excerpts of published
documents and remain under the copyright of their publishers.

If you use this material, please cite the manuscript (reference to be added on publication).
