# What is left

One branch per task. Each branch has a `TASK.md` at its root with the goal, the reason, the steps and the time
needed, and holds the scripts the task uses. `HANDOVER.md` explains the project and the findings so far.

```bash
git fetch origin
```

```bash
git checkout todo/in100-vits-seeds
```

| # | Branch | What | Runs | Where | Time |
|---|---|---|---|---|---|
| 1 | `todo/in100-vits-seeds` | Seeds 1 and 2 for the two ViT-S ImageNet-100 rows of Table 1 | 19 (1 of 20 done) | Colab GPU | about 3.3 h per run on a T4, 1.6 h on an L4 |
| 2 | `todo/real16k-seeds` | More seeds for the real batch of 16,384 on ImageNet-1k | 8 | Kaggle TPU v5e-8 | one session, about 6 h |
| 3 | `todo/in1k-seeds` | Seeds 1 and 2 for the two short ImageNet-1k rows of Table 1 | 15 | Kaggle TPU v5e-8 | two sessions, about 1.6 h and 3.5 h |
| 4 | `todo/in100-vitb-seeds` | Seeds for the ViT-B ImageNet-100 row of Table 1 | 10 | Colab TPU v5e-1 | about 1.9 h per run |
| 5 | `todo/paper-polish` | Use of AI statement, anonymity, references, small presentation fixes | none | the paper | an afternoon |

## Order

1 is under way (one run done) and costs the least. 2 answers the objection reviewers raise most often (only two seeds of the
real large-batch run). 3 and 4 complete the standard deviations for every row of Table 1. 5 does not depend on any
run and can be done at any time before submission.

Tasks 2 and 3 together need about 11 TPU hours; the weekly Kaggle allowance is 20, of which 9.4 were used in the
week ending 2 January 2027.

## When a task is done

1. Put the session log or result file in `results/logs/`.
2. Add a short entry to `notes/FINDINGS.md`: date, batch, a table of the runs, and what the result shows.
3. Update the paper (kept outside this repository) as the task's `TASK.md` describes, then rerun
   `python3 analysis/table1_checker.py <path to the paper's body.tex>` to confirm the counts quoted in the text.
4. Merge the branch into `main` and delete it.
