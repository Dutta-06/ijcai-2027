# What is left

All remaining work is seed runs, plus a checklist for the paper. Each task has its own branch with a `TASK.md` at its
root (goal, reason, current numbers, where it runs, exact steps, how to label the results and how to put them into
the paper) and the scripts it uses. `HANDOVER.md` explains the project and the findings so far.

```bash
git fetch origin
```

```bash
git checkout todo/k48-seeds
```

| # | Branch | What | Runs | Where | Time |
|---|---|---|---|---|---|
| 0 | `todo/k48-seeds` | Seeds 1 and 2 at the momenta of 48x and 64x (ours against a fixed centre momentum of 0.5) | 8 | RTX 4060 | about 3 h |
| 1 | `todo/in100-vits-seeds` | Seeds for the two ViT-S ImageNet-100 rows of Table 1 | 9 + 10 | RTX 4060 (9) and Kaggle GPU (10) | 4060: about 3 h per run, to be timed; Kaggle: three sessions, about 18 h of quota |
| 2 | `todo/real16k-seeds` | More seeds for the real batch of 16,384 on ImageNet-1k | 8 | Kaggle TPU | one session, about 6 h |
| 3 | `todo/in1k-seeds` | Seeds for the two short ImageNet-1k rows of Table 1 | 15 | Kaggle TPU | two sessions, about 1.6 h and 3.5 h |
| 4 | `todo/in100-vitb-seeds` | Third seed of the standard rule and ours on the ViT-B ImageNet-100 row | 2 (+8 optional) | RTX 4060 | 5 to 10 h per run, to be timed |
| 5 | `todo/paper-polish` | Use of AI statement, anonymity, references, small presentation fixes | none | the paper | an afternoon |

## Schedule

**RTX 4060, now, one task after another in the same work folder:**
1. Task 0 (about 3 h). It backs a claim in the main text that rests on one seed.
2. Task 1, local part: nine ViT-S runs with LAMB. The first three complete the LAMB row for the standard rule and ours.
3. Task 4: two ViT-B runs.

**Kaggle, from Saturday 2 January 2027, when the weekly quota resets:**
- GPU (45 h a week, at most two sessions at once, no queue): Task 1, sessions a and b side by side, then c.
- TPU (20 h a week, sessions can wait a day or two in the queue): Task 2 first, then Task 3 session a, then session b.
  About 11 TPU hours in all.

**Any time:** Task 5.

No run is planned on two machines. If you move a run, check that its name does not appear in another task's list.

## Status of the scripts

Every script was built from one that already ran end to end, and its worker code is unchanged:

| Script | Built from | Checked |
|---|---|---|
| `training/local/local_b51_cifar_k48_k64.py` | the Colab CIFAR seed script | one full run on a CPU with a truncated dataset |
| `training/local/local_b47_in100_vits.py` | the Colab ImageNet-100 seed script | compiles; worker identical to the Colab script's |
| `training/local/local_b49_vitb.py` | wraps the TPU worker in its CUDA mode | two full runs and a restart on a CPU with a tiny made-up dataset |
| `training/gpu/kaggle_dino_b47k{a,b,c}.py` | the Colab ImageNet-100 seed script | compiles; worker identical to the Colab script's |
| `training/tpu/kaggle_in1k_b48a.py`, `b48b.py`, `b50.py` | the scripts that ran as B35 and B44 | compiles; differs from its source only in the run list |

None has run on its target machine yet, so check the first epochs of each.

## When a task is done

1. Put the log and the result file in `results/logs/`.
2. Add a short entry to `notes/FINDINGS.md`: date, batch, a table of the runs, and what the result shows.
3. Update the paper (kept outside this repository) as the task's `TASK.md` describes, then rerun
   `python3 analysis/table1_checker.py <path to the paper's body.tex>` to confirm the counts quoted in the text.
4. Merge the branch into `main` and delete it.
