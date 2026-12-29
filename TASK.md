# Task 3: seeds 1 and 2 for the two short ImageNet-1k rows

**Batch B48. 15 runs in two Kaggle TPU sessions, about 1.6 and 3.5 hours. Not yet run.**

## Goal

Give the rows "ViT-S/8, ImageNet-1k" and "ViT-B/8, ImageNet-1k" of Table 1 (64 px, 5 epochs, batch 4,096 as a 16x
scale-up) three seeds for every method they have.

## Why

Reviewers ask for standard deviations on every row. These two rows have one seed for most methods, and their margins
(1.1 and 1.7 points) are small enough that a reader will want to see the spread.

## Where it stands

Nearest-neighbour accuracy in percent (prototypes in use), from batches B23, B32 and B35:

| Row | Standard | Ours | No scaling | Fixed .5 | Fixed .8 | SK |
|---|---|---|---|---|---|---|
| ViT-S/8, 1 seed each | 1.9 (108, partial) | 3.0 (349) | 1.9 (738) | 2.4 (336) | 2.5 (264) | 1.7 (1,451) |
| ViT-B/8 | 0.3 (3, dominant), 1 seed | 2.0 (294 and 304), 2 seeds | not run | not run | not run | not run |

The earlier ViT-S runs of the standard rule and ours came from a Colab A100 (B23); the alternatives and the ViT-B
runs came from the Kaggle TPU (B35). The new seeds all run on the TPU.

## The runs

Both scripts were built by `training/tpu/build_b48_b50.py` from `kaggle_in1k_b35f.py`, the script that ran end to end
as B35. Only the run list differs. They compile and the difference from B35 was checked line by line, but they have
not been run.

| Session | Script | Runs | Time |
|---|---|---|---|
| a | `training/tpu/kaggle_in1k_b48a.py` | ViT-S: standard and ours with seeds 1 and 2; SK, fixed 0.5, fixed 0.8, no scaling with seed 1 (8 runs) | about 1.6 h |
| b | `training/tpu/kaggle_in1k_b48b.py` | ViT-B: standard with seeds 1 and 2, ours with seed 2; ViT-S: SK, fixed 0.5, fixed 0.8, no scaling with seed 2 (7 runs) | about 3.5 h |

In B35 one epoch took about 1,000 s for ViT-S and 2,240 s for ViT-B, each on its own chip. Session b has seven runs
for eight chips, which the launcher allows.

Run session a first: it is short and covers the two methods that matter most on the ViT-S row.

## How to run a script on the Kaggle TPU

Needed once: a Kaggle account that has accepted the rules of the competition `imagenet-object-localization-challenge`,
and in that account a finished notebook that holds the prepared ImageNet-1k arrays (64 px, 16.4 GB). The notebook
used so far is called `dino-in1k-prep64`. If it is missing, create it first: a CPU-only script notebook with
`training/tpu/kaggle_in1k_prep64.py`, the competition attached, internet on, "Save & Run All". It takes a few hours.

For each session:

1. On kaggle.com choose Create, New Notebook, then File, Editor Type, Script. Paste the whole script.
2. In Settings set Accelerator to **TPU v5e-8** and turn **Internet on**. Keep the notebook private.
3. Under Input add the competition `imagenet-object-localization-challenge`, and under Notebooks add the output of
   your `dino-in1k-prep64` notebook.
4. Press Save Version and choose **Save & Run All (Commit)**. The session then runs without the browser.
5. The session may wait in the queue for a long time (the last one waited 47 hours). It needs no attention.
6. When it has finished, open the version, go to Logs, and download the log. Save it as the file name given below.

The log is readable only after the session ends. A good session ends with `SESSION END ok`, and prints one line per
run that starts with `ROW` and holds the name, `knn`, `lin`, `nproto`, `top`, `Hind` and `max_top` of the run.

A session uses TPU quota for as long as it runs (20 hours per week). It stops itself after 8.5 hours at the latest.
The sessions cannot be resumed: a run that did not finish has to be run again.

Save the logs as `results/logs/kaggle_b48a_stdout.txt` and `results/logs/kaggle_b48b_stdout.txt`.

To list the runs of a finished session:

```bash
grep -a "ROW " results/logs/kaggle_b48a_stdout.txt | sed 's/.*ROW //' | python3 -c "
import sys, json
for l in sys.stdin:
    r = json.loads(l); print(r['name'], 'kNN %.2f' % (100 * r['knn']), 'linear %.2f' % (100 * r['lin']), 'prototypes', r['nproto'], 'max top', round(r['max_top'], 2), 'Hind', r['Hind'])"
```

## How to label a run

Take the run's final values. It is

- **dominant** if its largest prototype share (`top`, taken over all epochs) reaches 0.9,
- **uniform** if its mean normalised entropy (`Hind`) is above 0.8,
- **partial** if it uses fewer prototypes (`nproto`) than the row's cut-off,
- **healthy** otherwise.

Report each run by what it shows. Nothing is scored against a prediction.

The cut-offs are **214 prototypes** for ViT-S/8 and **206** for ViT-B/8.

## Done when

Both logs are in `results/logs/` and the two rows of Table 1 show three-seed means.

## Putting the result into the paper

The paper and supplement are kept outside this repository.

1. **Table 1** shows the mean over seeds for each method, with the state mark of the runs (D, P, U or the diverged
   mark). Replace the row's cells with the new means and recompute its last column (ours minus standard).
2. **Table 1's two summary rows** (rows not healthy, largest shortfall from the best) and the sentences in section 7.1
   that quote them (best mean rank, "within a point of the best on 8 of the 11 rows", "never more than 1.4 points
   behind", "trails by up to 3.5 points", the range of gains) must be recomputed. The script
   `analysis/apply_c100.py` shows how the last update did this.
3. **Supplement, Appendix E**: update the row in the full version of Table 1 (linear accuracy, prototype range, number
   of seeds) and add the per-seed values and standard deviations to the paragraph on seed spread. Add the batch to the
   list of experiments in Appendix D and raise the run count.
4. Run `python3 analysis/table1_checker.py <path to body.tex>` and compare its counts with the sentence in section 7.2
   ("all 36 confident verdicts ... twelve of the 13 at risk cells collapse").
5. Rebuild. The Conclusion must still end on page 7. That page has no spare lines, so added words need an equal cut.
6. Standard deviations stay in the supplement; the main text only mentions them.
