# Task 2: more seeds for the real batch of 16,384 on ImageNet-1k

**Batch B50. 8 runs, one Kaggle TPU session of about 6 hours. Not yet run.**

## Goal

Give the row "ViT-S/8, ImageNet-1k, real batch 16,384" of Table 1 three seeds for every method.

## Why

This row is the only run from DINO's own base batch of 1,024, and the first thing reviewers attack: "The only genuine
large-batch evidence is one configuration, two seeds." A third seed of the standard rule and ours, and three seeds of
the alternatives, is the most that the available hardware can add to it.

## Where it stands

Batch B44 (`training/tpu/kaggle_in1k_b44.py`, log `results/logs/kaggle_b44_stdout.txt`), ViT-S/8 at 64 px, 20 epochs,
batch 16,384 accumulated over 128 micro-batches of 128, learning rate scaled by the square root of the batch.

| Run | kNN % | Prototypes | State |
|---|---|---|---|
| Reference at batch 1,024 | 7.75 | 671 | healthy |
| Ours, seeds 0 and 1 | 1.76, 2.13 | 425, 436 | healthy |
| Standard rule, seeds 0 and 1 | 0.74, 0.20 | 22, 1 | partial, dominant |
| Fixed 0.5, seed 0 | 1.39 | 360 | healthy |
| SK, seed 0 | 1.57 | 1,499 | healthy |
| No scaling, seed 0 | 1.01 | 451 | healthy |

## The runs

`training/tpu/kaggle_in1k_b50.py`: ours and the standard rule with seed 2, then fixed 0.5, SK and no scaling with
seeds 1 and 2. Eight runs, one per TPU chip, so they all train at once. The reference at 1,024 is not repeated.

The script was built by `training/tpu/build_b48_b50.py` from `kaggle_in1k_b44.py`. Only the run list differs; the
worker, data, pinning and keep-alive code are identical to the script that ran end to end as B44. It compiles and the
difference from B44 was checked line by line, but it has not been run.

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

Save the log as `results/logs/kaggle_b50_stdout.txt`.

To list the runs of a finished session:

```bash
grep -a "ROW " results/logs/kaggle_b50_stdout.txt | sed 's/.*ROW //' | python3 -c "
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

The cut-off for this row is **268 prototypes** (0.4 times the reference's 671).

## Done when

The log is in `results/logs/`, the row of Table 1 shows three-seed means, and the sentence in section 7.1 on this run
("the standard rule collapses in both seeds ... ours stays healthy in both and is the most accurate method") is
updated to three seeds, in whatever direction the result goes.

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
