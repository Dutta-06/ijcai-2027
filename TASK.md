# Task 1: seeds 1 and 2 for the two ViT-S ImageNet-100 rows

**Batch B47. 20 runs on a Colab GPU. 1 done, 19 to go. Nothing is running.**

## Goal

Bring the rows "ViT-S/12, ImageNet-100, AdamW" and "ViT-S/12, ImageNet-100, LAMB" of Table 1 to three seeds for every
method, so they can show means and the supplement their standard deviations.

## Why

Reviewers ask for standard deviations on every row. Seven of the 13 rows have three seeds; these two are the
cheapest of the remaining six.

## Where it stands

| Row | Standard | Ours | No scaling | Fixed .5 | Fixed .8 | SK |
|---|---|---|---|---|---|---|
| AdamW, seeds so far | 3 | 3 | 1 | 1 | 1 | 1 |
| LAMB, seeds so far | 2 | 1 | 1 | 1 | 1 | 1 |

Seed 0, nearest-neighbour accuracy in percent (prototypes in use):

| Row | Standard | Ours | No scaling | Fixed .5 | Fixed .8 | SK |
|---|---|---|---|---|---|---|
| AdamW | 2.2 (partial, mean of 3) | 5.2 (mean of 3) | 3.8 (290) | 5.2 (325) | 4.6 (296) | 4.7 (1431) |
| LAMB | 2.5 (19, partial); seed 1: 2.7 (25, partial) | 6.4 (255) | 5.4 (575) | 6.6 (241) | 6.2 (209) | 7.4 (1533) |

Run 0 of the list (standard rule, LAMB, seed 1) finished on 29 December 2026 and is saved in
`results/logs/colab_b47_results.jsonl`. The runtime was then disconnected, so run 1 onwards have not been done.
**Start from run 1: use `START=1`.**

## The runs

`training/colab/colab_b47_in100_vits.py` holds all 20 in this order. ViT-S/12, ImageNet-100 at 96 px, batch 4,096
as a 16x scale-up, 30 epochs, teacher temperature 0.04.

| # | Runs |
|---|---|
| 0 to 3 | standard rule and ours with LAMB, seed 1 then seed 2 |
| 4 to 7 | SK, fixed 0.5, fixed 0.8, no scaling with LAMB, seed 1 |
| 8 to 11 | the same four with AdamW, seed 1 |
| 12 to 15 | the same four with LAMB, seed 2 |
| 16 to 19 | the same four with AdamW, seed 2 |

Names are `B47_vits16x_<method>_<optimiser>_s<seed>`, with `ema` for the standard rule.

## What you need

- A Colab GPU runtime. About 6.5 minutes per epoch on a T4, so about 3.3 hours per run and 65 hours for all 20. An L4
  ran the CIFAR scripts twice as fast as a T4; this script has not been timed on one.
- 12 GB of RAM is enough. The script downloads ImageNet-100 from Hugging Face and prepares it in about 7 minutes.

## Steps

1. Start a GPU runtime in Colab and mount Google Drive, so the results are copied there after every run:

   ```python
   from google.colab import drive; drive.mount('/content/drive')
   ```

2. Upload `training/colab/colab_b47_in100_vits.py` to `/content`.
3. Run it in a cell. `START=k` skips the first `k` runs of the list and `RUNS=n` keeps the next `n`. This command runs
   the three that complete the LAMB row's standard rule and ours; leave out `RUNS=3` to continue through all 19:

   ```
   !START=1 RUNS=3 python -u /content/colab_b47_in100_vits.py 2>&1 | tee /content/b47.log
   ```

4. If the runtime disconnects, repeat steps 1 to 3 with the same command. With Drive mounted the script restores
   `results.jsonl` and skips the runs that are already in it. Only the run that was in progress is lost.
5. To use several runtimes at once, give each a different `START` and `RUNS` and a different folder:

   ```
   !OUT=/content/out_b47_b BACKUP=/content/drive/MyDrive/dino_colab/b47_b START=8 RUNS=4 python -u /content/colab_b47_in100_vits.py 2>&1 | tee /content/b47_b.log
   ```

Results are written to `results.jsonl` in the output folder (`/kaggle/working` unless `OUT` is set) and copied to
`MyDrive/dino_colab/b47_in100_vits/` on Drive. Each line is one run: `cfg.name`, `knn`, `lin`, `final.nproto`,
`final.top`, `final.Hind` and the per-epoch history `hist`.

To list them:

```python
import json
for l in open("results.jsonl"):
    r = json.loads(l); f = r["final"]
    print(r["cfg"]["name"], "kNN %.1f" % (100 * r["knn"]), "linear %.1f" % (100 * r["lin"]), "prototypes", f["nproto"],
          "max top %.2f" % max(x["top"] for x in r["hist"]), "Hind %.2f" % f["Hind"])
```

## How to label a run

Take the run's final values. It is

- **dominant** if its largest prototype share (`top`, taken over all epochs) reaches 0.9,
- **uniform** if its mean normalised entropy (`Hind`) is above 0.8,
- **partial** if it uses fewer prototypes (`nproto`) than the row's cut-off,
- **healthy** otherwise.

Report each run by what it shows. Nothing is scored against a prediction.

The cut-off for both rows is **92 prototypes**.

## Done when

Every method on both rows has three seeds, the result file is in `results/logs/colab_b47_results.jsonl`, and the two
rows of Table 1 show means. Runs 1 to 3 alone already give the LAMB row three seeds of the two methods that matter
most, the standard rule and ours.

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
