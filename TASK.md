# Task 4: seeds for the ViT-B ImageNet-100 row

**Batch B49. 10 runs on a Colab TPU v5e-1, about 1.9 hours each. Not yet run.**

## Goal

Give the row "ViT-B/12, ImageNet-100" of Table 1 three seeds for every method.

## Why

Reviewers ask for standard deviations on every row. This is the largest backbone on ImageNet-100 and the row where
the standard rule collapses onto a single prototype.

## Where it stands

Nearest-neighbour accuracy in percent (prototypes in use), 96 px, 30 epochs, batch 4,096 as a 16x scale-up:

| Standard | Ours | No scaling | Fixed .5 | Fixed .8 | SK |
|---|---|---|---|---|---|
| 1.7 (1, dominant), 2 seeds | 4.5 (336), 2 seeds | 3.8 (226) | 4.1 (282) | 3.2 (135) | 4.5 (1,392) |

The standard rule and ours came from batches B14c and B14d, the alternatives from B31. All ran on a Colab TPU v5e-1
with `training/tpu/tpu_worker.py`, set up by `training/tpu/colab_tpu_setup.py`.

## The runs

`training/tpu/b49_queue_cell.py`, in this order: the standard rule and ours with seed 2, then SK, fixed 0.5,
fixed 0.8 and no scaling with seed 1, then the same four with seed 2. Names are `B49_vitb16x_<method>_s<seed>`.

The cell was built from `b31_queue_cell.py`, which produced the alternatives of this row. Its settings were compared
with that cell key by key and match. It has not been run. The one difference in how it starts: B31 received the setup
file in pieces, this cell expects the file itself at `/content/colab_tpu_setup.py` and checks its checksum.

## What you need

A Colab runtime with a **TPU v5e-1**. In B31 four runs took 7.75 hours, so all ten need about 19 hours of runtime.
Check the unit rate Colab shows for the TPU before starting.

## Steps

1. Start a TPU v5e-1 runtime in Colab.
2. Upload `training/tpu/colab_tpu_setup.py` to `/content`.
3. Paste the whole of `training/tpu/b49_queue_cell.py` into a cell and run it. It starts the setup (TorchTPU in its
   own environment, ImageNet-100 download and preparation) and a queue that begins training when the setup is done.
   The cell returns at once and prints the run list.
4. Watch the setup with `!tail -5 /content/setup.log` until it says `SETUP DONE`, then the training with
   `!grep -a "DONE\|ep[0-9]* " /content/b49/b49.log | tail -5`.
5. Each finished run adds a line to `/content/b49/results_w0.jsonl`. **Copy that file out after every run** (download
   it, or copy it to a mounted Drive): the runtime can disconnect, and nothing else keeps the results.
6. The queue does not resume. After a disconnect, set `START` to the number of runs that are already saved before
   running the cell again:

   ```python
   import os; os.environ["START"] = "3"
   ```

   `RUNS` limits the number of runs in the same way.

Each line of the result file holds `cfg.name`, `knn`, `lin`, `final.nproto`, `final.top`, `final.Hind` and `hist`.
Save the collected file as `results/logs/colab_b49_results.jsonl`.

## How to label a run

Take the run's final values. It is

- **dominant** if its largest prototype share (`top`, taken over all epochs) reaches 0.9,
- **uniform** if its mean normalised entropy (`Hind`) is above 0.8,
- **partial** if it uses fewer prototypes (`nproto`) than the row's cut-off,
- **healthy** otherwise.

Report each run by what it shows. Nothing is scored against a prediction.

The cut-off for this row is **92 prototypes**.

## Done when

The result file is in `results/logs/` and the row of Table 1 shows three-seed means. The first two runs alone give
the standard rule and ours their third seed.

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
