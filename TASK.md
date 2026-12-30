# Task 4: a third seed for the ViT-B ImageNet-100 row

**Batch B49. 2 runs on the local RTX 4060 (more optional). Run after Tasks 0 and 1 have finished on the 4060.**

## Goal

Give the standard rule and our rule on the row "ViT-B/12, ImageNet-100" of Table 1 their third seed. Optionally, give
the four alternatives their second and third seeds.

## Why

Reviewers ask for standard deviations on every row. This is the largest backbone on ImageNet-100 and the row where the
standard rule collapses onto a single prototype. The standard rule and ours already have two seeds each, so this is the
lowest-priority seed task.

## Where it stands

Nearest-neighbour accuracy in percent (prototypes in use), 96 px, 30 epochs, batch 4,096 as a 16x scale-up:

| Standard | Ours | No scaling | Fixed .5 | Fixed .8 | SK |
|---|---|---|---|---|---|
| 1.7 (1, dominant), 2 seeds | 4.5 (336), 2 seeds | 3.8 (226) | 4.1 (282) | 3.2 (135) | 4.5 (1,392) |

These runs came from batches B14c, B14d and B31 on a Colab TPU v5e-1, with `training/tpu/tpu_worker.py`.

## The runs

`training/local/local_b49_vitb.py` runs the same worker in its CUDA mode, with the settings of `b31_queue_cell.py`:
standard rule and ours with seed 2. `ALTS=1` adds fixed 0.5, fixed 0.8, no scaling and SK with seeds 1 and 2.

Two differences from the TPU runs, both recorded in the script:
- Matrix products in float32 use TF32. The TPU runs used one-pass bf16, which is less precise.
- Each batch of 4,096 is split into micro-batches of 32 (`MICRO`) to fit in 8 GB. The centre and the teacher update once
  per batch, so this does not change the method. SK would need micro-batches of 128, which may not fit.

The wrapper was run end to end on a CPU with a tiny made-up dataset: it converted the data, ran both runs through the
worker, wrote the result file, and skipped finished runs on a restart. It has not run on a GPU, so its speed and memory
on the 4060 are not known. A rough estimate from the model's size is 5 to 10 hours per run.

## Steps

Use the work folder of Task 1: the wrapper needs the ImageNet-100 files that `local_b47_in100_vits.py` prepared in
`./kaggle/tmp/data`, and converts them once to the format the worker reads.

```bash
python -u PATH_TO_REPO/training/local/local_b49_vitb.py > b49.log 2>&1
```

- The worker prints a line per epoch with its time; check the first one to know how long a run takes.
- If it runs out of GPU memory, start it again with the environment variable `MICRO=16`.
- Results go to `./b49/results_w0.jsonl`, one line per run; a restart skips finished runs. Copy the file to
  `results/logs/local_b49_results.jsonl`.

If a Colab TPU v5e-1 becomes available again, `training/tpu/b49_queue_cell.py` runs the same ten runs there, as the
original runs were made; its instructions are in the file's header.

## How to label a run

Take the run's final values. It is

- **dominant** if its largest prototype share (`top`, taken over all epochs) reaches 0.9,
- **uniform** if its mean normalised entropy (`Hind`) is above 0.8,
- **partial** if it uses fewer prototypes (`nproto`) than the row's cut-off,
- **healthy** otherwise.

Report each run by what it shows. Nothing is scored against a prediction.

The cut-off for this row is **92 prototypes**.

## Done when

The standard rule and ours have three seeds on this row, the result file is in `results/logs/`, and the row of Table 1
shows their means. Note the TF32 difference in the supplement's list of experiments.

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
