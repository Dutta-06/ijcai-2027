# Task 1: seeds 1 and 2 for the two ViT-S ImageNet-100 rows

**Batch B47. 19 runs: 9 on the local RTX 4060 (start now), 10 on the Kaggle GPU (from 2 January). 1 run is done.**

## Goal

Bring the rows "ViT-S/12, ImageNet-100, AdamW" and "ViT-S/12, ImageNet-100, LAMB" of Table 1 to three seeds for every
method, so they can show means and the supplement their standard deviations.

## Why

Reviewers ask for standard deviations on every row. Seven of the 13 rows have three seeds.

## Where it stands

| Row | Standard | Ours | No scaling | Fixed .5 | Fixed .8 | SK |
|---|---|---|---|---|---|---|
| AdamW, seeds so far | 3 | 3 | 1 | 1 | 1 | 1 |
| LAMB, seeds so far | 2 | 1 | 1 | 1 | 1 | 1 |

Nearest-neighbour accuracy in percent (prototypes in use):

| Row | Standard | Ours | No scaling | Fixed .5 | Fixed .8 | SK |
|---|---|---|---|---|---|---|
| AdamW | 2.2 partial (mean of 3) | 5.2 (mean of 3) | 3.8 (290) | 5.2 (325) | 4.6 (296) | 4.7 (1,431) |
| LAMB | 2.5 (19) and 2.7 (25), partial | 6.4 (255) | 5.4 (575) | 6.6 (241) | 6.2 (209) | 7.4 (1,533) |

The second LAMB seed of the standard rule (`B47_vits16x_ema_lamb_s1`) ran on Colab on 29 December 2026 and is in
`results/logs/colab_b47_results.jsonl`.

## The split

All runs are ViT-S/12 on ImageNet-100 at 96 px, batch 4,096 as a 16x scale-up, 30 epochs, teacher temperature 0.04.
Names are `B47_vits16x_<method>_<optimiser>_s<seed>`, with `ema` for the standard rule, the same on every machine.

| Where | Script | Runs |
|---|---|---|
| RTX 4060, now | `training/local/local_b47_in100_vits.py` | LAMB: ours seed 1, standard seed 2, ours seed 2, then fixed 0.5, fixed 0.8 and no scaling with seeds 1 and 2 (9 runs) |
| Kaggle GPU, session a | `training/gpu/kaggle_dino_b47ka.py` | SK with LAMB and AdamW, seeds 1 and 2 (4 runs) |
| Kaggle GPU, session b | `training/gpu/kaggle_dino_b47kb.py` | AdamW: fixed 0.5, fixed 0.8, no scaling seed 1; fixed 0.5 seed 2 (4 runs) |
| Kaggle GPU, session c | `training/gpu/kaggle_dino_b47kc.py` | AdamW: fixed 0.8 and no scaling seed 2 (2 runs) |

Why this split: SK normalises the teacher's outputs within each micro-batch of 128 images, so its micro-batch cannot be
reduced, and at 128 the script used 9.4 GB on a 16 GB T4. The other methods update the centre and the teacher once per
batch of 4,096, so on the 4060 they split the batch into micro-batches of 64 to fit in 8 GB without changing the method.

The three Kaggle scripts and the local script were built from `training/colab/colab_b47_in100_vits.py` by
`training/gpu/build_kaggle_b47k.py` and `training/local/build_local.py`. Their worker code is byte-identical to the
Colab script that ran; only the run list, the GPU assignment, the time guard and, locally, the file paths and
micro-batch differ. None of them has run yet.

## On the RTX 4060

## How to run on the local GPU (RTX 4060, 8 GB)

Set up once:

1. Install Python 3.10 or newer and a CUDA build of PyTorch for your driver (the selector on pytorch.org gives the exact
   command), then the rest:

   ```bash
   pip install numpy pandas pyarrow pillow
   ```

2. Check that PyTorch sees the GPU:

   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

3. Clone the repository and check out this branch:

   ```bash
   git clone https://github.com/Dutta-06/ijcai-2027.git
   ```

   ```bash
   cd ijcai-2027
   ```

   ```bash
   git checkout todo/in100-vits-seeds
   ```

4. Make an empty work folder outside the repository, with about 20 GB free, and run every script from inside it. The
   scripts write their data to `./kaggle/tmp/data` and their results to `./kaggle/working` under that folder. Use the
   same work folder for all local tasks, so ImageNet-100 is downloaded only once.

The scripts download their data from the internet (CIFAR-10 from the University of Toronto, ImageNet-100 from Hugging
Face). They work on Windows and Linux. Keep the machine from sleeping while they run.

**Resume.** Each finished run is appended to `results.jsonl` at once. If the script stops (crash, reboot), start it
again with the same command in the same folder: finished runs are skipped. Only the run in progress is lost.

Then, from the work folder:

```bash
python -u PATH_TO_REPO/training/local/local_b47_in100_vits.py > b47.log 2>&1
```

- The first start downloads and prepares ImageNet-100, which took 7 minutes on Colab and may take longer here.
- A run took 3.3 hours on a T4. The 4060's speed is not known yet: the log prints the time after every epoch, so the
  first epochs tell you how long the nine runs will take.
- If it runs out of GPU memory, start it again with the environment variable `MICRO=32`.
- `ADAMW=1` adds the six AdamW runs of sessions b and c, and `SK=1` the four SK runs, if you would rather run them here.
  Do not run the same name on two machines.

Results: `./kaggle/working/results.jsonl`. Copy it to `results/logs/local_b47_results.jsonl`.

## On the Kaggle GPU

## How to run a script on the Kaggle GPU

1. On kaggle.com choose Create, New Notebook, then File, Editor Type, Script. Paste the whole script.
2. In Settings set Accelerator to **GPU T4 x2** and turn **Internet on**. Keep the notebook private. No input data is
   needed: the script downloads ImageNet-100 from Hugging Face.
3. Press Save Version and choose **Save & Run All (Commit)**. The session then runs without the browser.
4. When it has finished, open the version, go to Logs, and download the log. Each finished run prints a line starting
   with `[gpu0] DONE` or `[gpu1] DONE`, and `results.jsonl` in the Output tab holds one line per run.

GPU sessions start at once (no queue). At most two run at the same time. Each uses GPU quota for as long as it runs;
the allowance is 45 hours a week and resets on Saturdays at 00:00 UTC. The scripts skip a run that would take the
session past 8 hours.

Sessions a and b take about 7 hours each, session c about 3.5. Run a and b side by side, then c: about 18 of the 45
weekly hours. Save the logs as `results/logs/kaggle_b47ka_stdout.txt` and so on.

## Reading the results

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

Every method on both rows has three seeds, the result files are in `results/logs/`, and the two rows of Table 1 show
means. The first three local runs alone give the LAMB row three seeds of the two methods that matter most.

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
