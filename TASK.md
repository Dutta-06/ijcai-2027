# Task 0: seeds 1 and 2 at the momenta of 48x and 64x

**Batch B51. 8 short runs on the local RTX 4060. About 3 hours. Do this first.**

## Goal

Repeat B45's two scales nearest to the separating case, 48x and 64x, with seeds 1 and 2, for our rule and a fixed
centre momentum of 0.5.

## Why

The Discussion of the paper says "a fixed centre momentum of 0.5 holds at 32 times but collapses at 48, where our rule
stays healthy and 17 points ahead (Appendix E)". That rests on one seed of each method (B45). It is the main answer to
reviewers who say a fixed 0.5 does as well as our rule, so it should stand on three seeds.

## Where it stands

B45 (`results/logs/kaggle_b45_stdout.txt`), ResNet-18 on CIFAR-10, B21's sweep recipe at the momenta of a `k`-fold
scale-up (batch 256, 20 epochs, constant teacher momentum `0.996^k`, teacher temperature 0.04). Seed 0 only at 48x and
64x. Nearest-neighbour accuracy in percent (prototypes in use at the end):

| Scale | Ours | Fixed 0.5 | Standard rule | SK |
|---|---|---|---|---|
| 48x | 57.1 (74) | 40.4 (5) | 28.8, diverged | |
| 64x | 49.3 (23) | 44.9 (17) | 32.9, diverged | 63.2 (1,530) |
| 96x, 2 seeds | 41.1, 42.4 | 40.6, 30.9 | 30.7, diverged | |
| 128x, 2 seeds | 43.3, 40.4 | 37.0, 38.2 | 29.6, diverged | 63.1 (1,523) |

## The runs

`training/local/local_b51_cifar_k48_k64.py`, in this order: 48x ours seed 1, 48x fixed 0.5 seed 1, the same with seed
2, then the four at 64x. Names are `B51_k<scale>_<method>_s<seed>`. The configuration is B45's, copied exactly; the
worker is the one of the Colab seed scripts, whose only difference from B45's concerns options these runs do not use.

The script was run end to end on a CPU with a truncated dataset (one run, all 20 epochs, evaluation and result file).
It has not run on a GPU. Each run took about 17 minutes on a Kaggle T4; ResNet-18 at batch 256 needs well under 8 GB.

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
   git checkout todo/k48-seeds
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
python -u PATH_TO_REPO/training/local/local_b51_cifar_k48_k64.py > b51.log 2>&1
```

`START=4` skips the first four runs and `RUNS=n` keeps the next `n` (set them as environment variables).

Results: `./kaggle/working/results.jsonl`, one line per run. To list them:

```bash
python -c "import json; [print(r['cfg']['name'], 'kNN %.1f' % (100 * r['knn']), 'prototypes', r['final']['nproto'], 'top %.2f' % r['final']['top'], 'max top %.2f' % max(x['top'] for x in r['hist']), 'Hind %.2f' % r['final']['Hind']) for r in map(json.loads, open('kaggle/working/results.jsonl'))]"
```

Copy the file to `results/logs/local_b51_results.jsonl` and the log to `results/logs/local_b51.log`.

## How to label a run

Take the run's final values. It is

- **dominant** if its largest prototype share (`top`, taken over all epochs) reaches 0.9,
- **uniform** if its mean normalised entropy (`Hind`) is above 0.8,
- **partial** if it uses fewer prototypes (`nproto`) than the row's cut-off,
- **healthy** otherwise.

Report each run by what it shows. Nothing is scored against a prediction.

The cut-off for this sweep is **28 prototypes**.

## Done when

Both methods have three seeds at 48x and 64x. In the paper, the Discussion sentence and Appendix E's table of B45
("Beyond the scales of Table 1") give means over three seeds at 48x and 64x, in whatever direction the result goes.
