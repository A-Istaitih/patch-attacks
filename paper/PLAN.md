# Local Robustness to Patches: Work Plan

**Goal:** Given a network, an input `x` correctly classified as `y`, and a patch size `N×N`, prove that every input that is identical to `x` outside the patch (with arbitrary values inside the patch) is still classified as `y`.

**Approach:** Use [alpha-beta-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN) as the base verifier, and build an algorithm that splits hard problems into subproblems that CROWN can verify. The approach is inspired by *Deep Learning Robustness Verification for Few-Pixel Attacks*.

---

## Phase 0: Open decisions

- [x] **Patch position: fixed or free?** Decided: **fixed**, an N×N patch centered in the image by default (`--position center`; other positions via `--position ROW,COL`). The free-position grouping in Phase 5 is deferred.
  - **Fixed:** one given location per image, so one verification query.
  - **Free:** robust at *every* location. An `N×N` patch on MNIST has `(28−N+1)²` positions, so a 5×5 patch has 576 queries per image.
  - With a free position, the natural parallel to the Few-Pixel paper is to cover several patch positions with one larger region (see Phase 5).
- [x] **Compute: which GPU machine?** Decided: Windows laptop with WSL and an NVIDIA RTX A1000 laptop GPU (4–6 GB VRAM). Setup steps are in `patch/README.md`.
  - alpha-beta-CROWN supports only `cuda` or `cpu` (`general.device` in `complete_verifier/arguments.py`). It can't use the Apple GPU (MPS) on a Mac.
  - Develop locally on CPU with tiny cases, and run the benchmark on an NVIDIA GPU machine so the timings mean something.

## Phase 1: Setup and code familiarity

- [x] Create the environment from `complete_verifier/environment_pyt*.yaml` (or with `uv`, using `uv.lock` at the repo root).
- [ ] Run the standard L∞ examples to check the install:
  ```bash
  cd alpha-beta-CROWN/complete_verifier
  python abcrown.py --config exp_configs/beta_crown/mnist_6_100.yaml
  python abcrown.py --config exp_configs/beta_crown/mnist_conv_small.yaml
  ```
- [ ] Read these files and write short notes on each:
  - `abcrown.py`: the main flow (load model and data → specs → attack → incomplete verification → BaB)
  - `custom/custom_model_data.py`: `cifar10(spec, use_bounds=True)` shows how to return **per-element `data_min`/`data_max`**, which is what patches need
  - `exp_configs/tutorial_examples/custom_cifar_data_element_bound.yaml`: the config that uses it
  - `bab.py`, `beta_CROWN_solver.py`: ReLU-split branch-and-bound
  - `input_split/`: input-space BaB. A patch has few perturbed dimensions with a huge range (`[0,1]`), which is where input splitting tends to work well.
- [x] Run the tests in `tests/` and keep a passing baseline. Re-run them after every change to the alpha-beta-CROWN code.
  - Baseline (14/12, homeserver, unmodified fork b58d83c): 2,414 passed, 61 skipped, 1 collection error. `test_check_counterexample.py` imports `check_counterexample`, which is not in the 0.8.0 release. Two `shared_slope_bab` tests need `g++` for `torch.compile`; they pass once it is installed. Log: `results_gpu900/abcrown_tests.txt`.

## Phase 2: Patch specification

- [x] Write `patch/patch_data.py`, a custom loader that returns (written, not yet run on GPU):
  - `X` = the image
  - `data_min = data_max = x` outside the patch
  - `data_min = 0`, `data_max = 1` inside the patch (after mean/std normalization)
  - patch parameters `N`, `row`, `col` passed through the config
- [x] Sanity checks:
  - [x] `N = 0` (no patch) must be verified for correctly classified images.
  - [x] PGD restricted to the patch: if it finds an attack, the verifier must never report "verified".
  - [x] Results agree with an equivalent VNNLIB spec on a few cases (`read_vnnlib.py`). `patch/vnnlib_check.py`: 18/18 agree (3 verified + 3 falsified per network). `results_gpu900/vnnlib_check.csv`.
- [x] Write the driver `patch/run_patch.py` (written, not yet run on GPU). It loops over images × patch sizes × positions and logs a CSV with:
  `net, img, label, N, row, col, result (verified/falsified/timeout/unknown), time, #BaB domains`

## Phase 3: Benchmark

- [ ] **Networks:** 3 small MNIST models.
  - Already in `models/eran/`: `mnist_6_100_nat.pth` (FC), `mnist_9_200_nat.pth` (FC), `mnist_conv_small_nat.pth` (conv). `mnist_conv_big_diffai.pth` is there if a bigger one is needed.
  - The 3×50 FC network isn't in the fork. Get it from the ERAN repo (ONNX) or substitute `mnist_6_100`.
- [x] **Images:** 20 correctly classified test images, 2 per class, with fixed indices saved to a file.
- [x] **Largest patch per network:** increase `N = 1, 2, 3, …` until the average time reaches about 10–15 minutes or timeouts dominate. Record the time and the verified/falsified/timeout rate for each `N`.
- [ ] **Freeze the benchmark** (network, images, `N_max`, positions, timeout = 900 s) in `benchmarks/` and commit it. All methods are compared on it.

## Phase 4: Find where the baseline fails

- [x] Starting from `N_max`, add pixels gradually (`N×N → N×(N+1) → (N+1)×(N+1)`, plus single extra pixels). Plot time against the number of perturbed pixels and locate the cliff.
- [x] For hard cases, log:
  - unstable ReLUs after CROWN/α-CROWN
  - number of BaB domains
  - where the time goes (bounding vs. branching)
  - how loose the initial bound is
- [x] Compare the built-in modes on the same cases: ReLU-split BaB vs. `input_split`.

## Phase 5: Splitting algorithm (main research)

Build the splitting first as an outer loop **outside** alpha-beta-CROWN that calls it on subproblems. Change the internals only once it's clear what helps.

- [x] **Naive middle split:** split one patch pixel's range into `[0, ½]` and `[½, 1]`. This is a sound case split. Recurse on any half that fails.
- [x] **Smarter choice of pixel and split point:**
  - gradient or sensitivity of the CROWN lower bound with respect to each patch pixel
  - the existing input-split heuristics in `input_split/` (e.g. "sb")
  - splitting by patch row or column
- [ ] **Grouping and abstraction** (if the position is free):
  - Verify a larger `M×M` region (`M > N`) once. This proves all `(M−N+1)²` `N×N` positions inside it.
  - If that fails, split recursively into smaller overlapping regions, down to single `N×N` patches. This is the patch version of the covering idea in the Few-Pixel paper.
  - Choose region sizes adaptively, for example from per-pixel sensitivity.
- [ ] **Reuse across subproblems:** keep α/β parameters or intermediate bounds between sibling subproblems. This needs changes inside alpha-beta-CROWN, so do it last.

Evaluate every variant on the frozen Phase 3 benchmark with the same CSV format.

## Phase 6: Plots and evaluation

- [ ] **Cactus plot:** number of instances verified vs. time, one line per method (baseline, middle split, gradient split, grouping).
- [ ] **Scatter plot:** baseline time vs. our time per instance, with the diagonal drawn.
- [ ] **Patch size vs. % verified** within the timeout, per network.
- [ ] **Table per network:** verified / falsified / timeout / average time.

## Phase 7: Harder tasks

- [ ] CIFAR-10 networks (`models/eran/cifar_conv_small_pgd.pth`, `models/cifar10_resnet/`).
- [ ] Larger patches, and networks from the VNN-COMP configs.
- [ ] Report against the baseline the same way.

---

## Status (14/12)

Phases 2–5 were run on CPU (1 thread, 120 s, plus 600 s re-runs). Results, plots and the write-up: `results/`, `plots/`, and the report "Local robustness to patch attacks: baseline study with alpha-beta-CROWN". Still open: the GPU re-run at 900 s, free-position grouping, bound reuse between pieces, CIFAR-10.

## Repo layout

```
patch-attacks/
  alpha-beta-CROWN/   # submodule: our changes on our own branch
  patch/              # our code: loader, driver, splitting algorithms
  benchmarks/         # frozen benchmark definitions (nets, image indices, N)
  results/            # CSV logs
  plots/
```
