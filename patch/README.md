# patch/: patch robustness on top of alpha-beta-CROWN

Patch position is **fixed**: one query per (network, image, N). The default is
an N×N patch centered in the image (`--position center`). Pass
`--position ROW,COL` to use another corner.

| File | What it does |
|---|---|
| `patch_data.py` | Custom loader `patch_mnist(spec, idx, n, row, col)`. Outside the patch `data_min = data_max = x`; inside it `[0, 1]`, normalized with `data.mean/std`. |
| `configs/<net>.yaml` | Base alpha-beta-CROWN config per network (`specification.type: box`, timeout 900 s). |
| `select_images.py` | Writes `benchmarks/images.txt`: 2 images per class that every network classifies correctly. |
| `run_patch.py` | Driver. Runs one `abcrown.py` process per instance and appends to a CSV. Re-running it resumes and skips rows already in the CSV. |
| `common.py` | Paths and small helpers. |

## Setup on the WSL + RTX A1000 machine

```bash
# 0. In Windows: a recent NVIDIA driver. In WSL, check that this works:
nvidia-smi              # note the "CUDA Version" in the top right

# 1. Clone with BOTH submodule levels (alpha-beta-CROWN -> auto_LiRPA)
git clone --recursive git@github.com:A-Istaitih/patch-attacks.git
cd patch-attacks
git submodule update --init --recursive   # if you already cloned without --recursive
ls alpha-beta-CROWN/auto_LiRPA/auto_LiRPA # must not be empty

# 2. Environment (uv). Pick the extra that matches nvidia-smi:
#    CUDA 12.6/12.7 -> cu126,  12.8/12.9 -> cu128,  13.x -> cu130
curl -LsSf https://astral.sh/uv/install.sh | sh
cd alpha-beta-CROWN
uv sync --extra cu128
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
cd ..
```

## Phase 1 sanity runs

```bash
cd alpha-beta-CROWN/complete_verifier
python abcrown.py --config exp_configs/beta_crown/mnist_conv_small.yaml --end 5
cd ../..
```

`mnist_6_100.yaml` and `mnist_9_200.yaml` in `exp_configs` use `bab-refine`,
which needs Gurobi. Our patch configs use plain `bab`, so they don't.

## Phase 2/3 runs

```bash
# Pick and freeze the 20 images (commit benchmarks/images.txt afterwards)
python patch/select_images.py

# Sanity check: N=0 must be "verified" for every image
python patch/run_patch.py --nets mnist_6_100 --sizes 0 --timeout 60 --out results/sanity_N0.csv

# Grow N on one network to find N_max (stop when it is mostly timeouts)
python patch/run_patch.py --nets mnist_6_100 --sizes 1 2 3 4 5 6 --out results/baseline_mnist_6_100.csv
```

CSV columns: `net, img, label, N, row, col, result, time, domains, raw_status, timeout`.
`result` is one of verified / falsified / timeout / unknown / error. For each
instance, the generated config and the full abcrown log are in `<out>_runs/`.

Notes:
- The A1000 laptop GPU has 4–6 GB. If you get CUDA OOM, lower the batch size with
  `--set solver.batch_size=256`.
- Try input splitting instead of ReLU splitting with
  `--set bab.branching.input_split.enable=true` (Phase 4 comparison).
