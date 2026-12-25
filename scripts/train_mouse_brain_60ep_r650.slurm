#!/bin/bash
#SBATCH --job-name=hist_mb_60ep_r650
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

# 进入项目根目录（默认从 ~/Kaiyuan/HiST-FEAST 提交 sbatch）
cd "${SLURM_SUBMIT_DIR:-$HOME/Kaiyuan/HiST-FEAST}"

# 直接通过 conda.sh 激活 hist-feast（不调用 module load miniconda，避免非交互 shell 下触发 conda deactivate 死循环）
set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hist-feast
set -u

export PYTHONUNBUFFERED=1

SOURCE_ROOT="hest_data"
SPLIT_ROOT="hest_data_splits/healthy_mouse_brain"
TRAIN_ROOT="${SPLIT_ROOT}/train"
VAL_ROOT="${SPLIT_ROOT}/val"
TEST_ROOT="${SPLIT_ROOT}/test"
OUT_DIR="outputs/mouse_brain_60ep_r650"
TEST_OUT_DIR="outputs/test_mouse_brain_60ep_r650"
RADIUS=650

echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Workdir: $(pwd)"
echo "Python: $(which python)"
nvidia-smi || true

# 0. 若集群上尚未生成划分目录，则自动按与上次 60ep 一致的 12/1/1 划分创建
if [ ! -d "${TRAIN_ROOT}/patches" ] || [ ! -d "${VAL_ROOT}/patches" ] || [ ! -d "${TEST_ROOT}/patches" ]; then
    echo "Split directory not found; creating ${SPLIT_ROOT} from ${SOURCE_ROOT} (12/1/1)..."
    python - <<'PY'
from pathlib import Path
from utils.dataset_files import paired_samples, write_dataset

root = Path("hest_data")
out = Path("hest_data_splits/healthy_mouse_brain")
ids = paired_samples(root)
train = [
    "NCBI658", "NCBI659", "NCBI660", "NCBI661", "NCBI662", "NCBI663",
    "NCBI664", "NCBI665", "NCBI666", "NCBI668", "NCBI669", "NCBI670",
]
val = ["NCBI671"]
test = ["NCBI667"]
expected = sorted(train + val + test)
if ids != expected:
    raise ValueError(f"Unexpected slides in {root}: got {ids}, expected {expected}")
samples = (
    [{"id": s, "subset": "train"} for s in train]
    + [{"id": s, "subset": "val"} for s in val]
    + [{"id": s, "subset": "test"} for s in test]
)
write_dataset(
    root,
    out,
    samples,
    mode="hardlink",
    settings={
        "operation": "split_dataset",
        "split_unit": "slide",
        "reference": "server_results/12.11_60ep_results/mouse_brain_60ep",
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
    },
)
PY
fi

# 1. 先检查数据与基因对齐
python train_patch.py \
    --root "${TRAIN_ROOT}" \
    --val-root "${VAL_ROOT}" \
    --genes 200 \
    --gene-method hmhvg \
    --radius "${RADIUS}" \
    --check-data

# 2. 训练 60 轮（仅将 radius 调整为 650，其余超参数与 60ep baseline 保持一致）
python train_patch.py \
    --root "${TRAIN_ROOT}" \
    --val-root "${VAL_ROOT}" \
    --output-dir "${OUT_DIR}" \
    --genes 200 \
    --gene-method hmhvg \
    --epochs 60 \
    --lr 1e-4 \
    --radius "${RADIUS}" \
    --uni-batch-size 64 \
    --device cuda

# 3. 使用 best.pt 在独立测试集上评估（自动复用 checkpoint 中保存的 radius=650）
python evaluate.py \
    --root "${TEST_ROOT}" \
    --checkpoint "${OUT_DIR}/best.pt" \
    --output-dir "${TEST_OUT_DIR}" \
    --uni-batch-size 64 \
    --device cuda
