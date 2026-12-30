#!/bin/bash
#SBATCH --job-name=hist_prad_60ep_r130um_sym_s124_631
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=16:00:00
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

TRAIN_ROOT="hest_data_splits/PRAD/train"
VAL_ROOT="hest_data_splits/PRAD/val"
TEST_ROOT="hest_data_splits/PRAD/test"
OUT_DIR="outputs/prad_60ep_r130um_sym_s124_631"
TEST_OUT_DIR="outputs/test_prad_60ep_r130um_sym_s124_631"
RADIUS=130
ADJACENCY="symmetric"
LOSS_SCALES=(1 2 4)
LOSS_WEIGHTS=(0.6 0.3 0.1)

echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Workdir: $(pwd)"
echo "Python: $(which python)"
nvidia-smi || true

# 1. 检查数据与基因对齐
python train_patch.py \
    --root "${TRAIN_ROOT}" \
    --val-root "${VAL_ROOT}" \
    --genes 200 \
    --gene-method hmhvg \
    --radius "${RADIUS}" \
    --adjacency "${ADJACENCY}" \
    --loss-scales "${LOSS_SCALES[@]}" \
    --loss-weights "${LOSS_WEIGHTS[@]}" \
    --check-data

# 2. 训练 60 轮（radius=130 μm, adjacency=symmetric, S1/S2/S4 = 0.6/0.3/0.1）
RESUME_ARGS=()
if [[ -f "${OUT_DIR}/last.pt" ]]; then
    RESUME_ARGS=(--resume "${OUT_DIR}/last.pt")
fi

python train_patch.py \
    "${RESUME_ARGS[@]}" \
    --root "${TRAIN_ROOT}" \
    --val-root "${VAL_ROOT}" \
    --output-dir "${OUT_DIR}" \
    --genes 200 \
    --gene-method hmhvg \
    --epochs 90 \
    --lr 1e-4 \
    --radius "${RADIUS}" \
    --adjacency "${ADJACENCY}" \
    --loss-scales "${LOSS_SCALES[@]}" \
    --loss-weights "${LOSS_WEIGHTS[@]}" \
    --uni-batch-size 64 \
    --device cuda

# 3. 使用 best.pt 在独立测试集上评估（自动复用 checkpoint 中保存的 radius=130 μm 和 adjacency=symmetric）
python evaluate.py \
    --root "${TEST_ROOT}" \
    --checkpoint "${OUT_DIR}/best.pt" \
    --output-dir "${TEST_OUT_DIR}" \
    --uni-batch-size 64 \
    --device cuda
