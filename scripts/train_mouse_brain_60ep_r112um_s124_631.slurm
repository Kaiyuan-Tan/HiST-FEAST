#!/bin/bash
#SBATCH --job-name=hist_mb_60ep_r112um_s124_631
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

TRAIN_ROOT="hest_data_splits/healthy_mouse_brain/train"
VAL_ROOT="hest_data_splits/healthy_mouse_brain/val"
TEST_ROOT="hest_data_splits/healthy_mouse_brain/test"
OUT_DIR="outputs/mouse_brain_60ep_r112um_s124_631"
TEST_OUT_DIR="outputs/test_mouse_brain_60ep_r112um_s124_631"
# 旧版 650 px 在 Healthy Mouse Brain 上约为 112 μm。当前加载器按每张切片的 pixel_size 换算。
RADIUS_UM=112
ADJACENCY="unnormalized"
LOSS_SCALES=(1 2 4)
LOSS_WEIGHTS=(0.6 0.3 0.1)

echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Workdir: $(pwd)"
echo "Python: $(which python)"
nvidia-smi || true

echo "Radius: ${RADIUS_UM} um, adjacency: ${ADJACENCY}"
COMMON_ARGS=(
    --root "${TRAIN_ROOT}"
    --val-root "${VAL_ROOT}"
    --genes 200
    --gene-method hmhvg
    --radius "${RADIUS_UM}"
    --adjacency "${ADJACENCY}"
    --loss-scales "${LOSS_SCALES[@]}"
    --loss-weights "${LOSS_WEIGHTS[@]}"
)

# 1. 检查数据与基因对齐
python train_patch.py "${COMMON_ARGS[@]}" --check-data

# 2. 训练至第 60 轮，若有中断则从本次实验的 last.pt 续训
RESUME_ARGS=()
if [[ -f "${OUT_DIR}/last.pt" ]]; then
    RESUME_ARGS=(--resume "${OUT_DIR}/last.pt")
fi

python train_patch.py "${COMMON_ARGS[@]}" "${RESUME_ARGS[@]}" \
    --output-dir "${OUT_DIR}" \
    --epochs 60 \
    --lr 1e-4 \
    --uni-batch-size 64 \
    --device cuda

# 3. 使用 best.pt 在独立测试集上评估（自动复用 checkpoint 中保存的 radius=112 μm 和 adjacency=unnormalized）
python evaluate.py \
    --root "${TEST_ROOT}" \
    --checkpoint "${OUT_DIR}/best.pt" \
    --output-dir "${TEST_OUT_DIR}" \
    --uni-batch-size 64 \
    --device cuda
