#!/bin/sh
#SBATCH -J coveragevlm_unet_v2
#SBATCH -t 24:00:00
#SBATCH -p gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -o coveragevlm_v2_%j.out
#SBATCH -e coveragevlm_v2_%j.err
#SBATCH --mail-user=swapnaneel.chatterjee@gwu.edu
#SBATCH --mail-type=ALL

module purge
module load pixi-pytorch-gpu/2.6.0

cd /home/g20936219/SemesterProject

# Reuse labels from v1 if present (skips rebuild)
mkdir -p runs/full_unet_v2_rank
if [ -d runs/full_unet_v1/labels ] && [ ! -f runs/full_unet_v2_rank/labels/scores.npy ]; then
  cp -r runs/full_unet_v1/labels runs/full_unet_v2_rank/
fi

python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

python train_unet_hpc.py \
  --data-root /home/g20936219/SemesterProject/RadioMapSeer \
  --output-dir /home/g20936219/SemesterProject/runs/full_unet_v2_rank \
  --epochs 80 \
  --batch-size 8 \
  --base-ch 64 \
  --lr 5e-4 \
  --num-workers 4 \
  --patience 15 \
  --cov-loss-weight 0.2 \
  --rank-every 2 \
  --rank-val-maps 12 \
  --rank-score-mode continuous \
  --stop-metric rank_pct_opt
