#!/bin/bash
# NNUE training data: self-play with 5000 nodes per move, one generator per CPU, then gzip.
# usage: sbatch gendata_job.sh MINUTES SEED_BASE
#SBATCH --job-name=quail-gendata-nn
#SBATCH --partition=comp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=8G
#SBATCH --time=01:15:00
#SBATCH --output=/home/<user>/chessbot/logs/%x-%j.out
set -uo pipefail
cd /home/<user>/chessbot/nnue
MIN=${1:-60}; BASE=${2:-1000}
OUT=data_$SLURM_JOB_ID; mkdir -p $OUT
echo "node $(hostname) | cpus $SLURM_CPUS_PER_TASK | minutes $MIN | start $(date -Is)"
for i in $(seq 1 $SLURM_CPUS_PER_TASK); do
    (printf "gendata $OUT/gd_$i.txt 1000000 5000 $((BASE + i))\nquit\n" | timeout ${MIN}m ./quail_gen_net1 > /dev/null) &
done
wait
cat $OUT/gd_*.txt | gzip -1 > $OUT.txt.gz && rm -r $OUT
echo "positions $(zcat $OUT.txt.gz | wc -l) | DONE $(date -Is)"
