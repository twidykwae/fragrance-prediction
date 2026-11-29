#!/bin/bash
#SBATCH --job-name=ML_Project
#SBATCH --partition=shard_batch
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x_%j.out
# One step of the pipeline on the Slurm cluster. Submit from the project root.
# The step is the first argument: prep, logreg, knn, mlp, stages, ...
#   sbatch --job-name=prep scripts/slurm_job.sh prep
#   sbatch --job-name=knn scripts/slurm_job.sh knn
# On shard_batch, do not add --gres or --gpus. The job is rejected if you do.
set -euo pipefail

# 1. Use all the CPUs that Slurm gave to this job
export OMP_NUM_THREADS=$(nproc)
echo "step: $1  node: $(hostname)  cpus: $(nproc)"
python3 -c "import sys, pandas, sklearn; print('python', sys.version.split()[0], 'pandas', pandas.__version__, 'sklearn', sklearn.__version__)"

# 2. "prep" makes the clean data and the split, then runs the tests.
# The models need its output, so run prep first.
if [ "$1" = "prep" ]; then
    python3 -u -m src.clean
    python3 -u -m src.split
    python3 -u -m unittest discover -s tests
else
    python3 -u -m "src.$1"
fi
