#!/bin/bash
#SBATCH --job-name=conv
#SBATCH --output=output_%A_%a.txt
#SBATCH --error=error_%A_%a.txt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --mem=32G
#SBATCH --partition=tue.default.q
#SBATCH --array=0-3%4

module purge
module load Umbrella/2024
module load Python/3.10.13-GCCcore-11.3.0
module load imkl/2025.1.0
module load libGLU/9.0.2-GCCcore-11.3.0
source ~/myenv/bin/activate

BASE=/scratch-shared/20236379/validation

MESH_SIZE=(0.000027 0.000018 0.000012 0.000012)
DT_MS=(0.05 0.05 0.2 0.1) 
CASE_NAMES=(convergence_m1 convergence_m2 convergence_t1 convergence_t2)

IDX=${SLURM_ARRAY_TASK_ID}
INIT=${INIT_S[$IDX]}
DT=${DT_MS[$IDX]}

export MESH_SIZE=0.000012m
export TIME_STEP="${DT}ms"
export RAMP_INIT="${INIT}s"
export REMESH_J_THRESHOLD=0.5
export END_TIME=0.4s

# Diagnostics
export DIAG_RES_EVERY=100

# Nutils / MKL
export NUTILS_MATRIX=mkl
export NUTILS_NPROCS=16

export MKL_NUM_THREADS=16
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16

# Separate directory for each simulation
RUN_DIR=${BASE}/runs/${CASE_NAMES[$IDX]}

mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

echo "======================================"
echo "Array job      : $SLURM_ARRAY_JOB_ID"
echo "Array task     : $SLURM_ARRAY_TASK_ID"
echo "Mesh size      : $MESH_SIZE"
echo "Timestep       : $TIME_STEP"
echo "Ramp-up        : $RAMP_INIT"
echo "Threshold      : $REMESH_J_THRESHOLD"
echo "Diag interval  : $DIAG_RES_EVERY"
echo "Working dir    : $RUN_DIR"
echo "CPUs           : $SLURM_CPUS_PER_TASK"
echo "======================================"

python -c "import nutils; print('Nutils:', nutils.__version__)"

cd "$BASE"
git rev-parse --short HEAD
readlink -f gao_convergence.py

cd "$RUN_DIR"

srun python -u "$BASE/gao_neohookean.py" main
