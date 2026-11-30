#!/bin/bash
#SBATCH --account=gratis
#SBATCH --partition=epyc2
#SBATCH --qos=job_gratis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.slurm.log
# One Abaqus/Explicit job + extraction to npz.  Usage (from the run folder):
#   sbatch --job-name=<job> ~/fea/jobs/run_fea.sbatch <job> <extractor.py>
# <job>.inp must be in the current folder; extractor = ~/fea/post/05f_extract_fbc.py (force BC) or 05_extract_odb.py (stage 0).
JOB=$1; EXT=$2
source ~/sw/abaqus_env.sh
cd "$SLURM_SUBMIT_DIR" || exit 1
echo "$(date '+%F %T') start $JOB on $SLURM_CPUS_PER_TASK cpus ($(hostname))"
for i in $(seq 1 120); do                                   # licence retry: tokens are shared (pool 98), wait 2 min, max 4 h
  rm -f "$JOB.lck"
  abaqus job="$JOB" cpus="$SLURM_CPUS_PER_TASK" mp_mode=threads scratch="$TMPDIR" interactive ask_delete=OFF > "${JOB}_abaqus.log" 2>&1
  if grep -qiE "license.*not available|cannot connect to license|licensing error|unable to check out|unable to get license|error checking out" "${JOB}_abaqus.log"; then
    echo "$(date '+%F %T') licence busy, retry $i"; sleep 120
  else
    break
  fi
done
echo "$(date '+%F %T') solver: $(grep -oE 'COMPLETED SUCCESSFULLY|NOT BEEN COMPLETED' "$JOB.sta" | tail -1)"
tail -3 "$JOB.sta"
abaqus python "$EXT" "$JOB.odb" "${JOB}_results.npz" > "${JOB}_extract.log" 2>&1
echo "$(date '+%F %T') extract: $(tail -1 "${JOB}_extract.log")"
rm -f "$JOB.abq" "$JOB.pac" "$JOB.stt" "$JOB.mdl" "$JOB.res" "$JOB.sel" "$JOB.prt"
