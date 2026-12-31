# source at the start of a GPU job: every visible GPU must accept a tensor; retries for 5 minutes, then exits 4 (nodes i102 and g201 had GPUs
# failing with CUDA error 999 on 2026-12-30). GPU_ANY=1: continue with the GPUs that work (CUDA_VISIBLE_DEVICES is reduced to them).
# NGPU = GPUs the job requested (default 1). A node that shows more than that does not isolate jobs (i106, 2026-12-30: a 2-GPU job saw all 8 and
# used 7): we cannot tell which are ours, so stop before touching any.
ALLOC=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=uuid --format=csv,noheader)}
_NG=$(wc -w <<< "${ALLOC//,/ }"); [ "$_NG" -gt "${NGPU:-1}" ] && { echo "[gpu] $(hostname) shows $_NG GPUs, job asked for ${NGPU:-1}: not isolated, stopping"; exit 4; }
for i in 1 2 3 4 5 6; do
  GOOD=(); BAD=()
  for g in ${ALLOC//,/ }; do
    if CUDA_VISIBLE_DEVICES=$g python3 -c "import torch; torch.zeros(1).cuda()" 2> /tmp/gpu_ok.$$; then GOOD+=($g); else BAD+=($g); tail -n 2 /tmp/gpu_ok.$$; fi
  done
  echo "[gpu] $(hostname) good ${#GOOD[@]} bad ${#BAD[@]} ${BAD[*]}"
  [ ${#GOOD[@]} -gt 0 ] && [ ${#BAD[@]} = 0 ] && break
  if [ -n "$GPU_ANY" ] && [ ${#GOOD[@]} -gt 0 ]; then export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GOOD[*]}"); break; fi
  [ $i = 6 ] && { echo "GPU unusable on $(hostname)"; exit 4; }
  sleep 60
done
