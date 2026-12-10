set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv,noheader
curl -sf -o /w/fastwan-bin @GET:bin/fastwan@ && curl -sf -o /w/longlive-bin @GET:bin/longlive@ && curl -sf -o /w/h3-old @GET:/h3-runs/opt-val-20261210/bin/h3@ && curl -sf -o /w/longlive-old @GET:/h3-runs/opt-val-20261210/bin/longlive@ && curl -sf -o /w/fastwan-old @GET:/h3-runs/opt-val-20261210/bin/fastwan@ && chmod +x /w/*-bin /w/*-old && echo bins ok
find /w/sfwan21-1.3b/ -maxdepth 3 | head -20
for b in fastwan longlive h3; do T0=$(date +%s); timeout 1500 /w/$b-bin check --backend cuda > /root/res/check-$b.log 2>&1; echo "$b check exit $? $(( $(date +%s) - T0 )) s"; grep -E "head_split|kv_store|checks|FAIL" /root/res/check-$b.log | grep -v " ok$" ; grep -E "head_split d128|kv_store" /root/res/check-$b.log | head -8; done
T0=$(date +%s); H3_CUDA_HEAD_SPLIT_V1=1 timeout 1500 /w/h3-bin check --backend cuda 2>&1 | grep -E "checks|FAIL"
