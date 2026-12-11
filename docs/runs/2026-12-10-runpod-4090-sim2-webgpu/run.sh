# usage: run.sh NAME EMBEDS PUT_URL
set -u
name=$1; emb=$2; put=$3
d=/w/out/$name; mkdir -p $d; cd $d
F="native int4-hqq-g64 sim4-hqq-g64 sim3-hqq-g64 sim2-hqq-g32 sim2-hqq-g16 sim2-hqq-g32-ffn"
for f in $F; do
  T=$(date +%s)
  timeout 900 /w/fastwan-bin generate --backend wgpu --weights $f --transformer /w/fastwan21-1.3b/transformer \
    --tae /w/taew2_1.safetensors --embeds "$emb" --seed 7 --out $d/$f.y4m > $d/$f.log 2>&1
  echo "== $name $f exit $? $(( $(date +%s)-T )) s"; grep -iE "adapter|step|denoise|decode|total|load|error" $d/$f.log | tail -8
  ffmpeg -v error -y -i $f.y4m -c:v libx264 -crf 18 -pix_fmt yuv420p $f.mp4
  ffmpeg -v error -y -i $f.y4m -vf "select='eq(n\,0)+eq(n\,40)+eq(n\,80)',scale=416:-1,tile=3x1" -frames:v 1 row-$f.png
done
echo "== PSNR vs native (average / Y)"
for f in $F; do [ $f = native ] && continue
  ffmpeg -v info -i $f.y4m -i native.y4m -lavfi psnr -f null - 2>&1 | grep -o "PSNR y:[0-9.inf]* .*average:[0-9.inf]*" | sed "s/^/$f /"
done
echo "== PSNR vs real int4 kernel (sim control)"
ffmpeg -v info -i sim4-hqq-g64.y4m -i int4-hqq-g64.y4m -lavfi psnr -f null - 2>&1 | grep -o "PSNR y:.*average:[0-9.inf]*"
in=""; n=0; for f in $F; do in="$in -i row-$f.png"; n=$((n+1)); done
ffmpeg -v error -y $in -filter_complex "vstack=inputs=$n" grid.png
tar cf /w/out/$name.tar *.mp4 grid.png *.log
curl -s -X PUT --upload-file /w/out/$name.tar "$put" >/dev/null && echo "uploaded $name.tar ($(du -h /w/out/$name.tar | cut -f1))"
