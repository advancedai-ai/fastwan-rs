set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
stage h3-base text_encoder tokenizer vae audio_vae
stage h3-8step-mxfp8
FOX='A red fox trots through fresh snow at dawn in a quiet pine forest; snow crunches softly under its paws and a light wind moves through the branches.'
G="generate --backend cuda --seed 7 --width 1344 --height 768 --frames 124 --variant fasth3-v2 --model-dir /w/h3-base --transformer /w/h3-8step-mxfp8/transformer.safetensors --weights mxfp8 --decoder-weights mxfp8 --vsa-qk8 --pv8 --tables /workspace/h3-rs/tables/v2.tables --prompt"
F="H3_CUDA_LT_NTH=0 H3_CUDA_MX_SPLIT_MIN=16384"
TAILN=2
for r in a b; do
clip v2-new-$r env $F /w/h3-bin $G "$FOX" --out /root/res/v2-new-$r.y4m
clip v2-v1-$r env $F H3_CUDA_HEAD_SPLIT_V1=1 /w/h3-bin $G "$FOX" --out /root/res/v2-v1-$r.y4m
clip v2-old-$r env $F /w/h3-old $G "$FOX" --out /root/res/v2-old-$r.y4m
done
same v2-new-a v2-v1-a; same v2-new-a v2-old-a; same v2-new-a v2-new-b
TAILN=40; clip v2-prof env $F H3_PROFILE=1 /w/h3-bin $G "$FOX" --out /root/res/p.y4m
grep -E "head_split" /root/res/v2-prof.log | head -4
clip v2-prof1 env $F H3_PROFILE=1 H3_CUDA_HEAD_SPLIT_V1=1 /w/h3-bin $G "$FOX" --out /root/res/p.y4m
grep -E "head_split" /root/res/v2-prof1.log | head -4
