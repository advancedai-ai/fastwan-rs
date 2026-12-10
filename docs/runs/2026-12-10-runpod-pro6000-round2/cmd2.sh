set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
C='A chef in a busy restaurant kitchen tosses vegetables in a flaming wok, steam and sparks rising, other cooks moving past behind him, plates set on the pass, cinematic handheld shot.'
A="long --backend cuda --text-encoder /w/wan22-ti2v-5b/text_encoder --tokenizer /w/wan22-ti2v-5b/tokenizer/tokenizer.json --seed 0"
L1="--frames 477 --variant longlive --transformer /w/longlive-rs/longlive-1.3b.safetensors --lora /w/longlive-rs/longlive-1.3b-lora.safetensors --tae /w/longlive-rs/taew2_1.safetensors"
L2="--frames 509 --variant longlive2 --transformer /w/longlive-rs/longlive2-5b.safetensors --tae /w/longlive-rs/taew2_2.safetensors"
TAILN=3
for r in a b; do
clip ll1-new-$r /w/longlive-bin $A $L1 --prompt "$C" --out /root/res/ll1-new-$r.y4m
clip ll1-old-$r /w/longlive-old $A $L1 --prompt "$C" --out /root/res/ll1-old-$r.y4m
clip ll2-new-$r /w/longlive-bin $A $L2 --prompt "$C" --out /root/res/ll2-new-$r.y4m
clip ll2-old-$r /w/longlive-old $A $L2 --prompt "$C" --out /root/res/ll2-old-$r.y4m
done
same ll1-new-a ll1-old-a; same ll2-new-a ll2-old-a
# History Forcing-style MemRoPE path and Infinity-RoPE use the packing too
clip lli-new /w/longlive-bin $A --frames 477 --variant longlive-infinity --transformer /w/longlive-rs/longlive-1.3b.safetensors --lora /w/longlive-rs/longlive-1.3b-lora.safetensors --tae /w/longlive-rs/taew2_1.safetensors --prompt "$C" --out /root/res/lli-new.y4m
clip lli-old /w/longlive-old $A --frames 477 --variant longlive-infinity --transformer /w/longlive-rs/longlive-1.3b.safetensors --lora /w/longlive-rs/longlive-1.3b-lora.safetensors --tae /w/longlive-rs/taew2_1.safetensors --prompt "$C" --out /root/res/lli-old.y4m
same lli-new lli-old
TAILN=25; clip ll1-prof env LONGLIVE_PROFILE=1 /w/longlive-bin $A --frames 117 --variant longlive --transformer /w/longlive-rs/longlive-1.3b.safetensors --lora /w/longlive-rs/longlive-1.3b-lora.safetensors --tae /w/longlive-rs/taew2_1.safetensors --prompt "$C" --out /root/res/p.y4m
rm -f /root/res/ll*.y4m
