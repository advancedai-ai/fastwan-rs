set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
SF=/w/sfwan21-1.3b/transformer; echo "self-forcing: $SF"
P='A red fox trots through fresh snow at dawn in a quiet pine forest, light wind in the branches.'
A="generate --backend cuda --causal --transformer $SF --tae /w/longlive-rs/taew2_1.safetensors --text-encoder /w/wan22-ti2v-5b/text_encoder --tokenizer /w/wan22-ti2v-5b/tokenizer/tokenizer.json --width 832 --height 480 --frames 237 --seed 7"
TAILN=4
clip sf-new /w/fastwan-bin $A --prompt "$P" --out /root/res/sf-new.y4m
clip sf-old /w/fastwan-old $A --prompt "$P" --out /root/res/sf-old.y4m
clip sf-new2 /w/fastwan-bin $A --prompt "$P" --out /root/res/sf-new2.y4m
clip sf-old2 /w/fastwan-old $A --prompt "$P" --out /root/res/sf-old2.y4m
same sf-new sf-old; same sf-new sf-new2
echo terminating; terminate
