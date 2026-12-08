// One 256-thread threadgroup per token: optional RMS across all heads,
// optional interleaved-pair RoPE, scatter to [heads, rows, head_dim].
struct P { uint rows; uint stride; uint col_off; uint heads; uint hd; uint has_norm; uint has_rope; uint _a; float eps; uint _b; uint _c; uint _d; };

kernel void FN(constant P& p [[buffer(0)]],
               device const float* src [[buffer(1)]],
               device const float* nw [[buffer(2)]],
               device const float* cs [[buffer(3)]],
               device const float* sn [[buffer(4)]],
               device float* out [[buffer(5)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint r = wg_index(wid, nwg);
    if (r >= p.rows) { return; }
    uint t = lid.x;
    uint width = p.heads * p.hd;
    uint base = r * p.stride + p.col_off;
    threadgroup float red[256];
    float inv = 1.0f;
    if (p.has_norm != 0u) {
        float s = 0.0f;
        for (uint j = t; j < width; j += 256u) { float v = src[base + j]; s = s + v * v; }
        red[t] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 128u; k > 0u; k >>= 1u) {
            if (t < k) { red[t] = red[t] + red[t + k]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        inv = rsqrt(red[0] / float(width) + p.eps);
    }
    uint half_d = p.hd / 2u;
    for (uint pi = t; pi < width / 2u; pi += 256u) {
        uint j = 2u * pi;
        uint hh = j / p.hd;
        uint c = j % p.hd;
        float x1 = src[base + j];
        float x2 = src[base + j + 1u];
        if (p.has_norm != 0u) {
            x1 = x1 * inv * nw[j];
            x2 = x2 * inv * nw[j + 1u];
        }
        if (p.has_rope != 0u) {
            uint ti = r * half_d + c / 2u;
            float co = cs[ti];
            float si = sn[ti];
            float y1 = x1 * co - x2 * si;
            float y2 = x1 * si + x2 * co;
            x1 = y1;
            x2 = y2;
        }
        uint o = (hh * p.rows + r) * p.hd + c;
        out[o] = x1;
        out[o + 1u] = x2;
    }
}
