// MemRoPE cache kernels (History Forcing's long-video memory).
//   op 0 rope_heads: dst[h, r] = rope(src[h, r], row r of cos/sin), one thread
//        per interleaved pair of `heads * rows * hd / 2`.
//   op 1 kv_ema: one 256-thread group per (head, 32 channels): 8 lanes sum the
//        source rows, then every row of the two memory frames becomes
//        a_i * mean + (1 - a_i) * x. In place on `dst`.
struct P {
    uint op; uint heads; uint rows; uint hd;
    uint src_off; uint src_stride; uint dst_off; uint dst_stride;
    uint src_row; uint src_rows; uint dst_row; uint frame_rows;
    float a0; float a1; uint _a; uint _b;
};

kernel void FN(constant P& p [[buffer(0)]],
               device const float* src [[buffer(1)]],
               device const float* cs [[buffer(2)]],
               device const float* sn [[buffer(3)]],
               device float* dst [[buffer(4)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint g = wg_index(wid, nwg);
    threadgroup float red[256];
    if (p.op == 0u) {
        uint half_d = p.hd / 2u;
        uint i = g * 256u + lid.x;
        if (i >= p.heads * p.rows * half_d) { return; }
        uint c = i % half_d;
        uint r = (i / half_d) % p.rows;
        uint h = i / (half_d * p.rows);
        uint s = p.src_off + h * p.src_stride + r * p.hd + 2u * c;
        uint o = p.dst_off + h * p.dst_stride + r * p.hd + 2u * c;
        float co = cs[r * half_d + c];
        float si = sn[r * half_d + c];
        float x1 = src[s];
        float x2 = src[s + 1u];
        dst[o] = x1 * co - x2 * si;
        dst[o + 1u] = x1 * si + x2 * co;
        return;
    }
    // op 1: groups = heads * ceil(hd / 32).
    uint cpb = (p.hd + 31u) / 32u;
    uint h = g / cpb;
    uint ch = (g % cpb) * 32u + lid.x % 32u;
    uint lane = lid.x / 32u;
    if (h >= p.heads) { return; }
    uint base = h * p.dst_stride;
    float acc = 0.0f;
    if (ch < p.hd) {
        for (uint r = lane; r < p.src_rows; r += 8u) {
            acc = acc + dst[base + (p.src_row + r) * p.hd + ch];
        }
    }
    red[lid.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        float s = 0.0f;
        for (uint l = 0u; l < 8u; l++) { s = s + red[l * 32u + lid.x]; }
        red[lid.x] = s / float(p.src_rows);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = red[lid.x % 32u];
    if (ch < p.hd) {
        for (uint r = lane; r < 2u * p.frame_rows; r += 8u) {
            float a = p.a0;
            if (r >= p.frame_rows) { a = p.a1; }
            uint o = base + (p.dst_row + r) * p.hd + ch;
            dst[o] = a * m + (1.0f - a) * dst[o];
        }
    }
}
