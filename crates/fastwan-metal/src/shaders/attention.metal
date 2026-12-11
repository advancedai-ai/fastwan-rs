// Flash attention fallback: one threadgroup = 64 query rows of one head, one
// thread per row; K/V stream through threadgroup memory 16 keys at a time
// with an online softmax, so the [sq, sk] score matrix never exists. Output
// is written with heads merged ([sq, heads*d]).
// `kstride` is the row stride of the K/V buffers (== sk for dense, the cache
// stride for attention_kv); `half_kv` reads K/V as f16 pairs packed in u32.
struct P { uint heads; uint sq; uint sk; uint d; float scale; uint kstride; uint half_kv; uint _c; };

float unpack_half(device const uint* buf, uint i) {
    half2 h = as_type<half2>(buf[i >> 1u]);
    return (i & 1u) == 0u ? float(h.x) : float(h.y);
}

kernel void FN(constant P& p [[buffer(0)]],
               device const float* q [[buffer(1)]],
               device const float* k [[buffer(2)]],
               device const float* v [[buffer(3)]],
               device float* out [[buffer(4)]],
               device const uint* kh [[buffer(5)]],
               device const uint* vh [[buffer(6)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]]) {
    const uint BK = 16u;
    uint h = wid.y;
    uint i = wid.x * 64u + lid.x;
    bool live = i < p.sq;
    uint d = p.d;
    threadgroup float ks[2048];
    threadgroup float vs[2048];
    float qr[128];
    float acc[128];
    for (uint c = 0u; c < 128u; c++) { acc[c] = 0.0f; }
    if (live) {
        for (uint c = 0u; c < d; c++) { qr[c] = q[(h * p.sq + i) * d + c] * p.scale; }
    }
    float m = -3.0e38f;
    float l = 0.0f;
    float s[16];
    for (uint j0 = 0u; j0 < p.sk; j0 += BK) {
        uint nk = min(BK, p.sk - j0);
        for (uint e = lid.x; e < BK * d; e += 64u) {
            uint jj = e / d;
            float kv = 0.0f;
            float vv = 0.0f;
            if (jj < nk) {
                uint g = (h * p.kstride + j0 + jj) * d + (e % d);
                if (p.half_kv != 0u) {
                    kv = unpack_half(kh, g);
                    vv = unpack_half(vh, g);
                } else {
                    kv = k[g];
                    vv = v[g];
                }
            }
            ks[e] = kv;
            vs[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            float mt = m;
            for (uint jj = 0u; jj < nk; jj++) {
                float dot = 0.0f;
                for (uint c = 0u; c < d; c++) { dot = fma(qr[c], ks[jj * d + c], dot); }
                s[jj] = dot;
                mt = max(mt, dot);
            }
            float corr = exp(m - mt);
            l = l * corr;
            for (uint c = 0u; c < d; c++) { acc[c] = acc[c] * corr; }
            for (uint jj = 0u; jj < nk; jj++) {
                float pj = exp(s[jj] - mt);
                l = l + pj;
                for (uint c = 0u; c < d; c++) { acc[c] = fma(pj, vs[jj * d + c], acc[c]); }
            }
            m = mt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        float inv = 1.0f / l;
        for (uint c = 0u; c < d; c++) { out[(i * p.heads + h) * d + c] = acc[c] * inv; }
    }
}
