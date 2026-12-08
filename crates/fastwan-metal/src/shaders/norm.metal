// Row kernels: one 256-thread threadgroup per row.
//   mode 0: out = LN(x)                    (layer_norm)
//   mode 1: h += a*gate | h += a; out = LN(h)   (residual_norm)
// then the norm: affine (w, b) or modulated (1 + mods[scale], mods[shift]).
struct P { uint rows; uint dim; uint mode; uint gate; uint has_gate; uint affine; uint scale; uint shift; float eps; uint _a; uint _b; uint _c; };

kernel void FN(constant P& p [[buffer(0)]],
               device float* h [[buffer(1)]],
               device const float* a [[buffer(2)]],
               device const float* mods [[buffer(3)]],
               device const float* nw [[buffer(4)]],
               device const float* nb [[buffer(5)]],
               device float* out [[buffer(6)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint row = wg_index(wid, nwg);
    if (row >= p.rows) { return; }
    uint t = lid.x;
    uint base = row * p.dim;
    threadgroup float red[256];
    float s = 0.0f;
    for (uint j = t; j < p.dim; j += 256u) {
        float v = h[base + j];
        if (p.mode == 1u) {
            float g = 1.0f;
            if (p.has_gate != 0u) { g = mods[p.gate * p.dim + j]; }
            v = v + a[base + j] * g;
            h[base + j] = v;
        }
        s = s + v;
    }
    red[t] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 128u; k > 0u; k >>= 1u) {
        if (t < k) { red[t] = red[t] + red[t + k]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = red[0] / float(p.dim);
    float q = 0.0f;
    for (uint j = t; j < p.dim; j += 256u) {
        float dv = h[base + j] - mean;
        q = q + dv * dv;
    }
    red[t] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 128u; k > 0u; k >>= 1u) {
        if (t < k) { red[t] = red[t] + red[t + k]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(red[0] / float(p.dim) + p.eps);
    for (uint j = t; j < p.dim; j += 256u) {
        float n = (h[base + j] - mean) * inv;
        float o;
        if (p.affine != 0u) {
            o = n * nw[j] + nb[j];
        } else {
            o = n * (1.0f + mods[p.scale * p.dim + j]) + mods[p.shift * p.dim + j];
        }
        out[base + j] = o;
    }
}
