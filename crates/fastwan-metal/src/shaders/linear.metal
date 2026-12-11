// y[y_row + m, n] = act(sum_k x[x_row + m, k] * W[n, k] + b[n])
// 64x64 output tile per threadgroup, 16x16 threads, 4x4 outputs per thread at
// stride 16 (coalesced stores, conflict-free threadgroup reads), K step 16.
// The register block is four named float4 accumulators (linear3.wgsl).
// `{W_TYPE}` / `{W_LOAD}` are filled per weight storage: f32, f16 pairs
// packed in u32, or Q8 / Q4 codes with per-group scales at binding 5.
struct P { uint m; uint n; uint k; uint x_row; uint y_row; uint has_bias; uint act; uint grp; };

float load_w(device const {W_TYPE}* w, device const float* wscale, constant P& p, uint i) { {W_LOAD} }

kernel void FN(constant P& p [[buffer(0)]],
               device const float* x [[buffer(1)]],
               device const {W_TYPE}* w [[buffer(2)]],
               device const float* bias [[buffer(3)]],
               device float* y [[buffer(4)]],
               device const float* wscale [[buffer(5)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]]) {
    uint m0 = wid.y * 64u;
    uint n0 = wid.x * 64u;
    uint tx = lid.x;
    uint ty = lid.y;
    uint tid = ty * 16u + tx;
    threadgroup float xs[1024];   // [16 k][64 rows]
    threadgroup float ws[1024];   // [16 k][64 cols]
    float4 c0 = float4(0.0f);   // row ty,      cols tx + 16j
    float4 c1 = float4(0.0f);   // row ty + 16
    float4 c2 = float4(0.0f);   // row ty + 32
    float4 c3 = float4(0.0f);   // row ty + 48
    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        for (uint t = 0u; t < 4u; t++) {
            uint e = tid + t * 256u;
            uint r = e / 16u;
            uint kk = e % 16u;
            uint gk = k0 + kk;
            float xv = 0.0f;
            if (m0 + r < p.m && gk < p.k) { xv = x[(p.x_row + m0 + r) * p.k + gk]; }
            xs[kk * 64u + r] = xv;
            float wv = 0.0f;
            if (n0 + r < p.n && gk < p.k) { wv = load_w(w, wscale, p, (n0 + r) * p.k + gk); }
            ws[kk * 64u + r] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk++) {
            uint o = kk * 64u;
            float4 b = float4(ws[o + tx], ws[o + tx + 16u], ws[o + tx + 32u], ws[o + tx + 48u]);
            c0 = fma(float4(xs[o + ty]), b, c0);
            c1 = fma(float4(xs[o + ty + 16u]), b, c1);
            c2 = fma(float4(xs[o + ty + 32u]), b, c2);
            c3 = fma(float4(xs[o + ty + 48u]), b, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 rows[4] = {c0, c1, c2, c3};
    for (uint i = 0u; i < 4u; i++) {
        uint m = m0 + ty + 16u * i;
        if (m >= p.m) { continue; }
        float4 v = rows[i];
        float vals[4] = {v.x, v.y, v.z, v.w};
        uint cols[4] = {n0 + tx, n0 + tx + 16u, n0 + tx + 32u, n0 + tx + 48u};
        for (uint j = 0u; j < 4u; j++) {
            uint n = cols[j];
            if (n >= p.n) { continue; }
            float o = vals[j];
            if (p.has_bias != 0u) { o = o + bias[n]; }
            if (p.act == 1u) { o = gelu_tanh(o); }
            y[(p.y_row + m) * p.n + n] = o;
        }
    }
}
