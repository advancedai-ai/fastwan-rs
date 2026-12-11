// Implicit-GEMM conv2d, NCHW, stride 1, pad k/2: M = frames*OH*OW output
// pixels, N = cout, K = cin*k^2. The im2col happens in the tile loader, which
// also reads the concat (`cin_a` channels from `a`, then `cin_b` from `b`)
// and the nearest x2 upsample (`up = 2`) by address - neither is stored.
// `{W_TYPE}` / `{W_LOAD}` are filled per weight storage (f32, or f16 pairs
// packed in u32); conv weights are never quantized.
struct P { uint frames; uint cin_a; uint cin_b; uint cout; uint h; uint w; uint up; uint k; uint has_b; uint has_bias; uint ep; uint _p; };

float load_w(device const {W_TYPE}* w, constant P& p, uint i) { {W_LOAD} }

float load_x(device const float* a, device const float* b, constant P& p, uint m, uint kidx, uint oh, uint ow, uint kk2) {
    uint plane = oh * ow;
    uint f = m / plane;
    uint r = m % plane;
    uint oy = r / ow;
    uint ox = r % ow;
    uint ci = kidx / kk2;
    uint rr = kidx % kk2;
    uint ky = rr / p.k;
    uint kx = rr % p.k;
    int pad = int(p.k / 2u);
    int yy = int(oy) + int(ky) - pad;
    int xx = int(ox) + int(kx) - pad;
    if (yy < 0 || xx < 0 || yy >= int(oh) || xx >= int(ow)) { return 0.0f; }
    uint sy = uint(yy) / p.up;
    uint sx = uint(xx) / p.up;
    if (ci < p.cin_a) {
        return a[((f * p.cin_a + ci) * p.h + sy) * p.w + sx];
    }
    return b[((f * p.cin_b + (ci - p.cin_a)) * p.h + sy) * p.w + sx];
}

kernel void FN(constant P& p [[buffer(0)]],
               device const float* a [[buffer(1)]],
               device const float* b [[buffer(2)]],
               device const {W_TYPE}* w [[buffer(3)]],
               device const float* bias [[buffer(4)]],
               device const float* res [[buffer(5)]],
               device float* out [[buffer(6)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint oh = p.h * p.up;
    uint ow = p.w * p.up;
    uint mt = p.frames * oh * ow;
    uint kk2 = p.k * p.k;
    uint kt = (p.cin_a + p.cin_b) * kk2;
    uint m0 = (wid.y + wid.z * nwg.y) * 64u;
    uint n0 = wid.x * 64u;
    uint tid = lid.y * 16u + lid.x;
    threadgroup float xs[1024];   // [16 k][64 rows]
    threadgroup float ws[1024];   // [16 k][64 cols]
    float4 c0 = float4(0.0f);
    float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f);
    float4 c3 = float4(0.0f);
    for (uint k0 = 0u; k0 < kt; k0 += 16u) {
        for (uint i = 0u; i < 4u; i++) {
            uint e = tid + i * 256u;
            uint r = e / 16u;
            uint kk = e % 16u;
            uint gk = k0 + kk;
            float xv = 0.0f;
            if (m0 + r < mt && gk < kt) { xv = load_x(a, b, p, m0 + r, gk, oh, ow, kk2); }
            xs[kk * 64u + r] = xv;
            float wv = 0.0f;
            if (n0 + r < p.cout && gk < kt) { wv = load_w(w, p, (n0 + r) * kt + gk); }
            ws[kk * 64u + r] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk++) {
            uint o = kk * 64u;
            float4 bv = float4(ws[o + lid.x], ws[o + lid.x + 16u], ws[o + lid.x + 32u], ws[o + lid.x + 48u]);
            c0 = fma(float4(xs[o + lid.y]), bv, c0);
            c1 = fma(float4(xs[o + lid.y + 16u]), bv, c1);
            c2 = fma(float4(xs[o + lid.y + 32u]), bv, c2);
            c3 = fma(float4(xs[o + lid.y + 48u]), bv, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint plane = oh * ow;
    float4 accs[4] = {c0, c1, c2, c3};
    for (uint i = 0u; i < 4u; i++) {
        uint m = m0 + lid.y + 16u * i;
        if (m >= mt) { continue; }
        uint f = m / plane;
        uint px = m % plane;
        float4 av = accs[i];
        float vals[4] = {av.x, av.y, av.z, av.w};
        uint cols[4] = {n0 + lid.x, n0 + lid.x + 16u, n0 + lid.x + 32u, n0 + lid.x + 48u};
        for (uint j = 0u; j < 4u; j++) {
            uint n = cols[j];
            if (n >= p.cout) { continue; }
            float v = vals[j];
            if (p.has_bias != 0u) { v = v + bias[n]; }
            uint o = (f * p.cout + n) * plane + px;
            if (p.ep == 1u) { v = max(v, 0.0f); }
            if (p.ep == 2u) { v = max(v + res[o], 0.0f); }
            if (p.ep == 3u && v < 0.0f) { v = v * res[n]; }
            out[o] = v;
        }
    }
}
