// VSA coarse stage: one threadgroup per (query tile, head), 256 threads.
//   scores    s[kt] = mean q . mean k * scale over all key tiles (<= 2048);
//   select    the top-k key tiles: every tile scoring above the k-th largest,
//             then ties at it by lower index (= sorting by (score desc, index
//             asc)), written in index order;
//   coarse    coarse[h][qt] = sum softmax(s)[kt] * mean v[kt].
//
// Top-k is a radix select over the scores' order-preserving u32 keys, 4 bits
// per pass (8 passes). No atomics: the workgroup-atomic version picked the
// wrong tiles on an AMD RDNA1 Mac (Chrome -> Metal) while Apple, NVIDIA and
// SwiftShader were exact, and a plain atomic-free bit search needed ~288
// barriers per workgroup where this needs ~50. exp(s - max) is computed once
// per tile, after the selection, not once per tile per output column.
// Threadgroup memory: 8 + 1 + 4 + 1 + 0.5 KiB (+64 B).
struct P { uint heads; uint d; uint nb; uint topk; float scale; uint _a; uint _b; uint _c; };

// Float -> u32 with the same order.
uint okey(float x) {
    uint b = as_type<uint>(x);
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

kernel void FN(constant P& p [[buffer(0)]],
               device const float* pooled [[buffer(1)]],
               device float* coarse [[buffer(2)]],
               device uint* sel [[buffer(3)]],
               uint tid [[thread_index_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]]) {
    uint qt = wid.x;
    uint h = wid.y;
    uint nb = p.nb;
    uint plane = p.heads * nb * p.d;
    uint qb = (h * nb + qt) * p.d;
    threadgroup float sc[2048];
    threadgroup float red[256];
    // Digit counters: word w, thread t at hist[w * 256 + t]; digit g in byte g % 4 of word g / 4.
    threadgroup uint hist[1024];
    // Partial digit sums (bucket * 16 + chunk), then the prefix scan.
    threadgroup uint part[256];
    threadgroup uint tot[16];
    // This query tile's mean q (d <= 128), read once instead of once per key tile.
    threadgroup float qm[128];
    if (tid < p.d) { qm[tid] = pooled[qb + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -3.0e38f;
    for (uint kt = tid; kt < nb; kt += 256u) {
        uint kb = plane + (h * nb + kt) * p.d;
        // Four independent accumulators (d % 4 == 0): the loads overlap.
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        for (uint c = 0u; c < p.d; c += 4u) {
            a0 = fma(qm[c], pooled[kb + c], a0);
            a1 = fma(qm[c + 1u], pooled[kb + c + 1u], a1);
            a2 = fma(qm[c + 2u], pooled[kb + c + 2u], a2);
            a3 = fma(qm[c + 3u], pooled[kb + c + 3u], a3);
        }
        float s = ((a0 + a1) + (a2 + a3)) * p.scale;
        sc[kt] = s;
        mx = max(mx, s);
    }
    red[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid < st) { red[tid] = max(red[tid], red[tid + st]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m = red[0];

    // Each thread's contiguous slice of key tiles (<= 8 of them).
    uint per = (nb + 255u) / 256u;
    uint lo = min(tid * per, nb);
    uint hi = min(lo + per, nb);

    // Radix select: the k-th largest key, 4 bits per pass from the top.
    uint prefix = 0u;
    uint krem = p.topk;
    for (uint pi = 0u; pi < 8u; pi++) {
        uint shift = 28u - 4u * pi;
        uint w0 = 0u; uint w1 = 0u; uint w2 = 0u; uint w3 = 0u;
        for (uint kt = lo; kt < hi; kt++) {
            uint key = okey(sc[kt]);
            if (pi == 0u || (key >> (shift + 4u)) == prefix) {
                uint g = (key >> shift) & 15u;
                uint inc = 1u << ((g & 3u) * 8u);
                uint wsel = g >> 2u;
                w0 = w0 + ((wsel == 0u) ? inc : 0u);
                w1 = w1 + ((wsel == 1u) ? inc : 0u);
                w2 = w2 + ((wsel == 2u) ? inc : 0u);
                w3 = w3 + ((wsel == 3u) ? inc : 0u);
            }
        }
        hist[tid] = w0;
        hist[256u + tid] = w1;
        hist[512u + tid] = w2;
        hist[768u + tid] = w3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            // Bucket b's count over threads 16*c .. 16*c + 15.
            uint b = tid / 16u;
            uint c = tid % 16u;
            uint base = (b >> 2u) * 256u + c * 16u;
            uint sh = (b & 3u) * 8u;
            uint s = 0u;
            for (uint i = 0u; i < 16u; i++) { s = s + ((hist[base + i] >> sh) & 255u); }
            part[b * 16u + c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {
            uint s = 0u;
            for (uint i = 0u; i < 16u; i++) { s = s + part[tid * 16u + i]; }
            tot[tid] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Every thread walks the totals from the top digit (same answer everywhere).
        uint acc = 0u;
        uint digit = 0u;
        bool found = false;
        for (uint j = 0u; j < 16u; j++) {
            uint g = 15u - j;
            uint n = tot[g];
            if (!found) {
                if (acc + n >= krem) {
                    digit = g;
                    krem = krem - acc;
                    found = true;
                } else {
                    acc = acc + n;
                }
            }
        }
        prefix = (prefix << 4u) | digit;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint t = prefix;

    // Write the selection: keys above t, then ties at t up to top-k, each in
    // index order. Exclusive prefix of (above, tie) counts packed 16 + 16 bits.
    uint na = 0u;
    uint ne = 0u;
    for (uint kt = lo; kt < hi; kt++) {
        uint key = okey(sc[kt]);
        na = na + ((key > t) ? 1u : 0u);
        ne = ne + ((key == t) ? 1u : 0u);
    }
    uint mine = na | (ne << 16u);
    part[tid] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 1u; off < 256u; off <<= 1u) {
        uint v = part[tid];
        if (tid >= off) { v = v + part[tid - off]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint excl = part[tid] - mine;
    uint above = part[255] & 0xffffu;
    uint out0 = (h * nb + qt) * p.topk;
    uint pa = excl & 0xffffu;
    uint pe = above + (excl >> 16u);
    for (uint kt = lo; kt < hi; kt++) {
        uint key = okey(sc[kt]);
        if (key > t) {
            sel[out0 + pa] = kt;
            pa = pa + 1u;
        } else if (key == t) {
            if (pe < p.topk) { sel[out0 + pe] = kt; }
            pe = pe + 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax weights once per tile, then the coarse output.
    float z = 0.0f;
    for (uint kt = tid; kt < nb; kt += 256u) {
        float e = exp(sc[kt] - m);
        sc[kt] = e;
        z = z + e;
    }
    red[tid] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float zt = red[0];
    if (tid < p.d) {
        float o = 0.0f;
        for (uint kt = 0u; kt < nb; kt++) {
            o = fma(sc[kt], pooled[2u * plane + (h * nb + kt) * p.d + tid], o);
        }
        coarse[qb + tid] = o / zt;
    }
}
