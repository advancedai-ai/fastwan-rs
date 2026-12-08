// Register-tiled flash attention, for dense attention and the VSA fine stage.
//
// One threadgroup = 64 query rows of one head, 256 threads as 16x16. Each key
// chunk of 64:
//   S = Q*K^T    like the linear kernel: d in steps of 16 through threadgroup
//                memory, each thread a 4x4 block of S in registers (rows
//                ty+16i, cols tx+16j);
//   softmax      online, base 2, one thread per row over the 64x64 tile in
//                threadgroup memory;
//   O += P*V     each thread owns 4 rows x d/16 columns of O in registers.
// `kstride` is the row stride of the K/V buffers (== sk for dense, the cache
// stride for attention_kv); `half_kv` reads K/V as f16 pairs packed in u32.
//
// mode 0 dense: query rows wid.x*64 + r, key chunks of consecutive rows.
// mode 1 VSA:   query tile wid.x (slots via `slot`), key chunk c = selected
//               tile sel[h][qt][c]; out = O/l + coarse[h][qt] * gate[h][token].
struct P { uint heads; uint sq; uint sk; uint d; float scale_log2; uint mode; uint nb; uint topk; uint kstride; uint half_kv; uint _a; uint _b; };

float unpack_half(device const uint* buf, uint i) {
    half2 h = as_type<half2>(buf[i >> 1u]);
    return (i & 1u) == 0u ? float(h.x) : float(h.y);
}

kernel void FN(constant P& p [[buffer(0)]],
               device const float* q [[buffer(1)]],
               device const float* k [[buffer(2)]],
               device const float* v [[buffer(3)]],
               device float* out [[buffer(4)]],
               device const uint* slot [[buffer(5)]],
               device const uint* sel [[buffer(6)]],
               device const float* coarse [[buffer(7)]],
               device const float* gate [[buffer(8)]],
               device const uint* kh [[buffer(9)]],
               device const uint* vh [[buffer(10)]],
               uint tid [[thread_index_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]]) {
    const uint PAD = 0xffffffffu;
    const uint SS = 65u;
    uint tx = tid % 16u;
    uint ty = tid / 16u;
    uint h = wid.y;
    uint qt = wid.x;
    uint d = p.d;
    uint nd = d / 16u;
    threadgroup float buf[2048];    // Q|K panels (2x16x64) or a V panel (16x128)
    threadgroup float ss[4160];     // 64 x 65
    threadgroup float rowm[64];
    threadgroup float rowl[64];
    threadgroup float rowc[64];
    threadgroup uint qrows[64];     // token of each query row (PAD if none)
    threadgroup uint krows[64];     // token of each key row in this chunk
    if (tid < 64u) {
        uint tok = PAD;
        if (p.mode == 0u) {
            uint r = qt * 64u + tid;
            if (r < p.sq) { tok = r; }
        } else {
            tok = slot[qt * 64u + tid];
        }
        qrows[tid] = tok;
        rowm[tid] = -1e30f;
        rowl[tid] = 0.0f;
    }
    // O block: rows ty + 16i, cols tx + 16j (j < 8) as two float4 per row.
    float4 o0a = float4(0.0f); float4 o0b = float4(0.0f);
    float4 o1a = float4(0.0f); float4 o1b = float4(0.0f);
    float4 o2a = float4(0.0f); float4 o2b = float4(0.0f);
    float4 o3a = float4(0.0f); float4 o3b = float4(0.0f);
    uint nchunks = (p.sk + 63u) / 64u;
    if (p.mode == 1u) { nchunks = p.topk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < nchunks; c++) {
        if (tid < 64u) {
            uint tok = PAD;
            if (p.mode == 0u) {
                uint r = c * 64u + tid;
                if (r < p.sk) { tok = r; }
            } else {
                uint tile = sel[(h * p.nb + qt) * p.topk + c];
                tok = slot[tile * 64u + tid];
            }
            krows[tid] = tok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S = Q*K^T over d in panels of 16.
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        float4 s2 = float4(0.0f);
        float4 s3 = float4(0.0f);
        for (uint d0 = 0u; d0 < d; d0 += 16u) {
            for (uint e = tid; e < 1024u; e += 256u) {
                uint r = e / 16u;
                uint kk = e % 16u;
                uint qtok = qrows[r];
                float qv = 0.0f;
                if (qtok != PAD) { qv = q[(h * p.sq + qtok) * d + d0 + kk]; }
                buf[kk * 64u + r] = qv;
                uint ktok = krows[r];
                float kv = 0.0f;
                if (ktok != PAD) {
                    uint g = (h * p.kstride + ktok) * d + d0 + kk;
                    kv = (p.half_kv != 0u) ? unpack_half(kh, g) : k[g];
                }
                buf[1024u + kk * 64u + r] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 16u; kk++) {
                uint o = kk * 64u;
                float4 b = float4(buf[1024u + o + tx], buf[1024u + o + tx + 16u], buf[1024u + o + tx + 32u], buf[1024u + o + tx + 48u]);
                s0 = fma(float4(buf[o + ty]), b, s0);
                s1 = fma(float4(buf[o + ty + 16u]), b, s1);
                s2 = fma(float4(buf[o + ty + 32u]), b, s2);
                s3 = fma(float4(buf[o + ty + 48u]), b, s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float svals[16] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w,
                           s2.x, s2.y, s2.z, s2.w, s3.x, s3.y, s3.z, s3.w};
        for (uint i = 0u; i < 4u; i++) {
            for (uint j = 0u; j < 4u; j++) {
                uint col = tx + 16u * j;
                float val = -1e30f;
                if (krows[col] != PAD) { val = svals[i * 4u + j] * p.scale_log2; }
                ss[(ty + 16u * i) * SS + col] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Online softmax, one thread per row.
        if (tid < 64u) {
            uint base = tid * SS;
            float mx = rowm[tid];
            for (uint j = 0u; j < 64u; j++) { mx = max(mx, ss[base + j]); }
            float corr = exp2(rowm[tid] - mx);
            float sum = 0.0f;
            for (uint j = 0u; j < 64u; j++) {
                float e = exp2(ss[base + j] - mx);
                ss[base + j] = e;
                sum = sum + e;
            }
            rowl[tid] = rowl[tid] * corr + sum;
            rowm[tid] = mx;
            rowc[tid] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float c0 = rowc[ty]; float c1 = rowc[ty + 16u]; float c2 = rowc[ty + 32u]; float c3 = rowc[ty + 48u];
        o0a = o0a * c0; o0b = o0b * c0;
        o1a = o1a * c1; o1b = o1b * c1;
        o2a = o2a * c2; o2b = o2b * c2;
        o3a = o3a * c3; o3b = o3b * c3;
        // O += P*V, keys in panels of 16.
        for (uint k0 = 0u; k0 < 64u; k0 += 16u) {
            for (uint e = tid; e < 16u * d; e += 256u) {
                uint kk = e / d;
                uint col = e % d;
                uint ktok = krows[k0 + kk];
                float vv = 0.0f;
                if (ktok != PAD) {
                    uint g = (h * p.kstride + ktok) * d + col;
                    vv = (p.half_kv != 0u) ? unpack_half(vh, g) : v[g];
                }
                buf[kk * 128u + col] = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 16u; kk++) {
                // V columns beyond d hold stale values; they only feed O
                // columns that are never stored.
                uint vo = kk * 128u + tx;
                float4 va = float4(buf[vo], buf[vo + 16u], buf[vo + 32u], buf[vo + 48u]);
                float4 vb = float4(buf[vo + 64u], buf[vo + 80u], buf[vo + 96u], buf[vo + 112u]);
                uint pc = k0 + kk;
                float4 p0 = float4(ss[ty * SS + pc]);
                float4 p1 = float4(ss[(ty + 16u) * SS + pc]);
                float4 p2 = float4(ss[(ty + 32u) * SS + pc]);
                float4 p3 = float4(ss[(ty + 48u) * SS + pc]);
                o0a = fma(p0, va, o0a); o0b = fma(p0, vb, o0b);
                o1a = fma(p1, va, o1a); o1b = fma(p1, vb, o1b);
                o2a = fma(p2, va, o2a); o2b = fma(p2, vb, o2b);
                o3a = fma(p3, va, o3a); o3b = fma(p3, vb, o3b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    float oa[16] = {o0a.x, o0a.y, o0a.z, o0a.w, o1a.x, o1a.y, o1a.z, o1a.w,
                    o2a.x, o2a.y, o2a.z, o2a.w, o3a.x, o3a.y, o3a.z, o3a.w};
    float ob[16] = {o0b.x, o0b.y, o0b.z, o0b.w, o1b.x, o1b.y, o1b.z, o1b.w,
                    o2b.x, o2b.y, o2b.z, o2b.w, o3b.x, o3b.y, o3b.z, o3b.w};
    for (uint i = 0u; i < 4u; i++) {
        uint r = ty + 16u * i;
        uint tok = qrows[r];
        if (tok == PAD) { continue; }
        float inv = 1.0f / rowl[r];
        for (uint j = 0u; j < nd; j++) {
            uint col = tx + 16u * j;
            float o = (j < 4u) ? oa[i * 4u + j] : ob[i * 4u + (j - 4u)];
            o = o * inv;
            if (p.mode == 1u) {
                o = o + coarse[(h * p.nb + qt) * d + col] * gate[(h * p.sq + tok) * d + col];
            }
            out[(tok * p.heads + h) * d + col] = o;
        }
    }
}
