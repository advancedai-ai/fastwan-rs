// Packed 8-bit RGBA frames (Backend::pack_rgba8), one thread per pixel.
// src [skip + frames, 3*p^2, h, w] (pixel-shuffled RGB), optional base
// [skip + frames, h, w] packed 8-bit RGBA added (/255) after a nearest x p
// upsample; out holds one R | G<<8 | B<<16 | 255<<24 word per pixel.
// `down` (divides p) averages each down x down block of the shuffled image
// after the residual and clamp, before rounding (x2 = x4 network + 2x2 box).
struct P { uint n; uint skip; uint h; uint w; uint p; uint has_base; uint down; uint _pad; };

uint q8(float v) {
    return uint(clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

// One sample of the shuffled image at (y, x) in frame f, residual added, clamped.
float3 sample_fn(device const float* src, device const uint* base, constant P& pp, uint f, uint y, uint x) {
    uint p = pp.p;
    uint plane = pp.h * pp.w;
    uint at = (y / p) * pp.w + x / p;
    uint s0 = f * 3u * p * p + (y % p) * p + x % p;
    float3 v = float3(src[s0 * plane + at], src[(s0 + p * p) * plane + at], src[(s0 + 2u * p * p) * plane + at]);
    if (pp.has_base != 0u) {
        uint wd = base[f * plane + at];
        v = v + float3(float(wd & 255u), float((wd >> 8u) & 255u), float((wd >> 16u) & 255u)) / 255.0f;
    }
    return clamp(v, float3(0.0f), float3(1.0f));
}

kernel void FN(constant P& pp [[buffer(0)]],
               device uint* out [[buffer(1)]],
               device const float* src [[buffer(2)]],
               device const uint* base [[buffer(3)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= pp.n) { return; }
    uint d = pp.down;
    uint ow = pp.w * pp.p / d;
    uint oh = pp.h * pp.p / d;
    uint f = i / (oh * ow) + pp.skip;
    uint y = ((i / ow) % oh) * d;
    uint x = (i % ow) * d;
    float3 acc = float3(0.0f);
    for (uint dy = 0u; dy < d; dy++) {
        for (uint dx = 0u; dx < d; dx++) {
            acc = acc + sample_fn(src, base, pp, f, y + dy, x + dx);
        }
    }
    float3 c = acc / float(d * d);
    out[i] = q8(c.x) | (q8(c.y) << 8u) | (q8(c.z) << 16u) | 0xff000000u;
}
