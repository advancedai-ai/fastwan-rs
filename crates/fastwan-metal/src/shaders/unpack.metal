// 8-bit RGBA words [frames, plane] -> planar RGB [frames, 3, plane] as
// byte / 255 (Backend::unpack_rgba8), one thread per output value.
struct P { uint n; uint plane; uint _a; uint _b; };

kernel void FN(constant P& pp [[buffer(0)]],
               device float* out [[buffer(1)]],
               device const uint* src [[buffer(2)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= pp.n) { return; }
    uint p = i % pp.plane;
    uint fc = i / pp.plane;
    uint f = fc / 3u;
    uint c = fc % 3u;
    out[i] = float((src[f * pp.plane + p] >> (8u * c)) & 255u) / 255.0f;
}
