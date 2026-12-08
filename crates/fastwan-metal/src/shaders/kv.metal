// K/V cache store: rows row0 .. row0 + len of every head of src ([heads, n, d])
// into the cache at row dst_row of each head, heads `stride` rows apart. One
// dispatch per run of slots for all heads. half_kv = 1: the cache holds
// f16 pairs packed in u32 (d and the offsets even), one thread per pair;
// half_kv = 0: f32 bits, one thread per value.
struct P { uint n; uint row0; uint len; uint heads; uint d; uint dst_row; uint stride; uint half_kv; };

kernel void FN(constant P& p [[buffer(0)]],
               device const float* src [[buffer(1)]],
               device uint* dst [[buffer(2)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    uint per = (p.half_kv != 0u) ? 2u : 1u;
    uint row_items = p.d / per;
    if (i >= p.heads * p.len * row_items) { return; }
    uint c = (i % row_items) * per;
    uint r = (i / row_items) % p.len;
    uint h = i / (row_items * p.len);
    uint s = (h * p.n + p.row0 + r) * p.d + c;
    uint o = (h * p.stride + p.dst_row + r) * p.d + c;
    if (p.half_kv != 0u) {
        dst[o / 2u] = as_type<uint>(half2(src[s], src[s + 1u]));
    } else {
        dst[o] = as_type<uint>(src[s]);
    }
}
