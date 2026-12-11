// Shared by every kernel in this crate. `FN` is replaced by the pipeline
// key when the library is built (one function per pipeline, so the f32 /
// f16 / Q8 / Q4 variants of a kernel are distinct functions).
#include <metal_stdlib>
using namespace metal;

// GELU (tanh approx) and tanh via exp, clamped: the WGSL tanh overflowed to
// NaN on some drivers, and the same formula is used here.
float gelu_tanh(float x) {
    float c = 0.7978845608f;
    float u = c * (x + 0.044715f * x * x * x);
    float e = exp(-2.0f * fabs(u));
    float t = sign(u) * (1.0f - e) / (1.0f + e);
    return 0.5f * x * (1.0f + t);
}
float tanh_safe(float u) {
    float e = exp(-2.0f * fabs(u));
    return sign(u) * (1.0f - e) / (1.0f + e);
}
// Linear threadgroup index of a (possibly 2-D folded) dispatch.
uint wg_index(uint3 wid, uint3 nwg) {
    return wid.x + wid.y * nwg.x;
}
// One f16 value out of a packed u32 pair (index i of a row of pairs).
float unpack_f16(device const uint* w, uint i) {
    half2 h = as_type<half2>(w[i >> 1u]);
    return (i & 1u) == 0u ? float(h.x) : float(h.y);
}
