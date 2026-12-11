// Small elementwise kernels, one thread per output element, 256 per group.
//   op 0 gate_residual: x[i] += y[i] * aux[gate*dim + i % dim]
//   op 1 dmd_step:      x0 = x - s0*y; x = has_aux ? (1-s1)*x0 + s1*aux : x0
//   op 2 tanh_clamp:    x = tanh(x / s0) * s0
//   op 3 patchify:      x[tok, f] = y[latent]       (gather)
//   op 4 unpatchify:    x[latent] = y[tok, f]       (gather)
//   op 5 add_act:       x[c + i] = act(x[c + i] + y[t + i])   (act: gelu when gate != 0)
struct P { uint n; uint op; uint dim; uint gate; uint has_aux; uint c; uint t; uint hh; uint ww; uint pp; float s0; float s1; };

kernel void FN(constant P& p [[buffer(0)]],
               device float* x [[buffer(1)]],
               device const float* y [[buffer(2)]],
               device const float* aux [[buffer(3)]],
               uint3 lid [[thread_position_in_threadgroup]],
               uint3 wid [[threadgroup_position_in_grid]],
               uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    if (p.op == 0u) {
        x[i] = x[i] + y[i] * aux[p.gate * p.dim + i % p.dim];
    } else if (p.op == 1u) {
        float x0 = x[i] - p.s0 * y[i];
        if (p.has_aux != 0u) { x[i] = (1.0f - p.s1) * x0 + p.s1 * aux[i]; }
        else { x[i] = x0; }
    } else if (p.op == 2u) {
        x[i] = tanh_safe(x[i] / p.s0) * p.s0;
    } else if (p.op == 3u) {
        // i = tok*F + f, f = c'*p^2 + kh*p + kw
        uint f = p.c * p.pp * p.pp;
        uint tok = i / f;
        uint fi = i % f;
        uint cc = fi / (p.pp * p.pp);
        uint kh = (fi / p.pp) % p.pp;
        uint kw = fi % p.pp;
        uint gw = p.ww / p.pp;
        uint gh = p.hh / p.pp;
        uint tt = tok / (gh * gw);
        uint yy = (tok / gw) % gh;
        uint xg = tok % gw;
        x[i] = y[((cc * p.t + tt) * p.hh + yy * p.pp + kh) * p.ww + xg * p.pp + kw];
    } else if (p.op == 5u) {
        float v = x[p.c + i] + y[p.t + i];
        x[p.c + i] = p.gate != 0u ? gelu_tanh(v) : v;
    } else {
        // i = ((c'*t + tt)*hh + y)*ww + xx
        uint xx = i % p.ww;
        uint yy = (i / p.ww) % p.hh;
        uint tt = (i / (p.ww * p.hh)) % p.t;
        uint cc = i / (p.ww * p.hh * p.t);
        uint gw = p.ww / p.pp;
        uint gh = p.hh / p.pp;
        uint tok = (tt * gh + yy / p.pp) * gw + xx / p.pp;
        uint f = p.c * p.pp * p.pp;
        x[i] = y[tok * f + ((yy % p.pp) * p.pp + xx % p.pp) * p.c + cc];
    }
}
