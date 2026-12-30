// Portions of tinyasr.blood/kernels.metal, Apache-2.0, Copyright 2026 Mahimai Raja J.
// Manacost: only the FP32 front end, dispatched by metal/frontend.m.
// See packaging/BLOOD-NOTICE.txt and packaging/BLOOD-LICENSE.txt.
// tinyasr Zipformer2 encoder kernels. All FP32. Every kernel but mm is 1-D: one thread per output
// element, 256 threads per group, bounds-checked. Uint parameters come through buffer(15).
#include <metal_stdlib>
using namespace metal;

constant uint FC_BIAS [[function_constant(0)]];  // 1: add bias at the store
constant uint FC_ACT  [[function_constant(1)]];  // 0 none, 1 swoosh_l, 2 swoosh_r
constant uint FC_ADD  [[function_constant(2)]];  // 1: y += result (residual add)

static inline float softplus(float x) { return max(x, 0.0f) + log(1.0f + exp(-fabs(x))); }
static inline float swoosh_l(float x) { return softplus(x - 4.0f) - 0.08f * x - 0.035f; }
static inline float swoosh_r(float x) { return softplus(x - 1.0f) - 0.08f * x - 0.3132617f; }
static inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// ---------------------------------------------------------------------------------------------
// Y [rows, n_out] (=|+=) act(X [rows, n_in] * W^T + b). W row-major [n_out][n_in] (PyTorch).
// 64x64 output tiles, K step 32, 256 threads in 8 simdgroups (after whisper.blood / llama.blood
// mm_enc, MIT). n_in must be a multiple of 8; the K tail is zero-filled.
constant uint TR = 64, TO = 64, TK = 32, KS = 36, OS = 68;
struct MmP { uint n_in, n_out, rows; };

kernel void mm(const device float *w [[buffer(0)]], const device float *x [[buffer(1)]],
               device float *y [[buffer(2)]], const device float *bias [[buffer(3)]],
               constant MmP &p [[buffer(15)]],
               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct { float xs[TR * KS]; float ws[TK * OS]; } k;
        float out[TR * TO];
    } sm;
    const uint o0 = tg.x * TO, r0 = tg.y * TR;
    const uint wo = tid / 4, part = tid & 3;
    const bool w_ok = o0 + wo < p.n_out;
    const device float *wrow = w + ulong(w_ok ? o0 + wo : 0u) * p.n_in;
    const uint sr = 16 * (sg / 2), so = 32 * (sg & 1);
    simdgroup_float8x8 acc[2][4];
    for (uint a = 0; a < 2; a++) for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint xe0 = tid, xe1 = tid + 256;
    const uint xr0 = xe0 / (TK / 4), xc0 = (xe0 % (TK / 4)) * 4;
    const uint xr1 = xe1 / (TK / 4), xc1 = (xe1 % (TK / 4)) * 4;
    const bool x0_ok = r0 + xr0 < p.rows, x1_ok = r0 + xr1 < p.rows;
    const device float *x0 = x + ulong(x0_ok ? r0 + xr0 : 0u) * p.n_in + xc0;
    const device float *x1 = x + ulong(x1_ok ? r0 + xr1 : 0u) * p.n_in + xc1;
    for (uint k = 0; k < p.n_in; k += TK) {
        float4 a0 = (x0_ok && k + xc0 < p.n_in) ? float4(*(const device packed_float4 *)(x0 + k)) : float4(0.0f);
        float4 a1 = (x1_ok && k + xc1 < p.n_in) ? float4(*(const device packed_float4 *)(x1 + k)) : float4(0.0f);
        float4 wa = 0.0f, wb = 0.0f;
        if (w_ok && k + 8 * part < p.n_in) {
            const device packed_float4 *q = (const device packed_float4 *)(wrow + k + 8 * part);
            wa = float4(q[0]); wb = float4(q[1]);
        }
        *(threadgroup float4 *)(sm.k.xs + xr0 * KS + xc0) = a0;
        *(threadgroup float4 *)(sm.k.xs + xr1 * KS + xc1) = a1;
        threadgroup float *wc = sm.k.ws + wo;
        const uint j0 = 8 * part;
        wc[(j0 + 0) * OS] = wa.x; wc[(j0 + 1) * OS] = wa.y; wc[(j0 + 2) * OS] = wa.z; wc[(j0 + 3) * OS] = wa.w;
        wc[(j0 + 4) * OS] = wb.x; wc[(j0 + 5) * OS] = wb.y; wc[(j0 + 6) * OS] = wb.z; wc[(j0 + 7) * OS] = wb.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 xa[2], wt[4];
            for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], sm.k.xs + (sr + 8 * a) * KS + kk, KS);
            for (uint c = 0; c < 4; c++) simdgroup_load(wt[c], sm.k.ws + kk * OS + so + 8 * c, OS);
            for (uint a = 0; a < 2; a++) for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wt[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint a = 0; a < 2; a++) for (uint c = 0; c < 4; c++)
        simdgroup_store(acc[a][c], sm.out + (sr + 8 * a) * TO + so + 8 * c, TO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < TR * TO; e += 256) {
        const uint r = e / TO, c = e % TO;
        if (r0 + r < p.rows && o0 + c < p.n_out) {
            float v = sm.out[e];
            if (FC_BIAS) v += bias[o0 + c];
            if (FC_ACT == 1) v = swoosh_l(v);
            if (FC_ACT == 2) v = swoosh_r(v);
            const ulong at = ulong(r0 + r) * p.n_out + o0 + c;
            if (FC_ADD) y[at] += v; else y[at] = v;
        }
    }
}


kernel void conv3(const device float *x [[buffer(0)]], const device float *w [[buffer(1)]], const device float *b [[buffer(2)]],
                  device float *y [[buffer(3)]], constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    const uint to = p[0], fo = p[1], cout = p[2], cin = p[3], f = p[4], st = p[5], sf = p[6], pf = p[7];
    if (g >= to * fo * cout) return;
    const uint co = g % cout, j = (g / cout) % fo, i = g / (cout * fo);
    float a = b[co];
    for (uint aa = 0; aa < 3; aa++) {
        const uint tt = i * st + aa;
        for (uint bb = 0; bb < 3; bb++) {
            const uint fp = j * sf + bb;
            if (fp < pf || fp - pf >= f) continue;
            const device float *xr = x + (ulong(tt) * f + fp - pf) * cin;
            const device float *wr = w + (co * cin) * 9 + aa * 3 + bb;
            for (uint ci = 0; ci < cin; ci++) a += wr[ci * 9] * xr[ci];
        }
    }
    y[g] = swoosh_r(a);
}

kernel void im2col3(const device float *x [[buffer(0)]], device float *col [[buffer(1)]],
                    constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    const uint to = p[0], fo = p[1], cin = p[2], f = p[3], st = p[4], sf = p[5], pf = p[6];
    const uint kn = 9 * cin;
    if (g >= to * fo * kn) return;
    const uint ci = g % cin, ab = (g / cin) % 9, r = g / kn, j = r % fo, i = r / fo;
    const uint aa = ab / 3, bb = ab % 3, tt = i * st + aa, fp = j * sf + bb;
    col[g] = (fp < pf || fp - pf >= f) ? 0.0f : x[(ulong(tt) * f + fp - pf) * cin + ci];
}

kernel void dw7x4(const device float *x [[buffer(0)]], const device float *w [[buffer(1)]], const device float *b [[buffer(2)]],
                  device float *y [[buffer(3)]], constant uint *p [[buffer(15)]], uint g [[thread_position_in_grid]])
{
    const uint tc = p[0], fw = p[1], ch = p[2], tb = (tc + 3) / 4;
    if (g >= tb * fw * ch) return;
    const uint c = g % ch, f = (g / ch) % fw, i0 = 4 * (g / (ch * fw));
    float wk[49];
    for (uint q = 0; q < 49; q++) wk[q] = w[c * 49 + q];
    float a[4];
    for (uint r = 0; r < 4; r++) a[r] = b[c];
    // input row u = i0 + r + dt - 3, for dt in 0..7: rows i0-3 .. i0+6
    for (uint s = 0; s < 10; s++) {
        if (i0 + s < 3 || i0 + s - 3 >= tc) continue;
        const device float *xr = x + ulong(i0 + s - 3) * fw * ch + c;
        float xv[7];
        for (uint df = 0; df < 7; df++) {
            const bool ok = f + df >= 3 && f + df - 3 < fw;
            xv[df] = ok ? xr[ulong(f + df - 3) * ch] : 0.0f;
        }
        for (uint r = 0; r < 4; r++) {
            if (s < r || s - r >= 7) continue;
            const uint dt = s - r;
            for (uint df = 0; df < 7; df++) {
                if (f + df < 3 || f + df - 3 >= fw) continue;
                a[r] += wk[dt * 7 + df] * xv[df];
            }
        }
    }
    for (uint r = 0; r < 4; r++) if (i0 + r < tc) y[(ulong(i0 + r) * fw + f) * ch + c] = a[r];
}
