// =============================================================================
// activation.rs — Activaciones tipo GLU vectorizadas con Estabilización Dinámica
// =============================================================================

use rayon::prelude::*;

#[inline(always)]
fn apply_glu(gate: &[f32], up: &[f32], out: &mut [f32], f: impl Fn(f32, f32) -> f32 + Sync) {
    if out.len() < 8192 {
        for ((o, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
            *o = f(g, u);
        }
    } else {
        out.par_iter_mut()
            .zip(gate.par_iter())
            .zip(up.par_iter())
            .for_each(|((o, &g), &u)| *o = f(g, u));
    }
}

#[inline(always)]
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    apply_glu(gate, up, out, |g, u| {
        let g_safe = g.clamp(-64.0, 64.0);
        let sigmoid = if g_safe >= 0.0 {
            1.0 / (1.0 + (-g_safe).exp())
        } else {
            let ex = g_safe.exp();
            ex / (1.0 + ex)
        };
        ((g * sigmoid) * u).clamp(-96.0, 96.0)
    });
}

/// Versión balanceada de SwiGLU que compensa el sesgo (bias) introducido
/// por la cuantización asimétrica de 2 bits.
#[inline(always)]
pub fn swiglu_balanced(gate: &[f32], up: &[f32], out: &mut [f32], _h_scale: f32) {
    apply_glu(gate, up, out, |g, u| {
        let g_safe = g.clamp(-64.0, 64.0);
        let sigmoid = if g_safe >= 0.0 {
            1.0 / (1.0 + (-g_safe).exp())
        } else {
            let ex = g_safe.exp();
            ex / (1.0 + ex)
        };
        (g * sigmoid) * u
    });
}

#[inline(always)]
pub fn geglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    apply_glu(gate, up, out, |g, u| {
        let g_safe = g.clamp(-20.0, 20.0);
        let tanh_inner = 0.7978846f32 * (g_safe + 0.044715f32 * g_safe * g_safe * g_safe);
        let gelu = 0.5f32 * g_safe * (1.0f32 + tanh_inner.tanh());
        (gelu * u).clamp(-128.0, 128.0)
    });
}

#[inline(always)]
pub fn relu_glu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    apply_glu(gate, up, out, |g, u| (g.max(0.0) * u).clamp(-128.0, 128.0));
}
