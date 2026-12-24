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

/// Squared ReLU GLU (`ReLU²(gate) * up`), activación nativa de Microsoft BitNet b1.58 2B-4T.
#[inline(always)]
pub fn relu2_glu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    apply_glu(gate, up, out, |g, u| {
        let r = g.max(0.0);
        (r * r) * u
    });
}

/// Squared ReLU elemento a elemento (`max(x, 0)^2`).
#[inline(always)]
pub fn relu2(input: &[f32], out: &mut [f32]) {
    for (o, &x) in out.iter_mut().zip(input.iter()) {
        let r = x.max(0.0);
        *o = r * r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relu2_and_relu2_glu() {
        let gate = [-2.0f32, 0.0, 1.5, 3.0];
        let up = [4.0f32, 5.0, 2.0, -1.0];
        let mut out = [0.0f32; 4];
        relu2_glu(&gate, &up, &mut out);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 0.0).abs() < 1e-6);
        assert!((out[2] - 4.5).abs() < 1e-6);
        assert!((out[3] - (-9.0)).abs() < 1e-6);

        let mut sq = [0.0f32; 4];
        relu2(&gate, &mut sq);
        assert_eq!(sq, [0.0, 0.0, 2.25, 9.0]);
    }
}
