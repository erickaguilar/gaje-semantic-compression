// =============================================================================
// cache — ForwardCache: activaciones guardadas durante el forward original
// =============================================================================
//
// Este módulo implementa backprop estándar con caché de activaciones (el
// diseño que sustituye al doble-forward descartado en Fase 4). El forward
// guarda las activaciones intermedias de cada bloque y el backward las
// consume tal cual (SIN re-forward), garantizando que los gradientes
// correspondan al grafo computacional real que produjo la salida.
use crate::nn::block::RustGenomicBlock;
use crate::nn::linear::GenomicLinear;

/// Activaciones de un bloque necesarias para su backward.
pub struct BlockCache {
    /// Entrada al bloque (pre-norm).
    pub x: Vec<f32>,
    /// Salida del rmsnorm de atención (entrada a qkv).
    pub x_norm: Vec<f32>,
    /// q antes de QK-Norm (si q_norm está activo).
    pub q_pre_norm: Vec<f32>,
    /// k antes de QK-Norm (si k_norm está activo).
    pub k_pre_norm: Vec<f32>,
    /// q con RoPE aplicado (para el backward de atención).
    pub q_rope: Vec<f32>,
    /// Pesos softmax por (head, token) del paso actual.
    pub softmax_weights: Vec<f32>,
    /// Salida cruda de atención (pre-SubLN si attn_sub_norm está activo).
    pub attn_out_raw: Vec<f32>,
    /// Entrada efectiva a w_o (post-SubLN si attn_sub_norm está activo).
    pub attn_out: Vec<f32>,
    /// x + proj_attn (residual de atención).
    pub x_post_attn: Vec<f32>,
    /// Salida del rmsnorm de FFN (entrada a gate/up).
    pub x_ffn_n: Vec<f32>,
    /// Activación gate (SwiGLU / GeGLU / ReLU²).
    pub gate: Vec<f32>,
    /// Activación up.
    pub up: Vec<f32>,
    /// Salida cruda de activación FFN (pre-SubLN si ffn_sub_norm está activo).
    pub ffn_out_raw: Vec<f32>,
    /// Entrada efectiva a w_down (post-SubLN si ffn_sub_norm está activo).
    pub ffn_out: Vec<f32>,
}

impl RustGenomicBlock {
    /// Forward con caché de activaciones. Devuelve (salida, caché).
    pub fn forward_core_cached(
        &mut self,
        x: Vec<f32>,
        pos: usize,
    ) -> Result<(Vec<f32>, BlockCache), String> {
        let modulation = None;
        let x_norm = if !self.attn.rmsnorm_weight.is_empty() {
            unsafe {
                crate::compute::kernels::rms_norm(&x, &self.attn.rmsnorm_weight, self.attn.eps)
            }
        } else {
            x.clone()
        };
        let (q, k, v) = if let Some(ref qkv) = self.fused_qkv {
            let qkv_out = qkv.forward_core(x_norm.clone(), modulation, true)?;
            let q_dim = self.attn.n_head * self.attn.head_dim;
            let kv_dim = self.attn.n_head_kv * self.attn.head_dim;
            let q = qkv_out[0..q_dim].to_vec();
            let k = qkv_out[q_dim..q_dim + kv_dim].to_vec();
            let v = qkv_out[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec();
            (q, k, v)
        } else {
            GenomicLinear::forward_fused_3(
                &self.q_gen,
                &self.k_gen,
                &self.v_gen,
                &x_norm,
                modulation,
            )?
        };
        let q_pre_norm = if self.attn.q_norm.is_some() {
            q.clone()
        } else {
            Vec::new()
        };
        let k_pre_norm = if self.attn.k_norm.is_some() {
            k.clone()
        } else {
            Vec::new()
        };
        let (attn_out_raw, softmax_weights, q_rope) =
            self.attn.forward_attention_cached(q, k, v, pos)?;
        let attn_out = if let Some(ref sub_norm) = self.attn_sub_norm {
            if sub_norm.len() == attn_out_raw.len() {
                unsafe { crate::compute::kernels::rms_norm(&attn_out_raw, sub_norm, self.eps) }
            } else {
                attn_out_raw.clone()
            }
        } else {
            attn_out_raw.clone()
        };
        let proj_attn = self.w_o.forward_core(attn_out.clone(), modulation, true)?;

        let mut x_post_attn = x.clone();
        for i in 0..x.len() {
            x_post_attn[i] += proj_attn[i];
        }
        let x_ffn_n =
            unsafe { crate::compute::kernels::rms_norm(&x_post_attn, &self.ffn_norm, self.eps) };
        let (gate, up) = if let Some(ref gu) = self.fused_gate_up {
            let gu_out = gu.forward_core(x_ffn_n.clone(), modulation, true)?;
            let ffn_dim = gu_out.len() / 2;
            let gate = gu_out[0..ffn_dim].to_vec();
            let up = gu_out[ffn_dim..2 * ffn_dim].to_vec();
            (gate, up)
        } else {
            GenomicLinear::forward_fused_2(&self.gate_gen, &self.up_gen, &x_ffn_n, modulation)?
        };

        let mut ffn_out_raw = vec![0.0f32; gate.len()];
        if self.act_fn == "geglu" {
            crate::compute::kernels::geglu(&gate, &up, &mut ffn_out_raw);
        } else if self.act_fn == "relu2" || self.act_fn == "relu2_glu" {
            crate::compute::kernels::relu2_glu(&gate, &up, &mut ffn_out_raw);
        } else if self.act_fn == "reluglu" || self.act_fn == "relu_glu" {
            crate::compute::kernels::relu_glu(&gate, &up, &mut ffn_out_raw);
        } else {
            crate::compute::kernels::swiglu_balanced(&gate, &up, &mut ffn_out_raw, self.h_scale);
        }
        let ffn_out = if let Some(ref sub_norm) = self.ffn_sub_norm {
            if sub_norm.len() == ffn_out_raw.len() {
                unsafe { crate::compute::kernels::rms_norm(&ffn_out_raw, sub_norm, self.eps) }
            } else {
                ffn_out_raw.clone()
            }
        } else {
            ffn_out_raw.clone()
        };
        let proj_ffn = self
            .w_down
            .forward_core(ffn_out.clone(), modulation, true)?;

        let mut final_out = x_post_attn.clone();
        for i in 0..final_out.len() {
            final_out[i] += proj_ffn[i];
        }

        let cache = BlockCache {
            x,
            x_norm,
            q_pre_norm,
            k_pre_norm,
            q_rope,
            softmax_weights,
            attn_out_raw,
            attn_out,
            x_post_attn,
            x_ffn_n,
            gate,
            up,
            ffn_out_raw,
            ffn_out,
        };
        Ok((final_out, cache))
    }

    /// Backward con caché de activaciones (sin re-forward). Devuelve dL/dx.
    /// Aplica grad-clipping global (`gclip`) y lr del bloque.
    pub fn backward_core_cached(
        &mut self,
        c: &BlockCache,
        mut d_out: Vec<f32>,
        lr: f32,
        gclip: f32,
    ) -> Result<Vec<f32>, String> {
        let clip = |v: &mut Vec<f32>| {
            if gclip > 0.0 {
                for x in v.iter_mut() {
                    *x = x.clamp(-gclip, gclip);
                }
            }
        };
        clip(&mut d_out);

        // ---- FFN (SwiGLU / GeGLU / ReLU²) + SubLN opcional ----
        let d_ffn_post = self.w_down.backward_core(d_out.clone())?;
        let d_ffn_out = if let Some(ref sub_norm) = self.ffn_sub_norm {
            if sub_norm.len() == c.ffn_out_raw.len() {
                crate::compute::kernels::rms_norm_backward(
                    &c.ffn_out_raw,
                    &d_ffn_post,
                    sub_norm,
                    self.eps,
                )
            } else {
                d_ffn_post
            }
        } else {
            d_ffn_post
        };
        let mut d_gate = vec![0.0f32; c.gate.len()];
        let mut d_up = vec![0.0f32; c.up.len()];
        if self.act_fn == "relu2" || self.act_fn == "relu2_glu" {
            for i in 0..c.gate.len() {
                let g = c.gate[i];
                let u = c.up[i];
                if g > 0.0 {
                    d_gate[i] = d_ffn_out[i] * (2.0 * g) * u;
                    d_up[i] = d_ffn_out[i] * (g * g);
                }
            }
        } else if self.act_fn == "geglu" {
            let k = (2.0f32 / std::f32::consts::PI).sqrt();
            for i in 0..c.gate.len() {
                let g = c.gate[i];
                let u = c.up[i];
                let inner = k * (g + 0.044715 * g * g * g);
                let th = inner.tanh();
                let gelu = 0.5 * g * (1.0 + th);
                let sech2 = 1.0 - th * th;
                let gelu_p =
                    0.5 * (1.0 + th) + 0.5 * g * sech2 * k * (1.0 + 3.0 * 0.044715 * g * g);
                d_gate[i] = d_ffn_out[i] * gelu_p * u;
                d_up[i] = d_ffn_out[i] * gelu;
            }
        } else if self.act_fn == "reluglu" || self.act_fn == "relu_glu" {
            for i in 0..c.gate.len() {
                let g = c.gate[i];
                let u = c.up[i];
                if g > 0.0 {
                    d_gate[i] = d_ffn_out[i] * u;
                    d_up[i] = d_ffn_out[i] * g;
                }
            }
        } else {
            for i in 0..c.gate.len() {
                let g = c.gate[i];
                let u = c.up[i];
                let s = 1.0 / (1.0 + (-g).exp());
                let silu = g * s;
                let silu_p = s * (1.0 + g * (1.0 - s));
                d_gate[i] = d_ffn_out[i] * silu_p * u;
                d_up[i] = d_ffn_out[i] * silu;
            }
        }
        clip(&mut d_gate);
        clip(&mut d_up);
        self.w_down
            .refine_with_grads_core(c.ffn_out.clone(), d_out.clone(), lr)?;
        if let Some(gu) = &mut self.fused_gate_up {
            let mut d_gup = d_gate.clone();
            d_gup.extend(&d_up);
            gu.refine_with_grads_core(c.x_ffn_n.clone(), d_gup, lr)?;
        } else {
            self.gate_gen
                .refine_with_grads_core(c.x_ffn_n.clone(), d_gate.clone(), lr)?;
            self.up_gen
                .refine_with_grads_core(c.x_ffn_n.clone(), d_up.clone(), lr)?;
        }

        // Gradiente w.r.t. x_ffn_n -> ffn_norm backward -> x_post_attn
        let mut d_x_ffn_n = if let Some(gu) = &mut self.fused_gate_up {
            let mut d_gup = d_gate.clone();
            d_gup.extend(&d_up);
            gu.backward_core(d_gup)?
        } else {
            let d_xffn_g = self.gate_gen.backward_core(d_gate)?;
            let d_xffn_u = self.up_gen.backward_core(d_up)?;
            let mut v = vec![0.0f32; c.x_ffn_n.len()];
            for i in 0..v.len() {
                v[i] = d_xffn_g[i] + d_xffn_u[i];
            }
            v
        };
        clip(&mut d_x_ffn_n);
        let d_x_post_attn = crate::compute::kernels::rms_norm_backward(
            &c.x_post_attn,
            &d_x_ffn_n,
            &self.ffn_norm,
            self.eps,
        );

        // final_out = x_post_attn + proj_ffn  =>  d_x_post = d_out + ffn_norm_backward
        let mut d_x_post = vec![0.0f32; c.x_post_attn.len()];
        for i in 0..d_x_post.len() {
            d_x_post[i] = d_out[i] + d_x_post_attn[i];
        }

        // ---- Atención (+ SubLN y QK-Norm opcionales) ----
        let d_attn_post = self.w_o.backward_core(d_x_post.clone())?;
        self.w_o
            .refine_with_grads_core(c.attn_out.clone(), d_x_post.clone(), lr)?;
        let d_attn_out = if let Some(ref sub_norm) = self.attn_sub_norm {
            if sub_norm.len() == c.attn_out_raw.len() {
                crate::compute::kernels::rms_norm_backward(
                    &c.attn_out_raw,
                    &d_attn_post,
                    sub_norm,
                    self.eps,
                )
            } else {
                d_attn_post
            }
        } else {
            d_attn_post
        };
        let (mut d_q, mut d_k, mut d_v) =
            self.attn
                .backward_attention_core(&d_attn_out, &c.q_rope, &c.softmax_weights)?;
        if let Some(ref qn) = self.attn.q_norm {
            crate::nn::attention::apply_head_rms_norm_backward(
                &c.q_pre_norm,
                &mut d_q,
                self.attn.n_head,
                self.attn.head_dim,
                qn,
                self.attn.eps,
            );
        }
        if let Some(ref kn) = self.attn.k_norm {
            crate::nn::attention::apply_head_rms_norm_backward(
                &c.k_pre_norm,
                &mut d_k,
                self.attn.n_head_kv,
                self.attn.head_dim,
                kn,
                self.attn.eps,
            );
        }
        clip(&mut d_q);
        clip(&mut d_k);
        clip(&mut d_v);

        if let Some(qkv) = &mut self.fused_qkv {
            let mut d_qkv = d_q.clone();
            d_qkv.extend(&d_k);
            d_qkv.extend(&d_v);
            qkv.refine_with_grads_core(c.x_norm.clone(), d_qkv, lr)?;
        } else {
            self.q_gen
                .refine_with_grads_core(c.x_norm.clone(), d_q.clone(), lr)?;
            self.k_gen
                .refine_with_grads_core(c.x_norm.clone(), d_k.clone(), lr)?;
            self.v_gen
                .refine_with_grads_core(c.x_norm.clone(), d_v.clone(), lr)?;
        }

        let mut d_x_norm = if let Some(qkv) = &mut self.fused_qkv {
            let mut d_qkv = d_q.clone();
            d_qkv.extend(&d_k);
            d_qkv.extend(&d_v);
            qkv.backward_core(d_qkv)?
        } else {
            let d_xn_q = self.q_gen.backward_core(d_q)?;
            let d_xn_k = self.k_gen.backward_core(d_k)?;
            let d_xn_v = self.v_gen.backward_core(d_v)?;
            let mut v = vec![0.0f32; c.x.len()];
            for i in 0..v.len() {
                v[i] = d_xn_q[i] + d_xn_k[i] + d_xn_v[i];
            }
            v
        };
        clip(&mut d_x_norm);

        // d_x_norm es el gradiente w.r.t. x_norm (rmsnorm(x)); hay que
        // atravesar el backward del rmsnorm de atención para llegar a x.
        let d_x_attn = crate::compute::kernels::rms_norm_backward(
            &c.x,
            &d_x_norm,
            &self.attn.rmsnorm_weight,
            self.attn.eps,
        );
        let mut d_x = vec![0.0f32; c.x.len()];
        for i in 0..d_x.len() {
            d_x[i] = d_x_post[i] + d_x_attn[i];
        }
        Ok(d_x)
    }

    /// Backward de un token acumulando `(x_t, d_y_t)` en `BlockGradAccum` SIN mutar pesos
    /// todavía, permitiendo una sola pasada paralela de actualización al cierre de la secuencia.
    pub fn backward_core_cached_accum(
        &mut self,
        c: &BlockCache,
        mut d_out: Vec<f32>,
        gclip: f32,
        accum: &mut BlockGradAccum,
    ) -> Result<Vec<f32>, String> {
        let clip = |v: &mut Vec<f32>| {
            if gclip > 0.0 {
                for x in v.iter_mut() {
                    *x = x.clamp(-gclip, gclip);
                }
            }
        };
        clip(&mut d_out);

        // ---- FFN + SubLN opcional ----
        let d_ffn_post = self.w_down.backward_core(d_out.clone())?;
        let d_ffn_out = if let Some(ref sub_norm) = self.ffn_sub_norm {
            if sub_norm.len() == c.ffn_out_raw.len() {
                crate::compute::kernels::rms_norm_backward(
                    &c.ffn_out_raw,
                    &d_ffn_post,
                    sub_norm,
                    self.eps,
                )
            } else {
                d_ffn_post
            }
        } else {
            d_ffn_post
        };

        let mut d_gate = vec![0.0f32; c.gate.len()];
        let mut d_up = vec![0.0f32; c.up.len()];
        if self.act_fn == "relu2" || self.act_fn == "relu2_glu" {
            for i in 0..c.gate.len() {
                let g = c.gate[i];
                let u = c.up[i];
                if g > 0.0 {
                    d_gate[i] = d_ffn_out[i] * (2.0 * g) * u;
                    d_up[i] = d_ffn_out[i] * (g * g);
                }
            }
        } else if self.act_fn == "geglu" {
            let k = (2.0f32 / std::f32::consts::PI).sqrt();
            for i in 0..c.gate.len() {
                let g = c.gate[i];
                let u = c.up[i];
                let inner = k * (g + 0.044715 * g * g * g);
                let th = inner.tanh();
                let gelu = 0.5 * g * (1.0 + th);
                let sech2 = 1.0 - th * th;
                let gelu_p =
                    0.5 * (1.0 + th) + 0.5 * g * sech2 * k * (1.0 + 3.0 * 0.044715 * g * g);
                d_gate[i] = d_ffn_out[i] * gelu_p * u;
                d_up[i] = d_ffn_out[i] * gelu;
            }
        } else if self.act_fn == "reluglu" || self.act_fn == "relu_glu" {
            for i in 0..c.gate.len() {
                let g = c.gate[i];
                let u = c.up[i];
                if g > 0.0 {
                    d_gate[i] = d_ffn_out[i] * u;
                    d_up[i] = d_ffn_out[i] * g;
                }
            }
        } else {
            for i in 0..c.gate.len() {
                let g = c.gate[i];
                let u = c.up[i];
                let s = 1.0 / (1.0 + (-g).exp());
                let silu = g * s;
                let silu_p = s * (1.0 + g * (1.0 - s));
                d_gate[i] = d_ffn_out[i] * silu_p * u;
                d_up[i] = d_ffn_out[i] * silu;
            }
        }
        clip(&mut d_gate);
        clip(&mut d_up);

        accum.w_down_in.push(c.ffn_out.clone());
        accum.w_down_grad.push(d_out.clone());
        accum.ffn_in.push(c.x_ffn_n.clone());
        accum.d_gate.push(d_gate.clone());
        accum.d_up.push(d_up.clone());

        let mut d_x_ffn_n = if let Some(gu) = &self.fused_gate_up {
            let mut d_gup = d_gate;
            d_gup.extend(&d_up);
            gu.backward_core(d_gup)?
        } else {
            let d_xffn_g = self.gate_gen.backward_core(d_gate)?;
            let d_xffn_u = self.up_gen.backward_core(d_up)?;
            let mut v = vec![0.0f32; c.x_ffn_n.len()];
            for i in 0..v.len() {
                v[i] = d_xffn_g[i] + d_xffn_u[i];
            }
            v
        };
        clip(&mut d_x_ffn_n);
        let d_x_post_attn = crate::compute::kernels::rms_norm_backward(
            &c.x_post_attn,
            &d_x_ffn_n,
            &self.ffn_norm,
            self.eps,
        );

        let mut d_x_post = vec![0.0f32; c.x_post_attn.len()];
        for i in 0..d_x_post.len() {
            d_x_post[i] = d_out[i] + d_x_post_attn[i];
        }

        // ---- Atención (+ SubLN y QK-Norm opcionales) ----
        let d_attn_post = self.w_o.backward_core(d_x_post.clone())?;
        accum.w_o_in.push(c.attn_out.clone());
        accum.w_o_grad.push(d_x_post.clone());

        let d_attn_out = if let Some(ref sub_norm) = self.attn_sub_norm {
            if sub_norm.len() == c.attn_out_raw.len() {
                crate::compute::kernels::rms_norm_backward(
                    &c.attn_out_raw,
                    &d_attn_post,
                    sub_norm,
                    self.eps,
                )
            } else {
                d_attn_post
            }
        } else {
            d_attn_post
        };

        let (mut d_q, mut d_k, mut d_v) =
            self.attn
                .backward_attention_core(&d_attn_out, &c.q_rope, &c.softmax_weights)?;
        if let Some(ref qn) = self.attn.q_norm {
            crate::nn::attention::apply_head_rms_norm_backward(
                &c.q_pre_norm,
                &mut d_q,
                self.attn.n_head,
                self.attn.head_dim,
                qn,
                self.attn.eps,
            );
        }
        if let Some(ref kn) = self.attn.k_norm {
            crate::nn::attention::apply_head_rms_norm_backward(
                &c.k_pre_norm,
                &mut d_k,
                self.attn.n_head_kv,
                self.attn.head_dim,
                kn,
                self.attn.eps,
            );
        }
        clip(&mut d_q);
        clip(&mut d_k);
        clip(&mut d_v);

        accum.attn_in.push(c.x_norm.clone());
        accum.d_q.push(d_q.clone());
        accum.d_k.push(d_k.clone());
        accum.d_v.push(d_v.clone());

        let mut d_x_norm = if let Some(qkv) = &self.fused_qkv {
            let mut d_qkv = d_q;
            d_qkv.extend(&d_k);
            d_qkv.extend(&d_v);
            qkv.backward_core(d_qkv)?
        } else {
            let d_xn_q = self.q_gen.backward_core(d_q)?;
            let d_xn_k = self.k_gen.backward_core(d_k)?;
            let d_xn_v = self.v_gen.backward_core(d_v)?;
            let mut v = vec![0.0f32; c.x.len()];
            for i in 0..v.len() {
                v[i] = d_xn_q[i] + d_xn_k[i] + d_xn_v[i];
            }
            v
        };
        clip(&mut d_x_norm);

        let d_x_attn = crate::compute::kernels::rms_norm_backward(
            &c.x,
            &d_x_norm,
            &self.attn.rmsnorm_weight,
            self.attn.eps,
        );
        let mut d_x = vec![0.0f32; c.x.len()];
        for i in 0..d_x.len() {
            d_x[i] = d_x_post[i] + d_x_attn[i];
        }
        Ok(d_x)
    }

    /// Aplica todos los gradientes acumulados de la secuencia en una sola pasada paralela
    /// por capa lineal (reduciendo escrituras STE en ~30-60x).
    pub fn apply_grad_accum(&mut self, accum: &BlockGradAccum, lr: f32) -> Result<(), String> {
        if accum.w_down_in.is_empty() {
            return Ok(());
        }
        let w_down_in: Vec<&[f32]> = accum.w_down_in.iter().map(|v| v.as_slice()).collect();
        let w_down_g: Vec<&[f32]> = accum.w_down_grad.iter().map(|v| v.as_slice()).collect();
        self.w_down
            .refine_with_grads_batch_core(&w_down_in, &w_down_g, lr, true)?;

        let ffn_in: Vec<&[f32]> = accum.ffn_in.iter().map(|v| v.as_slice()).collect();
        if let Some(gu) = &mut self.fused_gate_up {
            let merged: Vec<Vec<f32>> = accum
                .d_gate
                .iter()
                .zip(accum.d_up.iter())
                .map(|(g, u)| {
                    let mut m = g.clone();
                    m.extend_from_slice(u);
                    m
                })
                .collect();
            let merged_refs: Vec<&[f32]> = merged.iter().map(|v| v.as_slice()).collect();
            gu.refine_with_grads_batch_core(&ffn_in, &merged_refs, lr, true)?;
        } else {
            let dg: Vec<&[f32]> = accum.d_gate.iter().map(|v| v.as_slice()).collect();
            let du: Vec<&[f32]> = accum.d_up.iter().map(|v| v.as_slice()).collect();
            self.gate_gen
                .refine_with_grads_batch_core(&ffn_in, &dg, lr, true)?;
            self.up_gen
                .refine_with_grads_batch_core(&ffn_in, &du, lr, true)?;
        }

        let w_o_in: Vec<&[f32]> = accum.w_o_in.iter().map(|v| v.as_slice()).collect();
        let w_o_g: Vec<&[f32]> = accum.w_o_grad.iter().map(|v| v.as_slice()).collect();
        self.w_o
            .refine_with_grads_batch_core(&w_o_in, &w_o_g, lr, false)?;

        let attn_in: Vec<&[f32]> = accum.attn_in.iter().map(|v| v.as_slice()).collect();
        if let Some(qkv) = &mut self.fused_qkv {
            let merged: Vec<Vec<f32>> = accum
                .d_q
                .iter()
                .zip(accum.d_k.iter())
                .zip(accum.d_v.iter())
                .map(|((q, k), v)| {
                    let mut m = q.clone();
                    m.extend_from_slice(k);
                    m.extend_from_slice(v);
                    m
                })
                .collect();
            let merged_refs: Vec<&[f32]> = merged.iter().map(|v| v.as_slice()).collect();
            qkv.refine_with_grads_batch_core(&attn_in, &merged_refs, lr, false)?;
        } else {
            let dq: Vec<&[f32]> = accum.d_q.iter().map(|v| v.as_slice()).collect();
            let dk: Vec<&[f32]> = accum.d_k.iter().map(|v| v.as_slice()).collect();
            let dv: Vec<&[f32]> = accum.d_v.iter().map(|v| v.as_slice()).collect();
            self.q_gen
                .refine_with_grads_batch_core(&attn_in, &dq, lr, false)?;
            self.k_gen
                .refine_with_grads_batch_core(&attn_in, &dk, lr, false)?;
            self.v_gen
                .refine_with_grads_batch_core(&attn_in, &dv, lr, false)?;
        }
        Ok(())
    }
}

/// Acumulador liviano de entradas y gradientes por bloque a lo largo de una secuencia.
#[derive(Default)]
pub struct BlockGradAccum {
    pub w_down_in: Vec<Vec<f32>>,
    pub w_down_grad: Vec<Vec<f32>>,
    pub ffn_in: Vec<Vec<f32>>,
    pub d_gate: Vec<Vec<f32>>,
    pub d_up: Vec<Vec<f32>>,
    pub w_o_in: Vec<Vec<f32>>,
    pub w_o_grad: Vec<Vec<f32>>,
    pub attn_in: Vec<Vec<f32>>,
    pub d_q: Vec<Vec<f32>>,
    pub d_k: Vec<Vec<f32>>,
    pub d_v: Vec<Vec<f32>>,
}

impl BlockGradAccum {
    pub fn with_capacity(seq_len: usize) -> Self {
        Self {
            w_down_in: Vec::with_capacity(seq_len),
            w_down_grad: Vec::with_capacity(seq_len),
            ffn_in: Vec::with_capacity(seq_len),
            d_gate: Vec::with_capacity(seq_len),
            d_up: Vec::with_capacity(seq_len),
            w_o_in: Vec::with_capacity(seq_len),
            w_o_grad: Vec::with_capacity(seq_len),
            attn_in: Vec::with_capacity(seq_len),
            d_q: Vec::with_capacity(seq_len),
            d_k: Vec::with_capacity(seq_len),
            d_v: Vec::with_capacity(seq_len),
        }
    }
}
