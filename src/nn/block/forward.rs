// =============================================================================
// forward — Forward del bloque y limpieza de caché
// =============================================================================
use rayon::prelude::*;

use crate::nn::block::RustGenomicBlock;
use crate::nn::linear::GenomicLinear;

impl RustGenomicBlock {
    pub fn forward_core(&mut self, x: Vec<f32>, pos: usize) -> Result<Vec<f32>, String> {
        if x.iter().any(|v| v.is_nan()) {
            return Err("Input x is NaN".into());
        }
        // En inferencia de producción (Q4_0) evitamos calcular entropía por token
        let activate_rna = false;

        let is_gemma = self.act_fn == "geglu";
        let norm_offset = if is_gemma { 1.0 } else { 0.0 };

        let x_norm = if !self.attn.rmsnorm_weight.is_empty() {
            let res = unsafe {
                crate::compute::kernels::rms_norm_offset(
                    &x,
                    &self.attn.rmsnorm_weight,
                    self.attn.eps,
                    norm_offset,
                )
            };
            if res.iter().any(|v| v.is_nan()) {
                return Err("NaN after attn rms_norm".into());
            }
            res
        } else {
            x.clone()
        };

        // --- STAGE 4: DINAMIC STATE ESTIMATION ---
        let (current_state, modulation) = if let Some(ref topo) = self.topology {
            let mut sum_sq = 0.0f32;
            for &val in x.iter() {
                sum_sq += val * val;
            }
            let rms = (sum_sq / x.len() as f32 + 1e-6).sqrt();

            let ratio = rms / self.h_scale.max(0.01);
            let state = if ratio < 0.5 {
                0
            } else if ratio < 1.0 {
                1
            } else if ratio < 1.5 {
                2
            } else {
                3
            };

            (
                state,
                Some(topo.get_modulation_factors(self.idx, state, 0.5)),
            )
        } else {
            (2, None)
        };

        let projected_attn = if let Some(ref mut mla) = self.mla {
            let q = self
                .q_gen
                .forward_core(x_norm.clone(), modulation, activate_rna)?;
            let kv_latent = self
                .k_gen
                .forward_core(x_norm.clone(), modulation, activate_rna)?;
            let k_rope = self.v_gen.forward_core(x_norm, modulation, activate_rna)?;
            let nope_total = mla.n_head * mla.qk_nope_head_dim;
            let q_nope = &q[0..nope_total.min(q.len())];
            let q_rope = if q.len() > nope_total {
                &q[nope_total..]
            } else {
                &[]
            };
            let attn_out = mla.forward_mla_core(q_nope, q_rope, kv_latent, k_rope, pos)?;
            self.w_o.forward_core(attn_out, modulation, activate_rna)?
        } else {
            let (q, k, v) = if let Some(ref qkv_gen) = self.fused_qkv {
                let qkv_out = qkv_gen.forward_core(x_norm, modulation, activate_rna)?;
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

            let attn_out = self.attn.forward_attention_core(q, k, v, pos)?;
            let attn_in = if let Some(ref sub_norm) = self.attn_sub_norm {
                if sub_norm.len() == attn_out.len() {
                    unsafe { crate::compute::kernels::rms_norm(&attn_out, sub_norm, self.eps) }
                } else {
                    attn_out
                }
            } else {
                attn_out
            };
            self.w_o.forward_core(attn_in, modulation, activate_rna)?
        };

        let mut x_post = x;
        for (xi, &ai) in x_post.iter_mut().zip(projected_attn.iter()) {
            *xi += ai;
        }

        let x_ffn_n = unsafe {
            crate::compute::kernels::rms_norm_offset(&x_post, &self.ffn_norm, self.eps, norm_offset)
        };

        let projected_ffn = if let Some(ref moe) = self.moe {
            moe.forward_moe(
                &x_ffn_n,
                modulation,
                activate_rna,
                &self.act_fn,
                self.h_scale,
            )?
        } else {
            let (gate, up) = if let Some(ref gate_up_gen) = self.fused_gate_up {
                let gate_up_out = gate_up_gen.forward_core(x_ffn_n, modulation, activate_rna)?;
                let ffn_dim = gate_up_out.len() / 2;
                let gate = gate_up_out[0..ffn_dim].to_vec();
                let up = gate_up_out[ffn_dim..2 * ffn_dim].to_vec();
                (gate, up)
            } else {
                GenomicLinear::forward_fused_2(&self.gate_gen, &self.up_gen, &x_ffn_n, modulation)?
            };

            #[cfg(debug_assertions)]
            if up.iter().any(|v| v.is_nan()) {
                return Err("NaN in up".into());
            }

            let mut ffn_out = if self.act_fn == "geglu" {
                let mut out = vec![0.0f32; gate.len()];
                crate::compute::kernels::geglu(&gate, &up, &mut out);
                out
            } else if self.act_fn == "relu2" || self.act_fn == "relu2_glu" {
                let mut out = vec![0.0f32; gate.len()];
                crate::compute::kernels::relu2_glu(&gate, &up, &mut out);
                out
            } else if self.act_fn == "reluglu" || self.act_fn == "relu_glu" {
                let mut out = vec![0.0f32; gate.len()];
                crate::compute::kernels::relu_glu(&gate, &up, &mut out);
                out
            } else {
                let mut out = vec![0.0f32; gate.len()];
                crate::compute::kernels::swiglu_balanced(&gate, &up, &mut out, self.h_scale);
                out
            };

            #[cfg(debug_assertions)]
            if ffn_out.iter().any(|v| v.is_nan()) {
                return Err("NaN in ffn_out".into());
            }

            if self.use_genomic_norm {
                let sum_sq: f32 = if ffn_out.len() >= 8192 {
                    ffn_out.par_iter().map(|&v| v * v).sum()
                } else {
                    ffn_out.iter().map(|&v| v * v).sum()
                };
                let rms = (sum_sq / ffn_out.len() as f32 + self.eps).sqrt();
                if rms > self.h_scale {
                    let s = self.h_scale / rms;
                    if ffn_out.len() >= 8192 {
                        ffn_out.par_iter_mut().for_each(|out| *out *= s);
                    } else {
                        for out in &mut ffn_out {
                            *out *= s;
                        }
                    }
                }
            }
            if let Some(ref sub_norm) = self.ffn_sub_norm {
                if sub_norm.len() == ffn_out.len() {
                    ffn_out =
                        unsafe { crate::compute::kernels::rms_norm(&ffn_out, sub_norm, self.eps) };
                }
            }
            self.w_down
                .forward_core(ffn_out, modulation, activate_rna)?
        };

        #[cfg(debug_assertions)]
        if projected_ffn.iter().any(|v| v.is_nan()) {
            return Err("NaN in projected_ffn".into());
        }

        let mut final_out = x_post;
        for (fi, &pi) in final_out.iter_mut().zip(projected_ffn.iter()) {
            *fi += pi;
        }

        #[cfg(debug_assertions)]
        if final_out.iter().any(|v| v.is_nan()) {
            return Err("NaN after projected_ffn addition".into());
        }

        // --- STAGE 5: TOROIDAL CONFINEMENT (K-WTA Lateral Inhibition) ---
        // Filtramos el ruido de fondo para que solo la señal en resonancia sobreviva.
        // Esto evita la acumulación de entropía (deriva semántica) detectada en Phase 2.
        if self.k_wta_ratio > 0.0 && self.k_wta_ratio < 1.0 {
            let ratio = self.k_wta_ratio;
            let k = ((final_out.len() as f32 * ratio) as usize).max(1);
            crate::compute::kernels::lateral_inhibition_kwta(&mut final_out, k);
        }

        // Inyectar Bias Relacional al final del bloque
        if let Some(ref topo) = self.topology {
            topo.apply_relational_bias(self.idx, current_state, &mut final_out, 0.5);
        }

        Ok(final_out)
    }

    pub fn clear_cache_core(&mut self) {
        self.attn.clear_cache_core();
    }

    pub fn truncate_cache_core(&mut self, new_len: usize) {
        self.attn.truncate_cache(new_len);
    }

    /// Prefill por lotes (*Batched GEMM*) de `B` tokens simultáneos reutilizando cada fila de pesos `B` veces.
    pub fn forward_batch(
        &mut self,
        xs: Vec<Vec<f32>>,
        start_pos: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let batch = xs.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        if batch == 1 || self.mla.is_some() || self.moe.is_some() || self.topology.is_some() {
            let mut outs = Vec::with_capacity(batch);
            for (t, x) in xs.into_iter().enumerate() {
                outs.push(self.forward_core(x, start_pos + t)?);
            }
            return Ok(outs);
        }

        let is_gemma = self.act_fn == "geglu";
        let norm_offset = if is_gemma { 1.0 } else { 0.0 };

        // 1. Batched Attn RMSNorm
        let xs_norm: Vec<Vec<f32>> = if !self.attn.rmsnorm_weight.is_empty() {
            xs.iter()
                .map(|x| unsafe {
                    crate::compute::kernels::rms_norm_offset(
                        x,
                        &self.attn.rmsnorm_weight,
                        self.attn.eps,
                        norm_offset,
                    )
                })
                .collect()
        } else {
            xs.clone()
        };

        // 2. Batched Q / K / V projections
        let (qs, ks, vs) = if let Some(ref qkv_gen) = self.fused_qkv {
            let qkvs = qkv_gen.forward_batched_core(&xs_norm)?;
            let q_dim = self.attn.n_head * self.attn.head_dim;
            let kv_dim = self.attn.n_head_kv * self.attn.head_dim;
            let mut qs = Vec::with_capacity(batch);
            let mut ks = Vec::with_capacity(batch);
            let mut vs = Vec::with_capacity(batch);
            for qkv in qkvs {
                qs.push(qkv[0..q_dim].to_vec());
                ks.push(qkv[q_dim..q_dim + kv_dim].to_vec());
                vs.push(qkv[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec());
            }
            (qs, ks, vs)
        } else {
            let qs = self.q_gen.forward_batched_core(&xs_norm)?;
            let ks = self.k_gen.forward_batched_core(&xs_norm)?;
            let vs = self.v_gen.forward_batched_core(&xs_norm)?;
            (qs, ks, vs)
        };

        // 3. Causal RoPE + Attention step-by-step appending to KV cache
        let mut attn_outs = Vec::with_capacity(batch);
        for (t, ((q, k), v)) in qs.into_iter().zip(ks).zip(vs).enumerate() {
            let a = self.attn.forward_attention_core(q, k, v, start_pos + t)?;
            let a_in = if let Some(ref sub_norm) = self.attn_sub_norm {
                if sub_norm.len() == a.len() {
                    unsafe { crate::compute::kernels::rms_norm(&a, sub_norm, self.eps) }
                } else {
                    a
                }
            } else {
                a
            };
            attn_outs.push(a_in);
        }

        // 4. Batched O projection + residual
        let proj_attns = self.w_o.forward_batched_core(&attn_outs)?;
        let mut xs_post = xs;
        for (x_p, p_a) in xs_post.iter_mut().zip(proj_attns.iter()) {
            for (xi, &ai) in x_p.iter_mut().zip(p_a.iter()) {
                *xi += ai;
            }
        }

        // 5. Batched FFN RMSNorm + Gate/Up + Activation
        let xs_ffn_n: Vec<Vec<f32>> = xs_post
            .iter()
            .map(|x| unsafe {
                crate::compute::kernels::rms_norm_offset(x, &self.ffn_norm, self.eps, norm_offset)
            })
            .collect();

        let (gates, ups) = if let Some(ref gate_up_gen) = self.fused_gate_up {
            let gus = gate_up_gen.forward_batched_core(&xs_ffn_n)?;
            let mut gs = Vec::with_capacity(batch);
            let mut us = Vec::with_capacity(batch);
            for gu in gus {
                let fd = gu.len() / 2;
                gs.push(gu[0..fd].to_vec());
                us.push(gu[fd..2 * fd].to_vec());
            }
            (gs, us)
        } else {
            let gs = self.gate_gen.forward_batched_core(&xs_ffn_n)?;
            let us = self.up_gen.forward_batched_core(&xs_ffn_n)?;
            (gs, us)
        };

        let mut ffn_mids = Vec::with_capacity(batch);
        for (gate, up) in gates.iter().zip(ups.iter()) {
            let mut out = vec![0.0f32; gate.len()];
            if self.act_fn == "geglu" {
                crate::compute::kernels::geglu(gate, up, &mut out);
            } else if self.act_fn == "relu2" || self.act_fn == "relu2_glu" {
                crate::compute::kernels::relu2_glu(gate, up, &mut out);
            } else if self.act_fn == "reluglu" || self.act_fn == "relu_glu" {
                crate::compute::kernels::relu_glu(gate, up, &mut out);
            } else {
                crate::compute::kernels::swiglu_balanced(gate, up, &mut out, self.h_scale);
            }
            if let Some(ref sub_norm) = self.ffn_sub_norm {
                if sub_norm.len() == out.len() {
                    out = unsafe { crate::compute::kernels::rms_norm(&out, sub_norm, self.eps) };
                }
            }
            ffn_mids.push(out);
        }

        // 6. Batched Down projection + residual
        let proj_ffns = self.w_down.forward_batched_core(&ffn_mids)?;
        for (x_p, p_f) in xs_post.iter_mut().zip(proj_ffns.iter()) {
            for (xi, &fi) in x_p.iter_mut().zip(p_f.iter()) {
                *xi += fi;
            }
        }

        Ok(xs_post)
    }
}
