// =============================================================================
// qat — Motor QAT Real con Pesos Sombra FP32 + AdamW + Gradientes a token_embd
// =============================================================================
//
// Resuelve el límite fundamental del STE discreto directo: sin pesos maestros
// latentes, pasos pequeños (lr ~ 1e-4..1e-3) nunca cruzan el umbral 0.5 para
// voltear códigos cuantizados (Q2_0 / Q4_0 / I2_S).
//
// Durante `train-born --qat true`:
//   1. Cada capa lineal cuantizada activa mantiene pesos maestros FP32 + momentos
//      AdamW `(m, v)` pre-alocados UNA sola vez antes del bucle de épocas.
//   2. El forward y backward se ejecutan sobre los pesos cuantizados reales
//      (fake-quantization exacta del sustrato Q4_0 / Q2_0 / I2_S).
//   3. Al cierre de cada secuencia, AdamW actualiza los pesos maestros en paralelo
//      (Rayon `par_chunks_mut`, cero alocaciones en heap, búfer L1 `[f32; 32]`)
//      y re-cuantiza in-place hacia `linear.weight_db`, reportando el conteo exacto
//      de `bit_flips` (códigos discretos que realmente mutaron).
//   4. `token_embd` recibe gradientes dispersos (AdamW solo sobre los tokens
//      presentes en la secuencia), permitiendo aprender geometría semántica real.
//   5. En inferencia este módulo no ocupa 0 bytes (estado estrictamente efímero).
// =============================================================================

use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::io::header::I2SBlock;
use crate::nn::block::{BlockCache, BlockGradAccum, RustGenomicBlock};
use crate::nn::linear::database::WeightDatabase;
use crate::nn::linear::GenomicLinear;
use crate::nn::llm::GenomicLLM;

const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;

/// Estadísticas empíricas de un paso QAT sobre una secuencia.
#[derive(Debug, Clone, Copy, Default)]
pub struct QatStepStats {
    pub loss: f32,
    pub bit_flips: usize,
    pub updated_tokens: usize,
}

/// Estado sombra FP32 + momentos AdamW de una capa `GenomicLinear`.
pub struct QatLinearShadow {
    /// Pesos maestros FP32 para capas cuantizadas (vacío si la capa ya es `GenomicF32`).
    pub master: Vec<f32>,
    /// Primer momento AdamW `m`.
    pub m: Vec<f32>,
    /// Segundo momento AdamW `v`.
    pub v: Vec<f32>,
    pub step: u64,
}

impl QatLinearShadow {
    /// Inicializa los pesos maestros FP32 dequantizando la capa `linear` una única vez.
    pub fn from_linear(linear: &GenomicLinear) -> Self {
        let out_f = linear.out_features;
        let in_f = linear.in_features;
        let total = out_f * in_f;
        let bs = linear.block_size.max(1);
        let n_blk = in_f / bs;

        let master = match &linear.weight_db {
            WeightDatabase::GenomicF32(_) => Vec::new(),
            WeightDatabase::GenomicQ4_0(db) => {
                let mut w = vec![0.0f32; total];
                for i in 0..out_f {
                    let row_off = i * n_blk;
                    if row_off + n_blk > db.len() {
                        break;
                    }
                    for b in 0..n_blk {
                        let blk = db[row_off + b];
                        let s = blk.scale.to_f32();
                        let min = blk.min.to_f32();
                        let base = i * in_f + b * bs;
                        for k in 0..bs.min(in_f.saturating_sub(b * bs)) {
                            w[base + k] = (blk.q_value(k) as f32) * s + min;
                        }
                    }
                }
                w
            }
            WeightDatabase::GenomicQ2_0(db) => {
                let mut w = vec![0.0f32; total];
                for i in 0..out_f {
                    let row_off = i * n_blk;
                    if row_off + n_blk > db.len() {
                        break;
                    }
                    for b in 0..n_blk {
                        let blk = db[row_off + b];
                        let s = blk.scale.to_f32();
                        let min = blk.min.to_f32();
                        let base = i * in_f + b * bs;
                        for k in 0..bs.min(in_f.saturating_sub(b * bs)) {
                            w[base + k] = (blk.q_value(k) as f32) * s + min;
                        }
                    }
                }
                w
            }
            WeightDatabase::GenomicQ8_0(db) => {
                let mut w = vec![0.0f32; total];
                for i in 0..out_f {
                    let row_off = i * n_blk;
                    if row_off + n_blk > db.len() {
                        break;
                    }
                    for b in 0..n_blk {
                        let blk = db[row_off + b];
                        let s = blk.scale.to_f32();
                        let base = i * in_f + b * bs;
                        for k in 0..bs.min(in_f.saturating_sub(b * bs)) {
                            w[base + k] = (blk.qs[k] as f32) * s;
                        }
                    }
                }
                w
            }
            WeightDatabase::BitNetI2S(db) => {
                let mut w = vec![0.0f32; total];
                for i in 0..out_f {
                    let row_off = i * n_blk;
                    if row_off + n_blk > db.len() {
                        break;
                    }
                    for b in 0..n_blk {
                        let blk = db[row_off + b];
                        let base = i * in_f + b * bs;
                        for k in 0..bs.min(in_f.saturating_sub(b * bs)) {
                            w[base + k] = blk.dequantize_weight(k);
                        }
                    }
                }
                w
            }
            _ => Vec::new(),
        };

        Self {
            master,
            m: vec![0.0f32; total],
            v: vec![0.0f32; total],
            step: 0,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        (self.master.len() + self.m.len() + self.v.len()) * std::mem::size_of::<f32>()
    }

    /// Aplica AdamW por lotes sobre `(inputs[t], grads[t])` normalizando por `1/T`,
    /// re-cuantiza in-place a `linear.weight_db` y devuelve el número exacto de códigos
    /// discretos que cambiaron (`bit_flips`).
    pub fn step_batch_adamw(
        &mut self,
        linear: &mut GenomicLinear,
        inputs: &[&[f32]],
        grads: &[&[f32]],
        lr: f32,
        weight_decay: f32,
    ) -> usize {
        let t_len = inputs.len().min(grads.len());
        if t_len == 0 || linear.in_features == 0 || linear.out_features == 0 {
            return 0;
        }
        let in_f = linear.in_features;
        let out_f = linear.out_features;
        let bs = linear.block_size.max(1);
        let inv_t = 1.0f32 / (t_len as f32);

        self.step += 1;
        let step_i32 = self.step.min(i32::MAX as u64) as i32;
        let bc1 = 1.0f32 - ADAM_BETA1.powi(step_i32);
        let bc2 = 1.0f32 - ADAM_BETA2.powi(step_i32);
        let inv_bc1 = 1.0f32 / bc1.max(1e-8);
        let inv_bc2 = 1.0f32 / bc2.max(1e-8);
        let wd_factor = 1.0f32 - lr * weight_decay;

        match &mut linear.weight_db {
            WeightDatabase::GenomicF32(db) => {
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / in_f).min(out_f);
                let total = max_rows * in_f;
                if self.m.len() < total || self.v.len() < total {
                    return 0;
                }
                db_mut[..total]
                    .par_chunks_mut(in_f)
                    .zip(self.m[..total].par_chunks_mut(in_f))
                    .zip(self.v[..total].par_chunks_mut(in_f))
                    .enumerate()
                    .for_each(|(i, ((row, m_row), v_row))| {
                        let mut any_g = false;
                        for t in 0..t_len {
                            if grads[t].get(i).copied().unwrap_or(0.0).abs() >= 1e-7 {
                                any_g = true;
                                break;
                            }
                        }
                        if !any_g {
                            return;
                        }
                        for j in 0..in_f {
                            let mut gw = 0.0f32;
                            for t in 0..t_len {
                                let g = grads[t].get(i).copied().unwrap_or(0.0);
                                if g.abs() >= 1e-7 {
                                    gw += g * inputs[t].get(j).copied().unwrap_or(0.0);
                                }
                            }
                            gw *= inv_t;
                            let m_new = ADAM_BETA1 * m_row[j] + (1.0 - ADAM_BETA1) * gw;
                            let v_new = ADAM_BETA2 * v_row[j] + (1.0 - ADAM_BETA2) * gw * gw;
                            m_row[j] = m_new;
                            v_row[j] = v_new;
                            let m_hat = m_new * inv_bc1;
                            let v_hat = v_new * inv_bc2;
                            row[j] =
                                row[j] * wd_factor - lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
                        }
                    });
                #[cfg(feature = "gpu")]
                crate::compute::gpu::pipeline::invalidate_gpu_weights_cache(db_mut.as_ptr());
                0
            }
            WeightDatabase::GenomicQ4_0(db) => {
                let n_blk = in_f / bs;
                if n_blk == 0 || self.master.len() < out_f * in_f {
                    return 0;
                }
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / n_blk).min(out_f);
                let total_f = max_rows * in_f;
                let flips = AtomicUsize::new(0);

                db_mut[..max_rows * n_blk]
                    .par_chunks_mut(n_blk)
                    .zip(self.master[..total_f].par_chunks_mut(in_f))
                    .zip(self.m[..total_f].par_chunks_mut(in_f))
                    .zip(self.v[..total_f].par_chunks_mut(in_f))
                    .enumerate()
                    .for_each(|(i, (((row_blocks, w_row), m_row), v_row))| {
                        let mut any_g = false;
                        for t in 0..t_len {
                            if grads[t].get(i).copied().unwrap_or(0.0).abs() >= 1e-7 {
                                any_g = true;
                                break;
                            }
                        }
                        if !any_g {
                            return;
                        }
                        let mut row_flips = 0usize;
                        for b in 0..n_blk {
                            let base = b * bs;
                            let lim = bs.min(in_f.saturating_sub(base));
                            let mut gw = [0.0f32; 32];
                            for t in 0..t_len {
                                let g = grads[t].get(i).copied().unwrap_or(0.0);
                                if g.abs() < 1e-7 {
                                    continue;
                                }
                                let inp = inputs[t];
                                let rlim = lim.min(inp.len().saturating_sub(base));
                                for k in 0..rlim {
                                    gw[k] += g * inp[base + k];
                                }
                            }
                            let mut min_v = f32::INFINITY;
                            let mut max_v = f32::NEG_INFINITY;
                            for k in 0..lim {
                                let idx = base + k;
                                let g_val = gw[k] * inv_t;
                                let m_new = ADAM_BETA1 * m_row[idx] + (1.0 - ADAM_BETA1) * g_val;
                                let v_new =
                                    ADAM_BETA2 * v_row[idx] + (1.0 - ADAM_BETA2) * g_val * g_val;
                                m_row[idx] = m_new;
                                v_row[idx] = v_new;
                                let w_new = w_row[idx] * wd_factor
                                    - lr * (m_new * inv_bc1)
                                        / ((v_new * inv_bc2).sqrt() + ADAM_EPS);
                                w_row[idx] = w_new;
                                if w_new < min_v {
                                    min_v = w_new;
                                }
                                if w_new > max_v {
                                    max_v = w_new;
                                }
                            }
                            let scale = ((max_v - min_v) / 15.0).max(1e-6);
                            let inv_scale = 1.0 / scale;
                            let old_blk = row_blocks[b];
                            let mut qs = [0u8; 16];
                            for byte_idx in 0..16 {
                                let k0 = byte_idx * 2;
                                let k1 = k0 + 1;
                                let q0 = if k0 < lim {
                                    ((w_row[base + k0] - min_v) * inv_scale)
                                        .round()
                                        .clamp(0.0, 15.0) as u8
                                } else {
                                    0
                                };
                                let q1 = if k1 < lim {
                                    ((w_row[base + k1] - min_v) * inv_scale)
                                        .round()
                                        .clamp(0.0, 15.0) as u8
                                } else {
                                    0
                                };
                                let old_b = old_blk.qs[byte_idx];
                                if (old_b & 0x0F) != q0 {
                                    row_flips += 1;
                                }
                                if (old_b >> 4) != q1 {
                                    row_flips += 1;
                                }
                                qs[byte_idx] = q0 | (q1 << 4);
                            }
                            row_blocks[b] = crate::io::header::Q4_0Block {
                                scale: half::f16::from_f32(scale),
                                min: half::f16::from_f32(min_v),
                                qs,
                            };
                        }
                        if row_flips > 0 {
                            flips.fetch_add(row_flips, Ordering::Relaxed);
                        }
                    });
                flips.load(Ordering::Relaxed)
            }
            WeightDatabase::GenomicQ2_0(db) => {
                let n_blk = in_f / bs;
                if n_blk == 0 || self.master.len() < out_f * in_f {
                    return 0;
                }
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / n_blk).min(out_f);
                let total_f = max_rows * in_f;
                let flips = AtomicUsize::new(0);

                db_mut[..max_rows * n_blk]
                    .par_chunks_mut(n_blk)
                    .zip(self.master[..total_f].par_chunks_mut(in_f))
                    .zip(self.m[..total_f].par_chunks_mut(in_f))
                    .zip(self.v[..total_f].par_chunks_mut(in_f))
                    .enumerate()
                    .for_each(|(i, (((row_blocks, w_row), m_row), v_row))| {
                        let mut any_g = false;
                        for t in 0..t_len {
                            if grads[t].get(i).copied().unwrap_or(0.0).abs() >= 1e-7 {
                                any_g = true;
                                break;
                            }
                        }
                        if !any_g {
                            return;
                        }
                        let mut row_flips = 0usize;
                        for b in 0..n_blk {
                            let base = b * bs;
                            let lim = bs.min(in_f.saturating_sub(base));
                            let mut gw = [0.0f32; 32];
                            for t in 0..t_len {
                                let g = grads[t].get(i).copied().unwrap_or(0.0);
                                if g.abs() < 1e-7 {
                                    continue;
                                }
                                let inp = inputs[t];
                                let rlim = lim.min(inp.len().saturating_sub(base));
                                for k in 0..rlim {
                                    gw[k] += g * inp[base + k];
                                }
                            }
                            let mut min_v = f32::INFINITY;
                            let mut max_v = f32::NEG_INFINITY;
                            for k in 0..lim {
                                let idx = base + k;
                                let g_val = gw[k] * inv_t;
                                let m_new = ADAM_BETA1 * m_row[idx] + (1.0 - ADAM_BETA1) * g_val;
                                let v_new =
                                    ADAM_BETA2 * v_row[idx] + (1.0 - ADAM_BETA2) * g_val * g_val;
                                m_row[idx] = m_new;
                                v_row[idx] = v_new;
                                let w_new = w_row[idx] * wd_factor
                                    - lr * (m_new * inv_bc1)
                                        / ((v_new * inv_bc2).sqrt() + ADAM_EPS);
                                w_row[idx] = w_new;
                                if w_new < min_v {
                                    min_v = w_new;
                                }
                                if w_new > max_v {
                                    max_v = w_new;
                                }
                            }
                            let scale = ((max_v - min_v) / 3.0).max(1e-6);
                            let inv_scale = 1.0 / scale;
                            let old_blk = row_blocks[b];
                            let mut qs = [0u8; 8];
                            for byte_idx in 0..8 {
                                let old_b = old_blk.qs[byte_idx];
                                let mut packed = 0u8;
                                for sub in 0..4 {
                                    let k = byte_idx * 4 + sub;
                                    let q = if k < lim {
                                        ((w_row[base + k] - min_v) * inv_scale)
                                            .round()
                                            .clamp(0.0, 3.0) as u8
                                    } else {
                                        0
                                    };
                                    if ((old_b >> (sub * 2)) & 0b11) != q {
                                        row_flips += 1;
                                    }
                                    packed |= (q & 0b11) << (sub * 2);
                                }
                                qs[byte_idx] = packed;
                            }
                            row_blocks[b] = crate::io::header::Q2_0Block {
                                scale: half::f16::from_f32(scale),
                                min: half::f16::from_f32(min_v),
                                qs,
                            };
                        }
                        if row_flips > 0 {
                            flips.fetch_add(row_flips, Ordering::Relaxed);
                        }
                    });
                flips.load(Ordering::Relaxed)
            }
            WeightDatabase::BitNetI2S(db) => {
                let n_blk = in_f / bs;
                if n_blk == 0 || self.master.len() < out_f * in_f {
                    return 0;
                }
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / n_blk).min(out_f);
                let total_f = max_rows * in_f;
                let flips = AtomicUsize::new(0);

                db_mut[..max_rows * n_blk]
                    .par_chunks_mut(n_blk)
                    .zip(self.master[..total_f].par_chunks_mut(in_f))
                    .zip(self.m[..total_f].par_chunks_mut(in_f))
                    .zip(self.v[..total_f].par_chunks_mut(in_f))
                    .enumerate()
                    .for_each(|(i, (((row_blocks, w_row), m_row), v_row))| {
                        let mut any_g = false;
                        for t in 0..t_len {
                            if grads[t].get(i).copied().unwrap_or(0.0).abs() >= 1e-7 {
                                any_g = true;
                                break;
                            }
                        }
                        if !any_g {
                            return;
                        }
                        let mut row_flips = 0usize;
                        for b in 0..n_blk {
                            let base = b * bs;
                            let lim = bs.min(in_f.saturating_sub(base));
                            let mut gw = [0.0f32; 32];
                            for t in 0..t_len {
                                let g = grads[t].get(i).copied().unwrap_or(0.0);
                                if g.abs() < 1e-7 {
                                    continue;
                                }
                                let inp = inputs[t];
                                let rlim = lim.min(inp.len().saturating_sub(base));
                                for k in 0..rlim {
                                    gw[k] += g * inp[base + k];
                                }
                            }
                            let mut sum_abs = 0.0f32;
                            for k in 0..lim {
                                let idx = base + k;
                                let g_val = gw[k] * inv_t;
                                let m_new = ADAM_BETA1 * m_row[idx] + (1.0 - ADAM_BETA1) * g_val;
                                let v_new =
                                    ADAM_BETA2 * v_row[idx] + (1.0 - ADAM_BETA2) * g_val * g_val;
                                m_row[idx] = m_new;
                                v_row[idx] = v_new;
                                let w_new = w_row[idx] * wd_factor
                                    - lr * (m_new * inv_bc1)
                                        / ((v_new * inv_bc2).sqrt() + ADAM_EPS);
                                w_row[idx] = w_new;
                                sum_abs += w_new.abs();
                            }
                            let gamma = (sum_abs / lim.max(1) as f32).max(1e-4);
                            let inv_gamma = 1.0 / gamma;
                            let old_blk = row_blocks[b];
                            let mut qs = [0u8; 8];
                            for byte_idx in 0..8 {
                                let old_b = old_blk.qs[byte_idx];
                                let mut packed = 0u8;
                                for sub in 0..4 {
                                    let k = byte_idx * 4 + sub;
                                    let trit = if k < lim {
                                        (w_row[base + k] * inv_gamma)
                                            .round()
                                            .clamp(-1.0, 1.0) as i8
                                    } else {
                                        0
                                    };
                                    let code = I2SBlock::trit_to_code(trit);
                                    if ((old_b >> (sub * 2)) & 0b11) != code {
                                        row_flips += 1;
                                    }
                                    packed |= (code & 0b11) << (sub * 2);
                                }
                                qs[byte_idx] = packed;
                            }
                            row_blocks[b] = I2SBlock {
                                scale: half::f16::from_f32(gamma),
                                qs,
                            };
                        }
                        if row_flips > 0 {
                            flips.fetch_add(row_flips, Ordering::Relaxed);
                        }
                    });
                flips.load(Ordering::Relaxed)
            }
            WeightDatabase::GenomicQ8_0(db) => {
                let n_blk = in_f / bs;
                if n_blk == 0 || self.master.len() < out_f * in_f {
                    return 0;
                }
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / n_blk).min(out_f);
                let total_f = max_rows * in_f;
                let flips = AtomicUsize::new(0);

                db_mut[..max_rows * n_blk]
                    .par_chunks_mut(n_blk)
                    .zip(self.master[..total_f].par_chunks_mut(in_f))
                    .zip(self.m[..total_f].par_chunks_mut(in_f))
                    .zip(self.v[..total_f].par_chunks_mut(in_f))
                    .enumerate()
                    .for_each(|(i, (((row_blocks, w_row), m_row), v_row))| {
                        let mut any_g = false;
                        for t in 0..t_len {
                            if grads[t].get(i).copied().unwrap_or(0.0).abs() >= 1e-7 {
                                any_g = true;
                                break;
                            }
                        }
                        if !any_g {
                            return;
                        }
                        let mut row_flips = 0usize;
                        for b in 0..n_blk {
                            let base = b * bs;
                            let lim = bs.min(in_f.saturating_sub(base));
                            let mut gw = [0.0f32; 32];
                            for t in 0..t_len {
                                let g = grads[t].get(i).copied().unwrap_or(0.0);
                                if g.abs() < 1e-7 {
                                    continue;
                                }
                                let inp = inputs[t];
                                let rlim = lim.min(inp.len().saturating_sub(base));
                                for k in 0..rlim {
                                    gw[k] += g * inp[base + k];
                                }
                            }
                            let mut max_abs = 0.0f32;
                            for k in 0..lim {
                                let idx = base + k;
                                let g_val = gw[k] * inv_t;
                                let m_new = ADAM_BETA1 * m_row[idx] + (1.0 - ADAM_BETA1) * g_val;
                                let v_new =
                                    ADAM_BETA2 * v_row[idx] + (1.0 - ADAM_BETA2) * g_val * g_val;
                                m_row[idx] = m_new;
                                v_row[idx] = v_new;
                                let w_new = w_row[idx] * wd_factor
                                    - lr * (m_new * inv_bc1)
                                        / ((v_new * inv_bc2).sqrt() + ADAM_EPS);
                                w_row[idx] = w_new;
                                max_abs = max_abs.max(w_new.abs());
                            }
                            let scale = (max_abs / 127.0).max(1e-6);
                            let inv_scale = 1.0 / scale;
                            let old_blk = row_blocks[b];
                            let mut qs = [0i8; 32];
                            for k in 0..lim {
                                let q = (w_row[base + k] * inv_scale)
                                    .round()
                                    .clamp(-127.0, 127.0) as i8;
                                if old_blk.qs[k] != q {
                                    row_flips += 1;
                                }
                                qs[k] = q;
                            }
                            row_blocks[b] = crate::io::header::Q8_0Block {
                                scale: half::f16::from_f32(scale),
                                qs,
                            };
                        }
                        if row_flips > 0 {
                            flips.fetch_add(row_flips, Ordering::Relaxed);
                        }
                    });
                flips.load(Ordering::Relaxed)
            }
            _ => 0,
        }
    }
}

/// Estado AdamW disperso por fila para `token_embd` (FP32).
pub struct QatEmbeddingShadow {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub row_steps: Vec<u64>,
    pub vocab_size: usize,
    pub dim: usize,
}

impl QatEmbeddingShadow {
    pub fn from_embeddings(emb: &GenomicLinear) -> Option<Self> {
        if !matches!(emb.weight_db, WeightDatabase::GenomicF32(_)) {
            return None;
        }
        let vocab_size = emb.out_features;
        let dim = emb.in_features;
        Some(Self {
            m: vec![0.0f32; vocab_size * dim],
            v: vec![0.0f32; vocab_size * dim],
            row_steps: vec![0u64; vocab_size],
            vocab_size,
            dim,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        (self.m.len() + self.v.len()) * std::mem::size_of::<f32>()
            + self.row_steps.len() * std::mem::size_of::<u64>()
    }

    /// Actualiza únicamente las filas de `token_embd` activas en la secuencia.
    pub fn step_sparse_adamw(
        &mut self,
        embeddings: &mut GenomicLinear,
        token_ids: &[usize],
        d_xs: &[Vec<f32>],
        lr: f32,
        weight_decay: f32,
    ) -> usize {
        let WeightDatabase::GenomicF32(ref mut db) = embeddings.weight_db else {
            return 0;
        };
        let n_tok = token_ids.len().min(d_xs.len());
        if n_tok == 0 {
            return 0;
        }
        let dim = self.dim;
        let mut grouped: HashMap<usize, (Vec<f32>, usize)> = HashMap::new();
        for t in 0..n_tok {
            let tid = token_ids[t];
            if tid >= self.vocab_size || d_xs[t].len() < dim {
                continue;
            }
            let entry = grouped.entry(tid).or_insert_with(|| (vec![0.0f32; dim], 0));
            for j in 0..dim {
                entry.0[j] += d_xs[t][j];
            }
            entry.1 += 1;
        }

        let db_mut = db.make_mut();
        let wd_factor = 1.0f32 - lr * weight_decay;
        let mut updated = 0usize;

        for (tid, (grad_sum, count)) in grouped {
            let row_off = tid * dim;
            if row_off + dim > db_mut.len() {
                continue;
            }
            self.row_steps[tid] += 1;
            let s = self.row_steps[tid].min(i32::MAX as u64) as i32;
            let inv_bc1 = 1.0f32 / (1.0f32 - ADAM_BETA1.powi(s)).max(1e-8);
            let inv_bc2 = 1.0f32 / (1.0f32 - ADAM_BETA2.powi(s)).max(1e-8);
            let inv_c = 1.0f32 / (count.max(1) as f32);

            for j in 0..dim {
                let idx = row_off + j;
                let g = grad_sum[j] * inv_c;
                let m_new = ADAM_BETA1 * self.m[idx] + (1.0 - ADAM_BETA1) * g;
                let v_new = ADAM_BETA2 * self.v[idx] + (1.0 - ADAM_BETA2) * g * g;
                self.m[idx] = m_new;
                self.v[idx] = v_new;
                db_mut[idx] = db_mut[idx] * wd_factor
                    - lr * (m_new * inv_bc1) / ((v_new * inv_bc2).sqrt() + ADAM_EPS);
            }
            updated += 1;
        }
        updated
    }
}

/// Estado sombra completo de un `RustGenomicBlock`.
pub struct QatBlockShadow {
    pub q_gen: QatLinearShadow,
    pub k_gen: QatLinearShadow,
    pub v_gen: QatLinearShadow,
    pub w_o: QatLinearShadow,
    pub gate_gen: QatLinearShadow,
    pub up_gen: QatLinearShadow,
    pub w_down: QatLinearShadow,
}

impl QatBlockShadow {
    pub fn from_block(blk: &RustGenomicBlock) -> Self {
        Self {
            q_gen: QatLinearShadow::from_linear(&blk.q_gen),
            k_gen: QatLinearShadow::from_linear(&blk.k_gen),
            v_gen: QatLinearShadow::from_linear(&blk.v_gen),
            w_o: QatLinearShadow::from_linear(&blk.w_o),
            gate_gen: QatLinearShadow::from_linear(&blk.gate_gen),
            up_gen: QatLinearShadow::from_linear(&blk.up_gen),
            w_down: QatLinearShadow::from_linear(&blk.w_down),
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.q_gen.memory_bytes()
            + self.k_gen.memory_bytes()
            + self.v_gen.memory_bytes()
            + self.w_o.memory_bytes()
            + self.gate_gen.memory_bytes()
            + self.up_gen.memory_bytes()
            + self.w_down.memory_bytes()
    }

    pub fn apply_accum(
        &mut self,
        blk: &mut RustGenomicBlock,
        accum: &BlockGradAccum,
        lr: f32,
        weight_decay: f32,
    ) -> usize {
        if accum.w_down_in.is_empty() {
            return 0;
        }
        let mut flips = 0usize;

        let w_down_in: Vec<&[f32]> = accum.w_down_in.iter().map(|v| v.as_slice()).collect();
        let w_down_g: Vec<&[f32]> = accum.w_down_grad.iter().map(|v| v.as_slice()).collect();
        flips += self
            .w_down
            .step_batch_adamw(&mut blk.w_down, &w_down_in, &w_down_g, lr, weight_decay);

        let ffn_in: Vec<&[f32]> = accum.ffn_in.iter().map(|v| v.as_slice()).collect();
        let dg: Vec<&[f32]> = accum.d_gate.iter().map(|v| v.as_slice()).collect();
        let du: Vec<&[f32]> = accum.d_up.iter().map(|v| v.as_slice()).collect();
        flips += self
            .gate_gen
            .step_batch_adamw(&mut blk.gate_gen, &ffn_in, &dg, lr, weight_decay);
        flips += self
            .up_gen
            .step_batch_adamw(&mut blk.up_gen, &ffn_in, &du, lr, weight_decay);

        let w_o_in: Vec<&[f32]> = accum.w_o_in.iter().map(|v| v.as_slice()).collect();
        let w_o_g: Vec<&[f32]> = accum.w_o_grad.iter().map(|v| v.as_slice()).collect();
        flips += self
            .w_o
            .step_batch_adamw(&mut blk.w_o, &w_o_in, &w_o_g, lr, weight_decay);

        let attn_in: Vec<&[f32]> = accum.attn_in.iter().map(|v| v.as_slice()).collect();
        let dq: Vec<&[f32]> = accum.d_q.iter().map(|v| v.as_slice()).collect();
        let dk: Vec<&[f32]> = accum.d_k.iter().map(|v| v.as_slice()).collect();
        let dv: Vec<&[f32]> = accum.d_v.iter().map(|v| v.as_slice()).collect();
        flips += self
            .q_gen
            .step_batch_adamw(&mut blk.q_gen, &attn_in, &dq, lr, weight_decay);
        flips += self
            .k_gen
            .step_batch_adamw(&mut blk.k_gen, &attn_in, &dk, lr, weight_decay);
        flips += self
            .v_gen
            .step_batch_adamw(&mut blk.v_gen, &attn_in, &dv, lr, weight_decay);

        flips
    }
}

/// Sesión QAT efímera para `train-born` (vive en RAM solo durante la crianza).
pub struct QatTrainerState {
    pub start_block: usize,
    pub block_shadows: Vec<QatBlockShadow>,
    pub lm_head_shadow: Option<QatLinearShadow>,
    pub embd_shadow: Option<QatEmbeddingShadow>,
}

impl QatTrainerState {
    pub fn new(
        model: &GenomicLLM,
        n_train_blocks: usize,
        train_lm_head: bool,
        train_embeddings: bool,
    ) -> Self {
        let n = model.blocks.len();
        let start_block = n.saturating_sub(n_train_blocks);
        let block_shadows = (start_block..n)
            .map(|b| QatBlockShadow::from_block(&model.blocks[b]))
            .collect();
        let lm_head_shadow = if train_lm_head {
            Some(QatLinearShadow::from_linear(&model.lm_head))
        } else {
            None
        };
        // Solo actualizamos `token_embd` cuando el backward llega hasta el bloque 0
        let embd_shadow = if train_embeddings && start_block == 0 {
            QatEmbeddingShadow::from_embeddings(&model.embeddings)
        } else {
            None
        };
        Self {
            start_block,
            block_shadows,
            lm_head_shadow,
            embd_shadow,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let mut total = 0usize;
        for b in &self.block_shadows {
            total += b.memory_bytes();
        }
        if let Some(ref lh) = self.lm_head_shadow {
            total += lh.memory_bytes();
        }
        if let Some(ref emb) = self.embd_shadow {
            total += emb.memory_bytes();
        }
        total
    }

    /// Ejecuta forward + backward sobre una secuencia completa, actualiza los pesos
    /// maestros FP32 vía AdamW y re-cuantiza in-place hacia el modelo `.gaje`.
    pub fn train_sequence(
        &mut self,
        model: &mut GenomicLLM,
        tokens: &[usize],
        lr: f32,
        lr_decay: f32,
        gclip: f32,
        weight_decay: f32,
    ) -> Result<QatStepStats, String> {
        if tokens.len() < 2 {
            return Ok(QatStepStats::default());
        }
        model.clear_cache_core();
        let n = model.blocks.len();
        let start = self.start_block.min(n);
        let n_active = n.saturating_sub(start);
        let n_tok = tokens.len() - 1;

        let mut block_accums: Vec<BlockGradAccum> = (0..n_active)
            .map(|_| BlockGradAccum::with_capacity(n_tok))
            .collect();
        let mut lm_inputs: Vec<Vec<f32>> = if self.lm_head_shadow.is_some() {
            Vec::with_capacity(n_tok)
        } else {
            Vec::new()
        };
        let mut lm_grads: Vec<Vec<f32>> = if self.lm_head_shadow.is_some() {
            Vec::with_capacity(n_tok)
        } else {
            Vec::new()
        };
        let mut emb_token_ids: Vec<usize> = if self.embd_shadow.is_some() {
            Vec::with_capacity(n_tok)
        } else {
            Vec::new()
        };
        let mut emb_grads: Vec<Vec<f32>> = if self.embd_shadow.is_some() {
            Vec::with_capacity(n_tok)
        } else {
            Vec::new()
        };

        let mut total_loss = 0.0f32;

        for i in 0..n_tok {
            let target = tokens[i + 1];
            let pos = if n > 0 {
                model.blocks[0].attn.k_cache_len()
            } else {
                0
            };

            let mut caches: Vec<BlockCache> = Vec::with_capacity(n);
            let mut h = model.get_token_embedding(tokens[i])?;
            for blk in &mut model.blocks {
                let (out, cache) = blk.forward_core_cached(h, pos)?;
                caches.push(cache);
                h = out;
            }
            let (h_norm, logits) = model.compute_output_norm_and_logits(&h, n)?;

            let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum_e = 0.0f32;
            let mut exps = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                let e = (logits[j] - max_l).exp();
                exps[j] = e;
                sum_e += e;
            }
            let prob = (exps[target] / sum_e).max(1e-12);
            total_loss -= prob.ln();
            let mut d_logits = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                d_logits[j] = exps[j] / sum_e;
            }
            d_logits[target] -= 1.0;

            if self.lm_head_shadow.is_some() {
                lm_inputs.push(h_norm.clone());
                lm_grads.push(d_logits.clone());
            }

            if n_active > 0 {
                let d_h = model.lm_head.backward_core(d_logits)?;
                let mut d_out = crate::compute::kernels::rms_norm_backward(
                    &h_norm,
                    &d_h,
                    &model.output_norm,
                    model.eps,
                );
                for b in (start..n).rev() {
                    d_out = model.blocks[b].backward_core_cached_accum(
                        &caches[b],
                        d_out,
                        gclip,
                        &mut block_accums[b - start],
                    )?;
                }
                if self.embd_shadow.is_some() {
                    emb_token_ids.push(tokens[i]);
                    emb_grads.push(d_out);
                }
            }
        }

        let mut total_flips = 0usize;
        if let Some(ref mut lm_sh) = self.lm_head_shadow {
            let in_refs: Vec<&[f32]> = lm_inputs.iter().map(|v| v.as_slice()).collect();
            let g_refs: Vec<&[f32]> = lm_grads.iter().map(|v| v.as_slice()).collect();
            total_flips +=
                lm_sh.step_batch_adamw(&mut model.lm_head, &in_refs, &g_refs, lr, weight_decay);
        }

        for b in (start..n).rev() {
            let depth = (n - 1 - b) as f32;
            let lr_b = lr * lr_decay.powf(depth);
            total_flips += self.block_shadows[b - start].apply_accum(
                &mut model.blocks[b],
                &block_accums[b - start],
                lr_b,
                weight_decay,
            );
        }

        let updated_tokens = if let Some(ref mut emb_sh) = self.embd_shadow {
            let lr_emb = lr * lr_decay.powf(n as f32);
            emb_sh.step_sparse_adamw(
                &mut model.embeddings,
                &emb_token_ids,
                &emb_grads,
                lr_emb,
                weight_decay,
            )
        } else {
            0
        };

        Ok(QatStepStats {
            loss: total_loss / (n_tok as f32),
            bit_flips: total_flips,
            updated_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::llm::birth::{create_born_organism_with_spec, BornArchProfile, BornSpec};

    fn tiny_spec(profile: BornArchProfile) -> BornSpec {
        BornSpec {
            name: format!("qat_{}", profile.as_str()),
            profile,
            vocab_size: 128,
            dim: 64,
            n_layers: 2,
            n_heads: 4,
            n_heads_kv: 2,
            intermediate_dim: 128,
            ffn_act: profile.default_ffn_act().to_string(),
            rope_base: 100000.0,
            qk_norm: true,
            tie_embeddings: false,
            eps: 1e-6,
            k_wta_ratio: 0.0,
            seed: 42,
        }
    }

    #[test]
    fn test_qat_asym_laser_flips_discrete_bits_updates_embeddings_and_converges() {
        let mut model = create_born_organism_with_spec(tiny_spec(BornArchProfile::AsymLaser));
        let emb_before = model.get_token_embedding(5).unwrap();
        let mut qat = QatTrainerState::new(&model, 2, true, true);
        let seq = vec![5usize, 11, 23, 37, 5, 11, 23, 37, 5, 11, 23, 37];

        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        let mut total_flips = 0usize;
        for step in 0..8 {
            let stats = qat
                .train_sequence(&mut model, &seq, 0.005, 0.95, 1.0, 0.01)
                .unwrap();
            assert!(stats.loss.is_finite());
            if step == 0 {
                first_loss = stats.loss;
            }
            last_loss = stats.loss;
            total_flips += stats.bit_flips;
            assert!(stats.updated_tokens > 0);
        }

        let emb_after = model.get_token_embedding(5).unwrap();
        let emb_diff: f32 = emb_before
            .iter()
            .zip(emb_after.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();

        assert!(
            total_flips > 0,
            "QAT Shadow AdamW debe voltear bits discretos en Q4_0/Q2_0 (flips={})",
            total_flips
        );
        assert!(emb_diff > 1e-4, "token_embd debe recibir gradientes reales");
        assert!(
            last_loss < first_loss * 0.5,
            "Loss debe caer >50%: {} -> {}",
            first_loss,
            last_loss
        );
    }

    #[test]
    fn test_qat_bitnet_and_q4_modern_flip_bits_and_converge() {
        for profile in [BornArchProfile::BitNetBorn, BornArchProfile::Q4Modern] {
            let mut model = create_born_organism_with_spec(tiny_spec(profile));
            let mut qat = QatTrainerState::new(&model, 2, true, true);
            let seq = vec![3usize, 9, 15, 21, 3, 9, 15, 21];

            let mut first = 0.0f32;
            let mut last = 0.0f32;
            let mut flips = 0usize;
            for step in 0..6 {
                let stats = qat
                    .train_sequence(&mut model, &seq, 0.005, 0.95, 1.0, 0.01)
                    .unwrap();
                assert!(stats.loss.is_finite(), "Perfil {:?} NaN", profile);
                if step == 0 {
                    first = stats.loss;
                }
                last = stats.loss;
                flips += stats.bit_flips;
            }
            assert!(flips > 0, "Perfil {:?} debe voltear códigos discretos", profile);
            assert!(
                last < first * 0.6,
                "Perfil {:?} debe converger: {} -> {}",
                profile,
                first,
                last
            );
        }
    }
}
