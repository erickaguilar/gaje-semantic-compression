// =============================================================================
// backward — Gradientes, refine con gradientes y mutaciones de GenomicLinear
// =============================================================================
use rayon::prelude::*;

use crate::nn::linear::database::WeightDatabase;
use crate::nn::linear::GenomicLinear;

impl GenomicLinear {
    /// Multiplicación transpuesta: d_input[j] = Σ_i W[i,j] * d_output[i].
    /// Devuelve el gradiente respecto a la entrada de la capa (backprop).
    ///
    /// Paralelizado por filas (i), pues el lm_head puede tener decenas de miles de
    /// filas (vocab) y su backward serial era el cuello de botella del entrenamiento.
    pub fn backward_core(&self, d_output: Vec<f32>) -> Result<Vec<f32>, String> {
        if self.out_features == 0 || self.in_features == 0 {
            return Ok(vec![0.0f32; self.in_features]);
        }
        let n_blocks = self.in_features / self.block_size;
        let in_f = self.in_features;

        let partial = |range: std::ops::Range<usize>| -> Vec<f32> {
            let mut acc = vec![0.0f32; in_f];
            for i in range {
                let g = d_output.get(i).copied().unwrap_or(0.0);
                if g.abs() < 1e-6 {
                    continue;
                }
                match &self.weight_db {
                    WeightDatabase::GenomicF32(db) => {
                        let row = i * in_f;
                        if row + in_f > db.len() {
                            continue;
                        }
                        for j in 0..in_f {
                            acc[j] += g * db[row + j];
                        }
                    }
                    WeightDatabase::Genomic4Bit(db) => {
                        // Genomic4Bit: W[i,j] = centroids[(i*n_blocks + b)*16 + nibble],
                        // con b = j/block_size. Layout: row_off = i*n_blocks*stride,
                        // stride=block_size/2.
                        let stride = self.stride;
                        if stride == 0 {
                            continue;
                        }
                        let row_off = i * n_blocks * stride;
                        if row_off + n_blocks * stride > db.len() {
                            continue;
                        }
                        for b in 0..n_blocks {
                            let c_off = (i * n_blocks + b) * 16;
                            let c_start = if self.centroids.len() >= c_off + 16 {
                                c_off
                            } else if self.centroids.len() >= 16 {
                                0
                            } else {
                                continue;
                            };
                            for k in 0..self.block_size {
                                let j = b * self.block_size + k;
                                if j >= in_f {
                                    break;
                                }
                                let byte_idx = k / 2;
                                let sub = k % 2;
                                let byte = db[row_off + b * stride + byte_idx];
                                // Elemento par (k%2==0) = nibble alto, impar = nibble bajo
                                // (alineado con `GenomicOperable::read` y el forward).
                                let nibble = if sub == 0 {
                                    (byte >> 4) as usize
                                } else {
                                    (byte & 0x0F) as usize
                                };
                                acc[j] += g * self.centroids[c_start + nibble];
                            }
                        }
                    }
                    WeightDatabase::GenomicQ4_0(db) => {
                        let row_off = i * n_blocks;
                        if row_off + n_blocks > db.len() {
                            continue;
                        }
                        for b in 0..n_blocks {
                            let block = db[row_off + b];
                            let gs = g * block.scale.to_f32();
                            let gm = g * block.min.to_f32();
                            let base = b * 32;
                            if base + 32 <= in_f {
                                let dst = &mut acc[base..base + 32];
                                for byte_idx in 0..16 {
                                    let byte = block.qs[byte_idx];
                                    let q0 = (byte & 0x0F) as f32;
                                    let q1 = (byte >> 4) as f32;
                                    dst[byte_idx * 2] += q0 * gs + gm;
                                    dst[byte_idx * 2 + 1] += q1 * gs + gm;
                                }
                            } else {
                                for k in 0..self.block_size {
                                    let j = base + k;
                                    if j >= in_f {
                                        break;
                                    }
                                    acc[j] += (block.q_value(k) as f32) * gs + gm;
                                }
                            }
                        }
                    }
                    WeightDatabase::GenomicQ8_0(db) => {
                        let row_off = i * n_blocks;
                        if row_off + n_blocks > db.len() {
                            continue;
                        }
                        for b in 0..n_blocks {
                            let block = db[row_off + b];
                            let gs = g * block.scale.to_f32();
                            let base = b * 32;
                            let lim = (base + 32).min(in_f);
                            for (k, j) in (base..lim).enumerate() {
                                acc[j] += (block.qs[k] as f32) * gs;
                            }
                        }
                    }
                    WeightDatabase::GenomicQ2_0(db) => {
                        let row_off = i * n_blocks;
                        if row_off + n_blocks > db.len() {
                            continue;
                        }
                        for b in 0..n_blocks {
                            let block = db[row_off + b];
                            let gs = g * block.scale.to_f32();
                            let gm = g * block.min.to_f32();
                            let base = b * 32;
                            if base + 32 <= in_f {
                                let dst = &mut acc[base..base + 32];
                                for byte_idx in 0..8 {
                                    let byte = block.qs[byte_idx];
                                    let off = byte_idx * 4;
                                    dst[off] += ((byte & 0b11) as f32) * gs + gm;
                                    dst[off + 1] += (((byte >> 2) & 0b11) as f32) * gs + gm;
                                    dst[off + 2] += (((byte >> 4) & 0b11) as f32) * gs + gm;
                                    dst[off + 3] += (((byte >> 6) & 0b11) as f32) * gs + gm;
                                }
                            } else {
                                for k in 0..self.block_size {
                                    let j = base + k;
                                    if j >= in_f {
                                        break;
                                    }
                                    acc[j] += (block.q_value(k) as f32) * gs + gm;
                                }
                            }
                        }
                    }
                    WeightDatabase::BitNetI2S(db) => {
                        let row_off = i * n_blocks;
                        if row_off + n_blocks > db.len() {
                            continue;
                        }
                        const LUT: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
                        for b in 0..n_blocks {
                            let block = db[row_off + b];
                            let gs = g * block.scale.to_f32();
                            let base = b * 32;
                            if base + 32 <= in_f {
                                let dst = &mut acc[base..base + 32];
                                for byte_idx in 0..8 {
                                    let byte = block.qs[byte_idx];
                                    let off = byte_idx * 4;
                                    dst[off] += LUT[(byte & 0b11) as usize] * gs;
                                    dst[off + 1] += LUT[((byte >> 2) & 0b11) as usize] * gs;
                                    dst[off + 2] += LUT[((byte >> 4) & 0b11) as usize] * gs;
                                    dst[off + 3] += LUT[((byte >> 6) & 0b11) as usize] * gs;
                                }
                            } else {
                                for k in 0..self.block_size {
                                    let j = base + k;
                                    if j >= in_f {
                                        break;
                                    }
                                    acc[j] += (block.trit_value(k) as f32) * gs;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            acc
        };

        let out = self.out_features;
        let n_threads = rayon::current_num_threads();
        let parts: Vec<Vec<f32>> = (0..n_threads)
            .into_par_iter()
            .map(|c| {
                let start = c * out / n_threads;
                let end = (((c + 1) * out) / n_threads).min(out);
                partial(start..end)
            })
            .collect();
        let mut d_input = vec![0.0f32; in_f];
        for part in parts {
            for j in 0..in_f {
                d_input[j] += part[j];
            }
        }
        Ok(d_input)
    }
    /// Etapa 3 del plan IQAT_Q4_0_BODY_DESIGN: re-cuantizacion de `q` con STE.
    ///
    /// Ademas de la QAT de escala/min de `refine_with_grads_core`, actualiza los
    /// niveles enteros `q` tratando la de-quantizacion como identidad
    /// (Straight-Through Estimator): dW/dq = scale, por lo que
    ///   grad_q[i,b,k] = grads[i] * input[j] * scale[i,b]
    ///   q <- clamp(round(q - lr*grad_q), 0, 15)   (Q4_0)
    /// Variantes no Q4_0/Q8_0 delegan al refinamiento existente.
    pub fn refine_with_grads_ste_core(
        &mut self,
        input: Vec<f32>,
        grads: Vec<f32>,
        lr: f32,
    ) -> Result<(), String> {
        let inputs = [input.as_slice()];
        let grad_slices = [grads.as_slice()];
        self.refine_with_grads_batch_core(&inputs, &grad_slices, lr, true)
    }

    /// Actualización de pesos por lotes sobre múltiples tokens `(inputs[t], grads[t])` en una
    /// sola pasada paralela con Rayon (`par_chunks_mut`), cero alocaciones en heap por fila y
    /// búfer L1 `[f32; 32]` por bloque cuantizado.
    ///
    /// Si `ste_quants` es `true`, además de `scale`/`min` actualiza los códigos discretos (`Q2_0`,
    /// `Q4_0`, `Q8_0`, `I2_S`) vía Straight-Through Estimator únicamente cuando algún peso del bloque
    /// supera el umbral matemático `|lr * gw * scale| >= 0.5`.
    pub fn refine_with_grads_batch_core(
        &mut self,
        inputs: &[&[f32]],
        grads: &[&[f32]],
        lr: f32,
        ste_quants: bool,
    ) -> Result<(), String> {
        let t_len = inputs.len().min(grads.len());
        if t_len == 0 || self.in_features == 0 || self.out_features == 0 {
            return Ok(());
        }
        let in_f = self.in_features;
        let out_f = self.out_features;
        let bs = self.block_size;

        match &mut self.weight_db {
            WeightDatabase::GenomicF32(db) => {
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / in_f).min(out_f);
                db_mut[..max_rows * in_f]
                    .par_chunks_mut(in_f)
                    .enumerate()
                    .for_each(|(i, row)| {
                        for t in 0..t_len {
                            let g = grads[t].get(i).copied().unwrap_or(0.0);
                            if g.abs() < 1e-7 {
                                continue;
                            }
                            let lr_g = lr * g;
                            let inp = inputs[t];
                            let lim = in_f.min(inp.len());
                            for j in 0..lim {
                                row[j] -= lr_g * inp[j];
                            }
                        }
                    });
                #[cfg(feature = "gpu")]
                crate::compute::gpu::pipeline::invalidate_gpu_weights_cache(db_mut.as_ptr());
                return Ok(());
            }
            WeightDatabase::GenomicQ2_0(db) => {
                if bs == 0 {
                    return Ok(());
                }
                let n_blk = in_f / bs;
                if n_blk == 0 {
                    return Ok(());
                }
                let max_scale = 10.0f32;
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / n_blk).min(out_f);
                db_mut[..max_rows * n_blk]
                    .par_chunks_mut(n_blk)
                    .enumerate()
                    .for_each(|(i, row_blocks)| {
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
                            let mut nb = row_blocks[b];
                            let mut g_scale = 0.0f32;
                            let mut g_min = 0.0f32;
                            let mut max_abs_gw = 0.0f32;
                            for byte_idx in 0..8 {
                                let byte = nb.qs[byte_idx];
                                let off = byte_idx * 4;
                                if off + 4 <= lim {
                                    let w0 = gw[off];
                                    let w1 = gw[off + 1];
                                    let w2 = gw[off + 2];
                                    let w3 = gw[off + 3];
                                    g_scale += w0 * ((byte & 0b11) as f32)
                                        + w1 * (((byte >> 2) & 0b11) as f32)
                                        + w2 * (((byte >> 4) & 0b11) as f32)
                                        + w3 * (((byte >> 6) & 0b11) as f32);
                                    g_min += w0 + w1 + w2 + w3;
                                    max_abs_gw = max_abs_gw
                                        .max(w0.abs())
                                        .max(w1.abs())
                                        .max(w2.abs())
                                        .max(w3.abs());
                                }
                            }
                            let d_scale = (lr * g_scale).clamp(-0.02, 0.02);
                            let d_min = (lr * g_min).clamp(-0.02, 0.02);
                            let scale_new =
                                (nb.scale.to_f32() - d_scale).clamp(-max_scale, max_scale);
                            nb.scale = half::f16::from_f32(scale_new);
                            nb.min = half::f16::from_f32(nb.min.to_f32() - d_min);
                            let step_coeff = lr * scale_new;
                            if ste_quants && (max_abs_gw * step_coeff.abs()) >= 0.5 {
                                for byte_idx in 0..8 {
                                    let byte = nb.qs[byte_idx];
                                    let off = byte_idx * 4;
                                    let q0 = (((byte & 0b11) as f32 - step_coeff * gw[off]).round()
                                        as i32)
                                        .clamp(0, 3)
                                        as u8;
                                    let q1 = ((((byte >> 2) & 0b11) as f32
                                        - step_coeff * gw[off + 1])
                                        .round()
                                        as i32)
                                        .clamp(0, 3)
                                        as u8;
                                    let q2 = ((((byte >> 4) & 0b11) as f32
                                        - step_coeff * gw[off + 2])
                                        .round()
                                        as i32)
                                        .clamp(0, 3)
                                        as u8;
                                    let q3 = ((((byte >> 6) & 0b11) as f32
                                        - step_coeff * gw[off + 3])
                                        .round()
                                        as i32)
                                        .clamp(0, 3)
                                        as u8;
                                    nb.qs[byte_idx] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
                                }
                            }
                            row_blocks[b] = nb;
                        }
                    });
                return Ok(());
            }
            WeightDatabase::GenomicQ4_0(db) => {
                if bs == 0 {
                    return Ok(());
                }
                let n_blk = in_f / bs;
                if n_blk == 0 {
                    return Ok(());
                }
                let max_scale = 10.0f32;
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / n_blk).min(out_f);
                db_mut[..max_rows * n_blk]
                    .par_chunks_mut(n_blk)
                    .enumerate()
                    .for_each(|(i, row_blocks)| {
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
                            let mut nb = row_blocks[b];
                            let mut g_scale = 0.0f32;
                            let mut g_min = 0.0f32;
                            let mut max_abs_gw = 0.0f32;
                            for byte_idx in 0..16 {
                                let byte = nb.qs[byte_idx];
                                let off = byte_idx * 2;
                                if off + 2 <= lim {
                                    let w0 = gw[off];
                                    let w1 = gw[off + 1];
                                    g_scale +=
                                        w0 * ((byte & 0x0F) as f32) + w1 * ((byte >> 4) as f32);
                                    g_min += w0 + w1;
                                    max_abs_gw = max_abs_gw.max(w0.abs()).max(w1.abs());
                                }
                            }
                            let d_scale = (lr * g_scale).clamp(-0.02, 0.02);
                            let d_min = (lr * g_min).clamp(-0.02, 0.02);
                            let scale_new =
                                (nb.scale.to_f32() - d_scale).clamp(-max_scale, max_scale);
                            nb.scale = half::f16::from_f32(scale_new);
                            nb.min = half::f16::from_f32(nb.min.to_f32() - d_min);
                            let step_coeff = lr * scale_new;
                            if ste_quants && (max_abs_gw * step_coeff.abs()) >= 0.5 {
                                for byte_idx in 0..16 {
                                    let byte = nb.qs[byte_idx];
                                    let off = byte_idx * 2;
                                    let q0 = (((byte & 0x0F) as f32 - step_coeff * gw[off]).round()
                                        as i32)
                                        .clamp(0, 15)
                                        as u8;
                                    let q1 = (((byte >> 4) as f32 - step_coeff * gw[off + 1])
                                        .round()
                                        as i32)
                                        .clamp(0, 15)
                                        as u8;
                                    nb.qs[byte_idx] = q0 | (q1 << 4);
                                }
                            }
                            row_blocks[b] = nb;
                        }
                    });
                return Ok(());
            }
            WeightDatabase::GenomicQ8_0(db) => {
                if bs == 0 {
                    return Ok(());
                }
                let n_blk = in_f / bs;
                if n_blk == 0 {
                    return Ok(());
                }
                let max_scale = 100.0f32;
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / n_blk).min(out_f);
                db_mut[..max_rows * n_blk]
                    .par_chunks_mut(n_blk)
                    .enumerate()
                    .for_each(|(i, row_blocks)| {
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
                            let mut nb = row_blocks[b];
                            let mut g_scale = 0.0f32;
                            let mut max_abs_gw = 0.0f32;
                            for k in 0..lim {
                                g_scale += gw[k] * (nb.qs[k] as f32);
                                max_abs_gw = max_abs_gw.max(gw[k].abs());
                            }
                            let d_scale = (lr * g_scale).clamp(-0.02, 0.02);
                            let scale_new =
                                (nb.scale.to_f32() - d_scale).clamp(-max_scale, max_scale);
                            nb.scale = half::f16::from_f32(scale_new);
                            let step_coeff = lr * scale_new;
                            if ste_quants && (max_abs_gw * step_coeff.abs()) >= 0.5 {
                                for k in 0..lim {
                                    let q_new = ((nb.qs[k] as f32 - step_coeff * gw[k]).round()
                                        as i32)
                                        .clamp(-127, 127);
                                    nb.qs[k] = q_new as i8;
                                }
                            }
                            row_blocks[b] = nb;
                        }
                    });
                return Ok(());
            }
            WeightDatabase::BitNetI2S(db) => {
                if bs == 0 {
                    return Ok(());
                }
                let n_blk = in_f / bs;
                if n_blk == 0 {
                    return Ok(());
                }
                let max_scale = 10.0f32;
                let db_mut = db.make_mut();
                let max_rows = (db_mut.len() / n_blk).min(out_f);
                const LUT: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
                db_mut[..max_rows * n_blk]
                    .par_chunks_mut(n_blk)
                    .enumerate()
                    .for_each(|(i, row_blocks)| {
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
                            let mut nb = row_blocks[b];
                            let mut g_scale = 0.0f32;
                            let mut max_abs_gw = 0.0f32;
                            for byte_idx in 0..8 {
                                let byte = nb.qs[byte_idx];
                                let off = byte_idx * 4;
                                if off + 4 <= lim {
                                    let w0 = gw[off];
                                    let w1 = gw[off + 1];
                                    let w2 = gw[off + 2];
                                    let w3 = gw[off + 3];
                                    g_scale += w0 * LUT[(byte & 0b11) as usize]
                                        + w1 * LUT[((byte >> 2) & 0b11) as usize]
                                        + w2 * LUT[((byte >> 4) & 0b11) as usize]
                                        + w3 * LUT[((byte >> 6) & 0b11) as usize];
                                    max_abs_gw = max_abs_gw
                                        .max(w0.abs())
                                        .max(w1.abs())
                                        .max(w2.abs())
                                        .max(w3.abs());
                                }
                            }
                            let d_scale = (lr * g_scale).clamp(-0.02, 0.02);
                            let scale_new = (nb.scale.to_f32() - d_scale).clamp(1e-4, max_scale);
                            nb.scale = half::f16::from_f32(scale_new);
                            let step_coeff = lr * scale_new;
                            if ste_quants && (max_abs_gw * step_coeff.abs()) >= 0.5 {
                                for byte_idx in 0..8 {
                                    let byte = nb.qs[byte_idx];
                                    let off = byte_idx * 4;
                                    let t0 = ((LUT[(byte & 0b11) as usize] - step_coeff * gw[off])
                                        .round()
                                        as i32)
                                        .clamp(-1, 1)
                                        as i8;
                                    let t1 = ((LUT[((byte >> 2) & 0b11) as usize]
                                        - step_coeff * gw[off + 1])
                                        .round()
                                        as i32)
                                        .clamp(-1, 1)
                                        as i8;
                                    let t2 = ((LUT[((byte >> 4) & 0b11) as usize]
                                        - step_coeff * gw[off + 2])
                                        .round()
                                        as i32)
                                        .clamp(-1, 1)
                                        as i8;
                                    let t3 = ((LUT[((byte >> 6) & 0b11) as usize]
                                        - step_coeff * gw[off + 3])
                                        .round()
                                        as i32)
                                        .clamp(-1, 1)
                                        as i8;
                                    nb.qs[byte_idx] = crate::io::header::I2SBlock::trit_to_code(t0)
                                        | (crate::io::header::I2SBlock::trit_to_code(t1) << 2)
                                        | (crate::io::header::I2SBlock::trit_to_code(t2) << 4)
                                        | (crate::io::header::I2SBlock::trit_to_code(t3) << 6);
                                }
                            }
                            row_blocks[b] = nb;
                        }
                    });
                return Ok(());
            }
            _ => {}
        }

        // Fallback para formatos heredados de centroides (Genomic2Bit / Genomic4Bit)
        for t in 0..t_len {
            self.refine_with_grads_core(inputs[t].to_vec(), grads[t].to_vec(), lr)?;
        }
        Ok(())
    }

    pub fn refine_with_grads_core(
        &mut self,
        input: Vec<f32>,
        grads: Vec<f32>,
        lr: f32,
    ) -> Result<(), String> {
        let n_blocks = (self.in_features + self.block_size - 1) / self.block_size;

        // Las variantes basadas en centroides (2/4-bit) no pueden refinar sin
        // centroids. GenomicF32 (lm_head/embeddings densos) no usa centroids y
        // debe actualizarse siempre; de lo contrario queda como no-op silencioso.
        let centroid_based = matches!(
            self.weight_db,
            WeightDatabase::Genomic2Bit(_) | WeightDatabase::Genomic4Bit(_)
        );
        if self.centroids.is_empty() && centroid_based {
            return Ok(());
        }

        match &mut self.weight_db {
            WeightDatabase::Genomic2Bit(db) => {
                let mut centroid_grads = vec![0.0f32; self.centroids.len()];
                let mut centroid_counts = vec![0.0f32; self.centroids.len()];

                for i in 0..self.out_features {
                    let g_val = grads.get(i).cloned().unwrap_or(0.0);
                    if g_val == 0.0 {
                        continue;
                    }

                    let row_off = i * n_blocks * self.stride;
                    if row_off + n_blocks * self.stride <= db.len() {
                        for b in 0..n_blocks {
                            let c_off = (i * n_blocks + b) * 4;
                            let has_block_centroids =
                                self.centroids.len() > 4 && c_off + 4 <= self.centroids.len();

                            let block_db =
                                &db[row_off + b * self.stride..row_off + (b + 1) * self.stride];
                            for k in 0..self.block_size {
                                let j = b * self.block_size + k;
                                if j >= self.in_features {
                                    break;
                                }
                                let x_val = input.get(j).cloned().unwrap_or(0.0);

                                let byte_idx = k / 4;
                                let sub_idx = k % 4;
                                if byte_idx < block_db.len() {
                                    let bit_val = ((block_db[byte_idx] >> ((3 - sub_idx) * 2))
                                        & 0b11)
                                        as usize;
                                    let c_idx = if has_block_centroids {
                                        c_off + bit_val
                                    } else {
                                        bit_val % self.centroids.len()
                                    };

                                    centroid_grads[c_idx] += g_val * x_val;
                                    centroid_counts[c_idx] += 1.0;
                                }
                            }
                        }
                    }
                }

                let centroids = self.centroids.make_mut();
                for c_idx in 0..centroids.len() {
                    if centroid_counts[c_idx] > 0.0 {
                        centroids[c_idx] -= lr * (centroid_grads[c_idx] / centroid_counts[c_idx]);
                    }
                }
            }
            WeightDatabase::Genomic4Bit(db) => {
                let mut centroid_grads = vec![0.0f32; self.centroids.len()];
                let mut centroid_counts = vec![0.0f32; self.centroids.len()];

                for i in 0..self.out_features {
                    let g_val = grads.get(i).cloned().unwrap_or(0.0);
                    if g_val == 0.0 {
                        continue;
                    }
                    let row_off = i * n_blocks * self.stride;
                    if row_off + n_blocks * self.stride <= db.len() {
                        for b in 0..n_blocks {
                            let c_off = (i * n_blocks + b) * 16;
                            let has_block_centroids =
                                self.centroids.len() > 16 && c_off + 16 <= self.centroids.len();

                            for k in 0..self.block_size {
                                let j = b * self.block_size + k;
                                if j >= self.in_features {
                                    break;
                                }
                                let x_val = input.get(j).cloned().unwrap_or(0.0);

                                let byte_idx = k / 2;
                                let sub_idx = k % 2;
                                if byte_idx < self.stride {
                                    let byte = db[row_off + b * self.stride + byte_idx];
                                    let bit_val = if sub_idx == 0 {
                                        (byte >> 4) as usize
                                    } else {
                                        (byte & 0x0F) as usize
                                    };
                                    let c_idx = if has_block_centroids {
                                        c_off + bit_val
                                    } else {
                                        bit_val % self.centroids.len()
                                    };
                                    centroid_grads[c_idx] += g_val * x_val;
                                    centroid_counts[c_idx] += 1.0;
                                }
                            }
                        }
                    }
                }
                let centroids = self.centroids.make_mut();
                for c_idx in 0..centroids.len() {
                    if centroid_counts[c_idx] > 0.0 {
                        // Gradiente verdadero del centroide: la SUMA de
                        // g_val*x_val (los pesos comparten el valor c, así que
                        // dL/dc = Σ contribuciones). NO dividir por el conteo.
                        let delta = (lr * centroid_grads[c_idx]).clamp(-0.05, 0.05);
                        centroids[c_idx] = (centroids[c_idx] - delta).clamp(-20.0, 20.0);
                    }
                }
            }
            WeightDatabase::GenomicF32(_)
            | WeightDatabase::GenomicQ4_0(_)
            | WeightDatabase::GenomicQ8_0(_) => {
                let inputs = [input.as_slice()];
                let grad_slices = [grads.as_slice()];
                return self.refine_with_grads_batch_core(&inputs, &grad_slices, lr, false);
            }
            WeightDatabase::GenomicQ2_0(_) | WeightDatabase::BitNetI2S(_) => {
                let inputs = [input.as_slice()];
                let grad_slices = [grads.as_slice()];
                return self.refine_with_grads_batch_core(&inputs, &grad_slices, lr, true);
            }
        }
        Ok(())
    }
    pub fn apply_mutation_core(&mut self, _delta: Vec<f32>, _undo: bool) -> Result<(), String> {
        Ok(())
    }
    pub fn apply_weighted_mutation_core(
        &mut self,
        _delta: Vec<f32>,
        _weight: f32,
    ) -> Result<(), String> {
        Ok(())
    }
    pub fn mutate_random_core(&mut self, _scale: f32) -> Result<Vec<f32>, String> {
        Ok(vec![])
    }
    pub fn recalibrate_centroids_core(&mut self, _shift: f32) -> Result<(), String> {
        Ok(())
    }
    pub fn apply_vector_equilibrium_alignment_core(
        &mut self,
        _strength: f32,
    ) -> Result<(), String> {
        Ok(())
    }
    pub fn anchors_sparse_buffer(&self) -> Vec<u8> {
        vec![]
    }
}
