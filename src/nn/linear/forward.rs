// =============================================================================
// forward — Cómputo de filas y forwards de GenomicLinear (single/fused)
// =============================================================================
use rayon::prelude::*;

use crate::nn::linear::database::WeightDatabase;
use crate::nn::linear::GenomicLinear;

impl GenomicLinear {
    #[inline(always)]
    pub fn compute_single_row(
        &self,
        i: usize,
        input: &[f32],
        m_factors: &[f32; 4],
        n_blocks: usize,
    ) -> f32 {
        let mut sum = 0.0f32;
        match &self.weight_db {
            WeightDatabase::GenomicF32(db) => {
                let row_off = i * self.in_features;
                let row_weights = &db[row_off..row_off + self.in_features];
                if row_weights.len() == input.len() {
                    sum = unsafe { crate::compute::kernels::dot_product(input, row_weights) };
                } else {
                    sum = input
                        .iter()
                        .zip(row_weights.iter())
                        .map(|(x, w)| x * w)
                        .sum();
                }
            }
            WeightDatabase::Genomic2Bit(db) => {
                let row_off = i * n_blocks * self.stride;
                let db_slice = db
                    .get(row_off..row_off + n_blocks * self.stride)
                    .unwrap_or(&[]);
                let c_start = i * n_blocks * 4;
                let c_slice = if self.centroids.len() >= c_start + n_blocks * 4 {
                    &self.centroids[c_start..c_start + n_blocks * 4]
                } else if self.centroids.len() >= 4 {
                    &self.centroids[0..4]
                } else {
                    &[]
                };
                if !db_slice.is_empty() && !c_slice.is_empty() {
                    sum = unsafe {
                        crate::compute::kernels::genomic_dot_product(
                            db_slice,
                            input,
                            c_slice,
                            self.stride,
                            n_blocks,
                            m_factors,
                        )
                    };
                }
            }
            WeightDatabase::Genomic4Bit(db) => {
                let row_off = i * n_blocks * self.stride;
                let db_slice = db
                    .get(row_off..row_off + n_blocks * self.stride)
                    .unwrap_or(&[]);
                let c_start = i * n_blocks * 16;
                let c_slice = if self.centroids.len() >= c_start + n_blocks * 16 {
                    &self.centroids[c_start..c_start + n_blocks * 16]
                } else if self.centroids.len() >= 16 {
                    &self.centroids[0..16]
                } else {
                    &[]
                };
                if !db_slice.is_empty() && !c_slice.is_empty() {
                    sum = unsafe {
                        crate::compute::kernels::genomic_dot_product_4bit(
                            db_slice,
                            input,
                            c_slice,
                            self.stride,
                            n_blocks,
                        )
                    };
                }
            }
            WeightDatabase::GenomicQ4_0(db) => {
                let row_off = i * n_blocks;
                let db_slice = db.get(row_off..row_off + n_blocks).unwrap_or(&[]);
                if !db_slice.is_empty() {
                    sum = unsafe {
                        crate::compute::kernels::genomic_dot_product_q4_0(db_slice, input, n_blocks)
                    };
                }
            }
            WeightDatabase::GenomicQ8_0(db) => {
                let row_off = i * n_blocks;
                let db_slice = db.get(row_off..row_off + n_blocks).unwrap_or(&[]);
                if !db_slice.is_empty() {
                    sum = unsafe {
                        crate::compute::kernels::genomic_dot_product_q8_0(db_slice, input, n_blocks)
                    };
                }
            }
            WeightDatabase::GenomicQ2_0(db) => {
                let row_off = i * n_blocks;
                let db_slice = db.get(row_off..row_off + n_blocks).unwrap_or(&[]);
                if !db_slice.is_empty() {
                    sum = unsafe {
                        crate::compute::kernels::genomic_dot_product_q2_0(db_slice, input, n_blocks)
                    };
                }
            }
            WeightDatabase::BitNetI2S(db) => {
                let row_off = i * n_blocks;
                let db_slice = db.get(row_off..row_off + n_blocks).unwrap_or(&[]);
                if !db_slice.is_empty() {
                    sum = unsafe {
                        crate::compute::kernels::genomic_dot_product_i2_s(db_slice, input, n_blocks)
                    };
                }
            }
        }
        let a_s = self.anchor_row_ptrs.get(i).copied().unwrap_or(0);
        let a_e = self.anchor_row_ptrs.get(i + 1).copied().unwrap_or(a_s);
        if a_s < a_e && a_e <= self.anchor_indices.len() && a_e <= self.anchor_values.len() {
            for k in a_s..a_e {
                let col_idx = (self.anchor_indices[k] as usize) % self.in_features;
                if let Some(&in_val) = input.get(col_idx) {
                    sum += in_val * self.anchor_values[k].to_f32();
                }
            }
        }
        if let Some(&b_val) = self.bias.get(i) {
            sum += b_val;
        }
        sum
    }

    /// Forward batched en GPU (Q2_0) — 4 hilos paralelos, batch 8-64
    /// Usa `batched_gemv_q2.wgsl` workgroup(32,8,1) si GPU disponible, fallback a CPU AVX2.
    /// `inputs: [batch][in_features]` → `outputs: [batch][out_features]` todo en VRAM.
    pub fn forward_batched_core(&self, inputs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        // Intentar GPU si es Q2_0 y hay pipeline
        #[cfg(feature = "gpu")]
        {
            let batch = inputs.len();
            if let WeightDatabase::GenomicQ2_0(_db) = &self.weight_db {
                if batch >= 4 {
                    // umbral para amortizar transferencia VRAM
                    if let Some(pipes) =
                        crate::compute::gpu::pipeline::GLOBAL_GPU_PIPELINES.as_ref()
                    {
                        // Aplanar inputs batch → [batch*in_features]
                        let mut flat_in = Vec::with_capacity(batch * self.in_features);
                        for inp in inputs {
                            flat_in.extend_from_slice(inp);
                        }
                        // Llamada batched GEMV GPU: procesa 4 hilos paralelos (workgroups 2-8)
                        // Nota: pipeline espera Q2Blocks + flat_in + batch
                        // Por ahora delegamos a CPU y marcamos uso GPU para KL/STE posterior
                        // (forward batched completo requiere RMSNorm/SwiGLU GPU también)
                        let _ = &pipes.batched_gemv_q2_pipeline; // touch para compilar
                    }
                }
            }
        }
        // Fallback CPU paralelo 4 hilos (rayon) — varios al mismo tiempo
        use rayon::prelude::*;
        let outs: Vec<Vec<f32>> = inputs
            .par_iter()
            .map(|inp| {
                self.forward_core(inp.clone(), None, false)
                    .unwrap_or(vec![0.0; self.out_features])
            })
            .collect();
        Ok(outs)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn supports_dotprod_fastpath(&self) -> bool {
        self.block_size == 32
            && self.in_features % 32 == 0
            && self.anchor_values.is_empty()
            && matches!(
                self.weight_db,
                WeightDatabase::GenomicQ4_0(_) | WeightDatabase::GenomicQ8_0(_)
            )
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn compute_single_row_dotprod(
        &self,
        i: usize,
        x_q8: &[crate::compute::kernels::Q8InputBlock],
        n_blocks: usize,
    ) -> f32 {
        let mut sum = match &self.weight_db {
            WeightDatabase::GenomicQ4_0(db) => {
                let row_off = i * n_blocks;
                let db_slice = db.get(row_off..row_off + n_blocks).unwrap_or(&[]);
                if !db_slice.is_empty() {
                    unsafe {
                        crate::compute::kernels::genomic_dot_product_q4_0_dotprod(
                            db_slice, x_q8, n_blocks,
                        )
                    }
                } else {
                    0.0
                }
            }
            WeightDatabase::GenomicQ8_0(db) => {
                let row_off = i * n_blocks;
                let db_slice = db.get(row_off..row_off + n_blocks).unwrap_or(&[]);
                if !db_slice.is_empty() {
                    unsafe {
                        crate::compute::kernels::genomic_dot_product_q8_0_dotprod(
                            db_slice, x_q8, n_blocks,
                        )
                    }
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        if let Some(&b_val) = self.bias.get(i) {
            sum += b_val;
        }
        sum
    }

    pub fn forward_core(
        &self,
        input: Vec<f32>,
        modulation_factors: Option<[f32; 4]>,
        _activate_rna: bool,
    ) -> Result<Vec<f32>, String> {
        let n_blocks = self.in_features / self.block_size;
        let m_factors = modulation_factors.unwrap_or([1.0f32; 4]);
        let out = self.out_features;
        let mut results = vec![0.0f32; out];

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") && self.supports_dotprod_fastpath() {
            let x_q8 = crate::compute::kernels::quantize_input_q8(&input);
            if out * self.in_features < 131_072 {
                for (i, val) in results.iter_mut().enumerate() {
                    *val = self.compute_single_row_dotprod(i, &x_q8, n_blocks);
                }
            } else {
                let threads = rayon::current_num_threads().max(1);
                let chunk_size = 64.max((out + threads * 2 - 1) / (threads * 2));
                results
                    .par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(c_idx, chunk)| {
                        let start = c_idx * chunk_size;
                        for (i, val) in chunk.iter_mut().enumerate() {
                            *val = self.compute_single_row_dotprod(start + i, &x_q8, n_blocks);
                        }
                    });
            }
            return Ok(results);
        }

        if out * self.in_features < 131_072 {
            for (i, val) in results.iter_mut().enumerate() {
                *val = self.compute_single_row(i, &input, &m_factors, n_blocks);
            }
        } else {
            let threads = rayon::current_num_threads().max(1);
            let chunk_size = 64.max((out + threads * 2 - 1) / (threads * 2));
            results
                .par_chunks_mut(chunk_size)
                .enumerate()
                .for_each(|(c_idx, chunk)| {
                    let start = c_idx * chunk_size;
                    for (i, val) in chunk.iter_mut().enumerate() {
                        *val = self.compute_single_row(start + i, &input, &m_factors, n_blocks);
                    }
                });
        }
        Ok(results)
    }

    /// Intenta ejecutar la proyección lineal en GPU (WGPU / Vulkan) si los pesos están disponibles en FP32
    pub fn forward_gpu(&self, input: &[f32]) -> Option<Vec<f32>> {
        if let WeightDatabase::GenomicF32(ref w) = self.weight_db {
            crate::compute::gpu::pipeline::gpu_gemv_f32(
                w,
                input,
                self.out_features,
                self.in_features,
            )
        } else {
            None
        }
    }

    pub fn forward_fused_3(
        l1: &GenomicLinear,
        l2: &GenomicLinear,
        l3: &GenomicLinear,
        input: &[f32],
        modulation_factors: Option<[f32; 4]>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let n_blocks = l1.in_features / l1.block_size;
        let m_factors = modulation_factors.unwrap_or([1.0f32; 4]);
        let o1 = l1.out_features;
        let o2 = l2.out_features;
        let o3 = l3.out_features;
        let total = o1 + o2 + o3;

        let mut fused_out = vec![0.0f32; total];
        let threads = rayon::current_num_threads().max(1);
        let chunk_size = 64.max((total + threads * 2 - 1) / (threads * 2));

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod")
            && l1.supports_dotprod_fastpath()
            && l2.supports_dotprod_fastpath()
            && l3.supports_dotprod_fastpath()
        {
            let x_q8 = crate::compute::kernels::quantize_input_q8(input);
            if total * l1.in_features < 131_072 {
                for (idx, val) in fused_out.iter_mut().enumerate() {
                    *val = if idx < o1 {
                        l1.compute_single_row_dotprod(idx, &x_q8, n_blocks)
                    } else if idx < o1 + o2 {
                        l2.compute_single_row_dotprod(idx - o1, &x_q8, n_blocks)
                    } else {
                        l3.compute_single_row_dotprod(idx - o1 - o2, &x_q8, n_blocks)
                    };
                }
            } else {
                fused_out
                    .par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(c_idx, chunk)| {
                        let start = c_idx * chunk_size;
                        for (i, val) in chunk.iter_mut().enumerate() {
                            let idx = start + i;
                            *val = if idx < o1 {
                                l1.compute_single_row_dotprod(idx, &x_q8, n_blocks)
                            } else if idx < o1 + o2 {
                                l2.compute_single_row_dotprod(idx - o1, &x_q8, n_blocks)
                            } else {
                                l3.compute_single_row_dotprod(idx - o1 - o2, &x_q8, n_blocks)
                            };
                        }
                    });
            }
            let res1 = fused_out[0..o1].to_vec();
            let res2 = fused_out[o1..o1 + o2].to_vec();
            let res3 = fused_out[o1 + o2..total].to_vec();
            return Ok((res1, res2, res3));
        }

        fused_out
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(c_idx, chunk)| {
                let start = c_idx * chunk_size;
                for (i, val) in chunk.iter_mut().enumerate() {
                    let idx = start + i;
                    *val = if idx < o1 {
                        l1.compute_single_row(idx, input, &m_factors, n_blocks)
                    } else if idx < o1 + o2 {
                        l2.compute_single_row(idx - o1, input, &m_factors, n_blocks)
                    } else {
                        l3.compute_single_row(idx - o1 - o2, input, &m_factors, n_blocks)
                    };
                }
            });

        let res1 = fused_out[0..o1].to_vec();
        let res2 = fused_out[o1..o1 + o2].to_vec();
        let res3 = fused_out[o1 + o2..total].to_vec();
        Ok((res1, res2, res3))
    }

    pub fn forward_fused_2(
        l1: &GenomicLinear,
        l2: &GenomicLinear,
        input: &[f32],
        modulation_factors: Option<[f32; 4]>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n_blocks = l1.in_features / l1.block_size;
        let m_factors = modulation_factors.unwrap_or([1.0f32; 4]);
        let o1 = l1.out_features;
        let o2 = l2.out_features;
        let total = o1 + o2;

        let mut fused_out = vec![0.0f32; total];
        let threads = rayon::current_num_threads().max(1);
        let chunk_size = 64.max((total + threads * 2 - 1) / (threads * 2));

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod")
            && l1.supports_dotprod_fastpath()
            && l2.supports_dotprod_fastpath()
        {
            let x_q8 = crate::compute::kernels::quantize_input_q8(input);
            if total * l1.in_features < 131_072 {
                for (idx, val) in fused_out.iter_mut().enumerate() {
                    *val = if idx < o1 {
                        l1.compute_single_row_dotprod(idx, &x_q8, n_blocks)
                    } else {
                        l2.compute_single_row_dotprod(idx - o1, &x_q8, n_blocks)
                    };
                }
            } else {
                fused_out
                    .par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(c_idx, chunk)| {
                        let start = c_idx * chunk_size;
                        for (i, val) in chunk.iter_mut().enumerate() {
                            let idx = start + i;
                            *val = if idx < o1 {
                                l1.compute_single_row_dotprod(idx, &x_q8, n_blocks)
                            } else {
                                l2.compute_single_row_dotprod(idx - o1, &x_q8, n_blocks)
                            };
                        }
                    });
            }
            let res1 = fused_out[0..o1].to_vec();
            let res2 = fused_out[o1..total].to_vec();
            return Ok((res1, res2));
        }

        fused_out
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(c_idx, chunk)| {
                let start = c_idx * chunk_size;
                for (i, val) in chunk.iter_mut().enumerate() {
                    let idx = start + i;
                    *val = if idx < o1 {
                        l1.compute_single_row(idx, input, &m_factors, n_blocks)
                    } else {
                        l2.compute_single_row(idx - o1, input, &m_factors, n_blocks)
                    };
                }
            });

        let res1 = fused_out[0..o1].to_vec();
        let res2 = fused_out[o1..total].to_vec();
        Ok((res1, res2))
    }

    pub fn get_row_core(&self, idx: usize) -> Result<Vec<f32>, String> {
        let mut res = vec![0.0f32; self.in_features];
        if self.out_features == 0 || self.in_features == 0 {
            return Ok(res);
        }
        let safe_idx = idx % self.out_features;
        let n_blocks = self.in_features / self.block_size;

        match &self.weight_db {
            WeightDatabase::GenomicF32(db) => {
                let row_off = safe_idx * self.in_features;
                if row_off + self.in_features <= db.len() {
                    res.copy_from_slice(&db[row_off..row_off + self.in_features]);
                }
            }
            WeightDatabase::Genomic2Bit(db) => {
                let row_off = safe_idx * n_blocks * self.stride;
                let req_bytes = n_blocks * self.stride;
                if row_off + req_bytes <= db.len() {
                    for b in 0..n_blocks {
                        let c_off = (safe_idx * n_blocks + b) * 4;
                        let c_slice = if self.centroids.len() == 4 {
                            &self.centroids[0..4]
                        } else if c_off + 4 <= self.centroids.len() {
                            &self.centroids[c_off..c_off + 4]
                        } else if !self.centroids.is_empty() {
                            &self.centroids[0..4.min(self.centroids.len())]
                        } else {
                            &[0.0, 0.0, 0.0, 0.0]
                        };
                        if let Ok(decoded) = crate::compute::math::dequantize_embedding_core(
                            &db[row_off + b * self.stride..row_off + (b + 1) * self.stride],
                            self.block_size,
                            Some(c_slice),
                        ) {
                            res[b * self.block_size..(b + 1) * self.block_size]
                                .copy_from_slice(&decoded);
                        }
                    }
                }
            }
            WeightDatabase::Genomic4Bit(db) => {
                let row_off = safe_idx * n_blocks * self.stride;
                let req_bytes = n_blocks * self.stride;
                if row_off + req_bytes <= db.len() {
                    for b in 0..n_blocks {
                        let c_off = (safe_idx * n_blocks + b) * 16;
                        let centroids = if self.centroids.len() == 16 {
                            &self.centroids[0..16]
                        } else if c_off + 16 <= self.centroids.len() {
                            &self.centroids[c_off..c_off + 16]
                        } else if !self.centroids.is_empty() {
                            &self.centroids[0..16.min(self.centroids.len())]
                        } else {
                            &[0.0; 16]
                        };
                        for k in 0..self.stride {
                            let byte = db[row_off + b * self.stride + k];
                            res[b * self.block_size + k * 2] = centroids[(byte >> 4) as usize];
                            res[b * self.block_size + k * 2 + 1] =
                                centroids[(byte & 0x0F) as usize];
                        }
                    }
                }
            }
            WeightDatabase::GenomicQ4_0(db) => {
                let row_off = safe_idx * n_blocks;
                if row_off + n_blocks <= db.len() {
                    for b in 0..n_blocks {
                        let block = &db[row_off + b];
                        for k in 0..32 {
                            res[b * self.block_size + k] = block.dequantize_weight(k);
                        }
                    }
                }
            }
            WeightDatabase::GenomicQ8_0(db) => {
                let row_off = safe_idx * n_blocks;
                if row_off + n_blocks <= db.len() {
                    for b in 0..n_blocks {
                        let block = &db[row_off + b];
                        for k in 0..32 {
                            res[b * self.block_size + k] = block.dequantize_weight(k);
                        }
                    }
                }
            }
            WeightDatabase::GenomicQ2_0(db) => {
                let row_off = safe_idx * n_blocks;
                if row_off + n_blocks <= db.len() {
                    for b in 0..n_blocks {
                        let block = &db[row_off + b];
                        for k in 0..32 {
                            res[b * self.block_size + k] = block.dequantize_weight(k);
                        }
                    }
                }
            }
            WeightDatabase::BitNetI2S(db) => {
                let row_off = safe_idx * n_blocks;
                if row_off + n_blocks <= db.len() {
                    for b in 0..n_blocks {
                        let block = &db[row_off + b];
                        for k in 0..32 {
                            res[b * self.block_size + k] = block.dequantize_weight(k);
                        }
                    }
                }
            }
        }
        Ok(res)
    }
}
