// =============================================================================
// tensors — lectura y genomización de tensores (F32/F16/Q8_0) + unpermute
// =============================================================================
use super::GGUFLoader;
use crate::io::gguf::GGMLType;
use crate::nn::linear::GenomicLinear;

impl GGUFLoader {
    pub(crate) fn load_f32_tensor_optional(&self, name: &str) -> Option<Vec<f32>> {
        if !self.reader.tensors.contains_key(name) {
            return None;
        }
        self.load_f32_tensor(name).ok()
    }

    pub(crate) fn load_f32_tensor(&self, name: &str) -> std::io::Result<Vec<f32>> {
        let data = self.reader.get_tensor_data(name)?;
        let info = self.reader.tensors.get(name).unwrap();
        match info.tensor_type {
            GGMLType::F32 => {
                let count = data.len() / 4;
                let mut res = vec![0.0f32; count];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        res.as_mut_ptr() as *mut u8,
                        data.len(),
                    );
                }
                Ok(res)
            }
            GGMLType::F16 => {
                let count = data.len() / 2;
                let mut res = vec![0.0f32; count];
                let f16_ptr = data.as_ptr() as *const half::f16;
                for i in 0..count {
                    unsafe {
                        res[i] = (*f16_ptr.add(i)).to_f32();
                    }
                }
                Ok(res)
            }
            GGMLType::BF16 => Ok(crate::compute::math::dequantize_bf16_core(
                data,
                data.len() / 2,
            )),
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Tensor {} must be F32, F16 or BF16", name),
            )),
        }
    }

    /// Evalúa la fidelidad de reconstrucción (`RMSE`, `CosSim`) entre el tensor origen GGUF y el
    /// `GenomicLinear` resultante muestreando hasta `max_sample_rows` filas equidistantes.
    pub fn evaluate_tensor_fidelity(
        &self,
        name: &str,
        linear: &GenomicLinear,
        unpermute: bool,
        n_head: usize,
        head_dim: usize,
        max_sample_rows: usize,
    ) -> std::io::Result<(String, f32, f32)> {
        let data = self.reader.get_tensor_data(name)?;
        let info = self.reader.tensors.get(name).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Tensor '{}' no encontrado", name),
            )
        })?;
        let out_features = info.shape[info.n_dims as usize - 1] as usize;
        let in_features = info.shape[0] as usize;
        let src_type = format!("{:?}", info.tensor_type);

        let mut ref_f32: Vec<f32> = match info.tensor_type {
            GGMLType::F32 => data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            GGMLType::F16 => data
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            GGMLType::Q8_0 => {
                crate::compute::math::dequantize_q8_0_core(data, out_features, in_features)
            }
            GGMLType::Q4_0 => {
                crate::compute::math::dequantize_q4_0_core(data, out_features, in_features)
            }
            GGMLType::Q4_1 => {
                crate::compute::math::dequantize_q4_1_core(data, out_features, in_features)
            }
            GGMLType::Q5_0 => {
                crate::compute::math::dequantize_q5_0_core(data, out_features, in_features)
            }
            GGMLType::Q5_1 => {
                crate::compute::math::dequantize_q5_1_core(data, out_features, in_features)
            }
            GGMLType::Q4_K => {
                crate::compute::math::dequantize_q4_k_core(data, out_features, in_features)
            }
            GGMLType::Q6_K => {
                crate::compute::math::dequantize_q6_k_core(data, out_features, in_features)
            }
            GGMLType::BF16 => {
                crate::compute::math::dequantize_bf16_core(data, out_features * in_features)
            }
            GGMLType::TQ2_0 => {
                crate::compute::math::dequantize_tq2_0_core(data, out_features, in_features)
            }
            GGMLType::I2_S => {
                crate::compute::math::dequantize_i2_s_core(data, out_features, in_features)
            }
            _ => return Ok((src_type, 0.0, 1.0)),
        };

        if unpermute && n_head > 0 && head_dim > 0 {
            unpermute_f32(&mut ref_f32, n_head, head_dim, out_features, in_features);
        }

        let step = (out_features / max_sample_rows.max(1)).max(1);
        let mut sq_err = 0.0f64;
        let mut dot = 0.0f64;
        let mut norm_ref = 0.0f64;
        let mut norm_got = 0.0f64;
        let mut count = 0usize;

        let mut r = 0usize;
        while r < out_features {
            if let Ok(got_row) = linear.get_row_core(r) {
                let ref_row = &ref_f32[r * in_features..(r + 1) * in_features];
                for (&a, &b) in ref_row.iter().zip(got_row.iter()) {
                    let af = a as f64;
                    let bf = b as f64;
                    let d = af - bf;
                    sq_err += d * d;
                    dot += af * bf;
                    norm_ref += af * af;
                    norm_got += bf * bf;
                    count += 1;
                }
            }
            r += step;
        }

        let rmse = if count > 0 {
            (sq_err / count as f64).sqrt() as f32
        } else {
            0.0
        };
        let denom = norm_ref.sqrt() * norm_got.sqrt();
        let cos_sim = if denom > 1e-12 {
            (dot / denom) as f32
        } else {
            1.0
        };
        Ok((src_type, rmse, cos_sim))
    }

    pub(crate) fn genomize_tensor(
        &self,
        name: &str,
        block_size: usize,
        anchor_threshold: f32,
        unpermute: bool,
        n_head: usize,
        head_dim: usize,
        bias: Option<Vec<f32>>,
        bit_depth: usize,
    ) -> std::io::Result<GenomicLinear> {
        let data = self.reader.get_tensor_data(name)?;
        let info = self.reader.tensors.get(name).unwrap();
        let out_features = info.shape[info.n_dims as usize - 1] as usize;
        let in_features = info.shape[0] as usize;
        let mut bias_vec = bias.unwrap_or_default();
        if unpermute && n_head > 0 && head_dim > 0 && bias_vec.len() == out_features {
            unpermute_bias(&mut bias_vec, head_dim, out_features);
        }

        // Ruta directa sin doble cuantización (zero-loss) para tensores Q4_0 / Q4_1 / Q8_0
        if bit_depth == 4
            && anchor_threshold <= 0.0
            && in_features % 32 == 0
            && matches!(info.tensor_type, GGMLType::Q4_0 | GGMLType::Q4_1)
        {
            let src_block_bytes = match info.tensor_type {
                GGMLType::Q4_0 => 18usize,
                GGMLType::Q4_1 => 20usize,
                _ => unreachable!(),
            };
            let expected_len = out_features * (in_features / 32) * src_block_bytes;
            if data.len() < expected_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "Tensor '{}' ({:?}) truncado: {} bytes recibidos, {} esperados",
                        name,
                        info.tensor_type,
                        data.len(),
                        expected_len
                    ),
                ));
            }
            let mut blocks = match info.tensor_type {
                GGMLType::Q4_0 => crate::compute::quantize::transcode_gguf_q4_0_to_blocks(
                    data,
                    out_features,
                    in_features,
                ),
                GGMLType::Q4_1 => crate::compute::quantize::transcode_gguf_q4_1_to_blocks(
                    data,
                    out_features,
                    in_features,
                ),
                _ => unreachable!(),
            };
            if unpermute && n_head > 0 && head_dim > 0 {
                unpermute_rows_blocks(&mut blocks, head_dim, out_features, in_features / 32);
            }
            let ptr = blocks.as_ptr() as *const u8;
            let len = blocks.len() * std::mem::size_of::<crate::io::header::Q4_0Block>();
            let dna_bytes = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
            return Ok(GenomicLinear::new(
                dna_bytes,
                Vec::new(),
                Vec::new(),
                out_features,
                in_features,
                block_size,
                Vec::new(),
                1e-6,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                bias_vec,
                bit_depth as u8,
            ));
        }

        if bit_depth == 8 && info.tensor_type == GGMLType::Q8_0 && in_features % 32 == 0 {
            let block_bytes = std::mem::size_of::<crate::io::header::Q8_0Block>();
            let expected_len = out_features * (in_features / 32) * block_bytes;
            if data.len() == expected_len {
                let dna_bytes = if !unpermute || n_head == 0 || head_dim == 0 {
                    data.to_vec()
                } else {
                    let count = data.len() / block_bytes;
                    let mut blocks = vec![
                        crate::io::header::Q8_0Block {
                            scale: half::f16::from_f32(0.0),
                            qs: [0i8; 32],
                        };
                        count
                    ];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            blocks.as_mut_ptr() as *mut u8,
                            data.len(),
                        );
                    }
                    unpermute_rows_blocks(&mut blocks, head_dim, out_features, in_features / 32);
                    let ptr = blocks.as_ptr() as *const u8;
                    unsafe { std::slice::from_raw_parts(ptr, expected_len).to_vec() }
                };
                return Ok(GenomicLinear::new(
                    dna_bytes,
                    Vec::new(),
                    Vec::new(),
                    out_features,
                    in_features,
                    block_size,
                    Vec::new(),
                    1e-6,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    bias_vec,
                    bit_depth as u8,
                ));
            }
        }

        let mut f32_data: Vec<f32> = match info.tensor_type {
            GGMLType::F32 => data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            GGMLType::F16 => {
                let count = data.len() / 2;
                let mut res = vec![0.0f32; count];
                let ptr = data.as_ptr() as *const half::f16;
                for i in 0..count {
                    unsafe {
                        res[i] = (*ptr.add(i)).to_f32();
                    }
                }
                res
            }
            GGMLType::Q8_0 => {
                crate::compute::math::dequantize_q8_0_core(data, out_features, in_features)
            }
            GGMLType::Q4_0 => {
                crate::compute::math::dequantize_q4_0_core(data, out_features, in_features)
            }
            GGMLType::Q4_1 => {
                crate::compute::math::dequantize_q4_1_core(data, out_features, in_features)
            }
            GGMLType::Q5_0 => {
                crate::compute::math::dequantize_q5_0_core(data, out_features, in_features)
            }
            GGMLType::Q5_1 => {
                crate::compute::math::dequantize_q5_1_core(data, out_features, in_features)
            }
            GGMLType::Q4_K => {
                crate::compute::math::dequantize_q4_k_core(data, out_features, in_features)
            }
            GGMLType::Q6_K => {
                crate::compute::math::dequantize_q6_k_core(data, out_features, in_features)
            }
            GGMLType::BF16 => {
                crate::compute::math::dequantize_bf16_core(data, out_features * in_features)
            }
            GGMLType::TQ2_0 => {
                crate::compute::math::dequantize_tq2_0_core(data, out_features, in_features)
            }
            GGMLType::I2_S => {
                crate::compute::math::dequantize_i2_s_core(data, out_features, in_features)
            }
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Unsupported tensor type: {:?}", info.tensor_type),
                ))
            }
        };

        if unpermute && n_head > 0 && head_dim > 0 {
            unpermute_f32(&mut f32_data, n_head, head_dim, out_features, in_features);
        }

        let (dna, centroids, anchors_u8) = match bit_depth {
            8 => {
                let blocks = crate::compute::quantize::quantize_to_q8_0(&f32_data);
                let ptr = blocks.as_ptr() as *const u8;
                let len = blocks.len() * std::mem::size_of::<crate::io::header::Q8_0Block>();
                let dna_bytes = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
                (dna_bytes, Vec::new(), Vec::new())
            }
            4 => {
                if anchor_threshold <= 0.0 {
                    let blocks = crate::compute::quantize::quantize_to_q4_0(&f32_data);
                    let ptr = blocks.as_ptr() as *const u8;
                    let len = blocks.len() * std::mem::size_of::<crate::io::header::Q4_0Block>();
                    let dna_bytes = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
                    (dna_bytes, Vec::new(), Vec::new())
                } else {
                    crate::compute::math::genomize_4bit_core(
                        &f32_data,
                        block_size,
                        anchor_threshold,
                    )
                }
            }
            2 => crate::compute::math::genomize_f32_core(
                &f32_data,
                block_size,
                anchor_threshold,
                None,
            ),
            1 => {
                let blocks = if matches!(info.tensor_type, GGMLType::I2_S | GGMLType::TQ2_0) {
                    crate::compute::quantize::transcode_ternary_f32_to_i2_s(&f32_data)
                } else {
                    crate::compute::quantize::quantize_to_i2_s(&f32_data)
                };
                let ptr = blocks.as_ptr() as *const u8;
                let len = blocks.len() * std::mem::size_of::<crate::io::header::I2SBlock>();
                let dna_bytes = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
                (dna_bytes, Vec::new(), Vec::new())
            }
            unsupported => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "bit_depth {} no soportado para tensor '{}'",
                        unsupported, name
                    ),
                ));
            }
        };

        Ok(GenomicLinear::new(
            dna,
            anchors_u8,
            centroids,
            out_features,
            in_features,
            block_size,
            Vec::new(),
            1e-6,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            bias_vec,
            bit_depth as u8,
        ))
    }
}

fn unpermute_rows_blocks<T: Copy>(
    blocks: &mut [T],
    head_dim: usize,
    out_features: usize,
    blocks_per_row: usize,
) {
    let mut scratch = blocks.to_vec();
    for i in 0..out_features {
        let h = i / head_dim;
        let j = i % head_dim;
        let new_j = if j < head_dim / 2 {
            2 * j
        } else {
            2 * (j - head_dim / 2) + 1
        };
        let interleaved_i = h * head_dim + new_j;
        let dst_start = i * blocks_per_row;
        let src_start = interleaved_i * blocks_per_row;
        scratch[dst_start..dst_start + blocks_per_row]
            .copy_from_slice(&blocks[src_start..src_start + blocks_per_row]);
    }
    blocks.copy_from_slice(&scratch);
}

fn unpermute_bias(bias: &mut [f32], head_dim: usize, out_features: usize) {
    let mut scratch = vec![0.0f32; out_features];
    for i in 0..out_features {
        let h = i / head_dim;
        let j = i % head_dim;
        let new_j = if j < head_dim / 2 {
            2 * j
        } else {
            2 * (j - head_dim / 2) + 1
        };
        let interleaved_i = h * head_dim + new_j;
        scratch[i] = bias[interleaved_i];
    }
    bias.copy_from_slice(&scratch);
}

fn unpermute_f32(
    data: &mut [f32],
    _n_head: usize,
    head_dim: usize,
    out_features: usize,
    in_features: usize,
) {
    let mut scratch = vec![0.0f32; out_features * in_features];
    for i in 0..out_features {
        let h = i / head_dim;
        let j = i % head_dim;
        let new_j = if j < head_dim / 2 {
            2 * j
        } else {
            2 * (j - head_dim / 2) + 1
        };
        let interleaved_i = h * head_dim + new_j;
        for k in 0..in_features {
            scratch[i * in_features + k] = data[interleaved_i * in_features + k];
        }
    }
    data.copy_from_slice(&scratch);
}
