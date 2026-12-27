// =============================================================================
// genomize — Genomización de f32/f16, 4-bit y cuantización toroidal
// =============================================================================
use crate::io::header::Q4_0Block;
use half::f16;
use rayon::prelude::*;
use std::cmp::Ordering;

pub fn genomize_f32_core(
    f32_data: &[f32],
    block_size: usize,
    anchor_threshold: f32,
    custom_base_c: Option<[f32; 4]>,
) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
    let n_elements = f32_data.len();
    let n_blocks = n_elements / block_size;

    let mut dna_database = Vec::with_capacity(n_elements / 4);
    let mut all_centroids = Vec::with_capacity(n_blocks * 4);

    // Si anchor_threshold > 0 y < 1.0, lo interpretamos como densidad (ej: 0.01 = 1%)
    let mut actual_threshold = anchor_threshold;
    if anchor_threshold > 0.0 && anchor_threshold < 1.0 {
        let mut abs_vals: Vec<f32> = f32_data.iter().map(|v| v.abs()).collect();
        abs_vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
        let top_idx = (n_elements as f32 * anchor_threshold) as usize;
        actual_threshold = if top_idx < n_elements {
            abs_vals[top_idx]
        } else {
            0.0
        };
    }

    let mut anchor_indices = Vec::new();
    let mut anchor_values = Vec::new();
    let _anchor_row_ptrs = [0u64; 1]; // Temporal, se ajustará después si es multidimensional

    let base_c = custom_base_c.unwrap_or([-1.510f32, -0.4528, 0.4528, 1.510]);

    for i in 0..n_blocks {
        let start = i * block_size;
        let block_f32 = &f32_data[start..start + block_size];

        let mut sum = 0.0f32;
        for &val in block_f32 {
            sum += val;
        }
        let mean = sum / block_size as f32;

        let mut var_sum = 0.0f32;
        for &val in block_f32 {
            let diff = val - mean;
            var_sum += diff * diff;
        }
        let std = (var_sum / block_size as f32).sqrt() + 1e-6;

        let t = [mean - std, mean, mean + std];
        let c = [
            mean + base_c[0] * std,
            mean + base_c[1] * std,
            mean + base_c[2] * std,
            mean + base_c[3] * std,
        ];

        for k in 0..(block_size / 4) {
            let mut byte = 0u8;
            for s in 0..4 {
                let idx = k * 4 + s;
                let val = block_f32[idx];
                let bits = if val < t[0] {
                    0b00
                } else if val < t[1] {
                    0b01
                } else if val < t[2] {
                    0b11
                } else {
                    0b10
                };

                let c_val = match bits {
                    0b00 => c[0],
                    0b01 => c[1],
                    0b11 => c[2],
                    0b10 => c[3],
                    _ => 0.0,
                };

                let residual = val - c_val;
                if anchor_threshold > 0.0 && val.abs() >= actual_threshold {
                    anchor_indices.push((start + idx) as u32);
                    anchor_values.push(half::f16::from_f32(residual));
                }
                byte = (byte << 2) | bits;
            }
            dna_database.push(byte);
        }
        for &cv in &c {
            all_centroids.push(cv);
        }
    }

    // Empaquetar en formato "GAJE"
    let mut anchors_u8 = Vec::new();
    if !anchor_indices.is_empty() {
        anchors_u8.extend_from_slice(b"GAJE");
        let count = anchor_indices.len() as u32;
        anchors_u8.extend_from_slice(&count.to_le_bytes());
        for &idx in &anchor_indices {
            anchors_u8.extend_from_slice(&idx.to_le_bytes());
        }
        for &val in &anchor_values {
            anchors_u8.extend_from_slice(&val.to_le_bytes());
        }
        // Para genomize simple, asumimos una sola fila virtual o dejamos row_ptrs para el llamador
        // NOTA: GenomicLinear::new espera row_ptrs de tamaño out_features + 1.
        // Aquí genomize_f32_core no conoce out_features directamente (solo n_elements).
        // Por ahora, pondremos [0, count] asumiendo una fila, pero lo ideal es que el llamador lo gestione.
        anchors_u8.extend_from_slice(&0u64.to_le_bytes());
        anchors_u8.extend_from_slice(&(count as u64).to_le_bytes());
    }

    (dna_database, all_centroids, anchors_u8)
}

/// # 🧬 Cuantización Toroidal (Fase Compleja)
///
/// Proyecta tensores f32 en el cuerpo ciclotómico Q(zeta_16), tratando los
/// valores como ángulos en un toroide semántico.
pub fn quantize_toroidal_core(data: &[f32], block_size: usize) -> (Vec<u8>, Vec<f32>) {
    let n_elements = data.len();
    let n_blocks = n_elements / block_size;
    let mut dna = Vec::with_capacity(n_elements / 4);
    let mut phase_centroids = Vec::with_capacity(n_blocks * 4);

    for i in 0..n_blocks {
        let block = &data[i * block_size..(i + 1) * block_size];

        // En la topología toroidal, los centroides representan los "polos" de resonancia
        // de la fase compleja. Usamos 4 polos cardinales por bloque.
        let mut sum = 0.0f32;
        for &v in block {
            sum += v;
        }
        let mean = sum / block_size as f32;

        // Determinamos la amplitud del toroide local (dispersión)
        let mut var = 0.0f32;
        for &v in block {
            var += (v - mean).powi(2);
        }
        let std = (var / block_size as f32).sqrt() + 1e-6;

        // Polos cardinales: N, S, E, W en el plano complejo semántico
        let c = [mean - std, mean + std, mean - std * 0.5, mean + std * 0.5];
        for &val in &c {
            phase_centroids.push(val);
        }

        for k in 0..(block_size / 4) {
            let mut byte = 0u8;
            for s in 0..4 {
                let val = block[k * 4 + s];
                // Mapeo a fase (2 bits)
                let bits = if val < c[0] {
                    0b00
                } else if val < c[2] {
                    0b01
                } else if val < c[3] {
                    0b11
                } else {
                    0b10
                };
                byte = (byte << 2) | bits;
            }
            dna.push(byte);
        }
    }
    (dna, phase_centroids)
}

pub fn genomize_f16_core(
    f16_data: &[f16],
    block_size: usize,
    anchor_threshold: f32,
    custom_base_c: Option<[f32; 4]>,
) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
    let n_elements = f16_data.len();
    let n_blocks = n_elements / block_size;
    let mut dna_database = Vec::with_capacity(n_elements / 4);
    let mut all_centroids = Vec::with_capacity(n_blocks * 4);

    let mut actual_threshold = anchor_threshold;
    if anchor_threshold > 0.0 && anchor_threshold < 1.0 {
        let mut abs_vals: Vec<f32> = f16_data.iter().map(|v| v.to_f32().abs()).collect();
        abs_vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
        let top_idx = (n_elements as f32 * anchor_threshold) as usize;
        actual_threshold = if top_idx < n_elements {
            abs_vals[top_idx]
        } else {
            0.0
        };
    }

    let mut anchor_indices = Vec::new();
    let mut anchor_values = Vec::new();

    let base_c = custom_base_c.unwrap_or([-1.510f32, -0.4528, 0.4528, 1.510]);
    for i in 0..n_blocks {
        let start = i * block_size;
        let block_f16 = &f16_data[start..start + block_size];
        let mut block_f32 = vec![0.0f32; block_size];
        let mut sum = 0.0f32;
        for j in 0..block_size {
            let val = block_f16[j].to_f32();
            block_f32[j] = val;
            sum += val;
        }
        let mean = sum / block_size as f32;
        let mut var_sum = 0.0f32;
        for &val in &block_f32 {
            let diff = val - mean;
            var_sum += diff * diff;
        }
        let std = (var_sum / block_size as f32).sqrt() + 1e-6;
        let t = [mean - std, mean, mean + std];
        let c = [
            mean + base_c[0] * std,
            mean + base_c[1] * std,
            mean + base_c[2] * std,
            mean + base_c[3] * std,
        ];

        for k in 0..(block_size / 4) {
            let mut byte = 0u8;
            for s in 0..4 {
                let idx = k * 4 + s;
                let val = block_f32[idx];
                let bits = if val < t[0] {
                    0b00
                } else if val < t[1] {
                    0b01
                } else if val < t[2] {
                    0b11
                } else {
                    0b10
                };

                let c_val = match bits {
                    0b00 => c[0],
                    0b01 => c[1],
                    0b11 => c[2],
                    0b10 => c[3],
                    _ => 0.0,
                };

                let residual = val - c_val;
                if anchor_threshold > 0.0 && val.abs() >= actual_threshold {
                    anchor_indices.push((start + idx) as u32);
                    anchor_values.push(half::f16::from_f32(residual));
                }
                byte = (byte << 2) | bits;
            }
            dna_database.push(byte);
        }
        for &cv in &c {
            all_centroids.push(cv);
        }
    }

    let mut anchors_u8 = Vec::new();
    if !anchor_indices.is_empty() {
        anchors_u8.extend_from_slice(b"GAJE");
        let count = anchor_indices.len() as u32;
        anchors_u8.extend_from_slice(&count.to_le_bytes());
        for &idx in &anchor_indices {
            anchors_u8.extend_from_slice(&idx.to_le_bytes());
        }
        for &val in &anchor_values {
            anchors_u8.extend_from_slice(&val.to_le_bytes());
        }
        anchors_u8.extend_from_slice(&0u64.to_le_bytes());
        anchors_u8.extend_from_slice(&(count as u64).to_le_bytes());
    }

    (dna_database, all_centroids, anchors_u8)
}

pub fn genomize_4bit_core(
    f32_data: &[f32],
    block_size: usize,
    anchor_threshold: f32,
) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
    let n_elements = f32_data.len();
    let n_blocks = n_elements / block_size;
    let mut dna_database = Vec::with_capacity(n_elements / 2);
    let mut all_centroids = Vec::with_capacity(n_blocks * 16);

    let mut actual_threshold = anchor_threshold;
    if anchor_threshold > 0.0 && anchor_threshold < 1.0 {
        let mut abs_vals: Vec<f32> = f32_data.iter().map(|v| v.abs()).collect();
        abs_vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
        let top_idx = (n_elements as f32 * anchor_threshold) as usize;
        actual_threshold = if top_idx < n_elements {
            abs_vals[top_idx]
        } else {
            0.0
        };
    }

    let mut anchor_indices = Vec::new();
    let mut anchor_values = Vec::new();

    for i in 0..n_blocks {
        let start = i * block_size;
        let block_f32 = &f32_data[start..start + block_size];

        // 16 centroides lineales para 4 bits en el rango del bloque
        let mut min_val = f32::MAX;
        let mut max_val = f32::MIN;
        for &v in block_f32 {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }

        let mut c = [0.0f32; 16];
        let step = (max_val - min_val) / 15.0;
        for j in 0..16 {
            c[j] = min_val + j as f32 * step;
            all_centroids.push(c[j]);
        }

        for k in 0..(block_size / 2) {
            let mut byte = 0u8;
            for s in 0..2 {
                let idx = k * 2 + s;
                let val = block_f32[idx];

                // Cuantización 4-bit (Centroide más cercano)
                let mut best_idx = 0;
                let mut min_dist = f32::MAX;
                for j in 0..16 {
                    let dist = (val - c[j]).abs();
                    if dist < min_dist {
                        min_dist = dist;
                        best_idx = j;
                    }
                }

                if s == 0 {
                    byte |= (best_idx as u8) << 4;
                } else {
                    byte |= best_idx as u8;
                }

                if anchor_threshold > 0.0 && val.abs() >= actual_threshold {
                    anchor_indices.push((start + idx) as u32);
                    anchor_values.push(f16::from_f32(val));
                }
            }
            dna_database.push(byte);
        }
    }

    // Empaquetar anclas en formato GAJE
    let mut anchors_buf = Vec::new();
    anchors_buf.extend_from_slice(b"GAJE");
    anchors_buf.extend_from_slice(&(anchor_indices.len() as u32).to_le_bytes());
    for &idx in &anchor_indices {
        anchors_buf.extend_from_slice(&idx.to_le_bytes());
    }
    for &val in &anchor_values {
        anchors_buf.extend_from_slice(&val.to_le_bytes());
    }
    let row_ptrs = [0u64, anchor_indices.len() as u64]; // Simplificación para exportación de 1 layer
    for &ptr in &row_ptrs {
        anchors_buf.extend_from_slice(&ptr.to_le_bytes());
    }

    (dna_database, all_centroids, anchors_buf)
}

/// Cuantiza datos en f32 a bloques `Q8_0Block` en paralelo con Rayon.
pub fn quantize_to_q8_0(f32_data: &[f32]) -> Vec<crate::io::header::Q8_0Block> {
    use rayon::prelude::*;
    let n_blocks = f32_data.len() / 32;
    (0..n_blocks)
        .into_par_iter()
        .map(|i| {
            let start = i * 32;
            let block_f32 = &f32_data[start..start + 32];

            let mut max_abs = 0.0f32;
            for &v in block_f32 {
                let abs_v = v.abs();
                if abs_v > max_abs {
                    max_abs = abs_v;
                }
            }

            let scale = max_abs / 127.0;
            let f16_scale = half::f16::from_f32(scale);
            let eff_scale = f16_scale.to_f32();
            let inv_scale = if eff_scale > 1e-7 {
                1.0 / eff_scale
            } else {
                0.0
            };

            let mut qs = [0i8; 32];
            for k in 0..32 {
                let q = if eff_scale > 1e-7 {
                    (block_f32[k] * inv_scale).round().clamp(-128.0, 127.0) as i8
                } else {
                    0
                };
                qs[k] = q;
            }

            crate::io::header::Q8_0Block {
                scale: f16_scale,
                qs,
            }
        })
        .collect()
}

/// Cuantiza bytes BF16 directamente a bloques `Q8_0Block` en paralelo con Rayon sin asignar f32 en heap.
pub fn quantize_bf16_to_q8_0(bf16_bytes: &[u8]) -> Vec<crate::io::header::Q8_0Block> {
    use rayon::prelude::*;
    let n_elements = bf16_bytes.len() / 2;
    let n_blocks = n_elements / 32;
    (0..n_blocks)
        .into_par_iter()
        .map(|i| {
            let start_byte = i * 32 * 2;
            let mut block_f32 = [0.0f32; 32];
            let mut max_abs = 0.0f32;

            for k in 0..32 {
                let b_idx = start_byte + k * 2;
                let u_val = u16::from_le_bytes([bf16_bytes[b_idx], bf16_bytes[b_idx + 1]]);
                let f_val = f32::from_bits((u_val as u32) << 16);
                block_f32[k] = f_val;
                let abs_v = f_val.abs();
                if abs_v > max_abs {
                    max_abs = abs_v;
                }
            }

            let scale = max_abs / 127.0;
            let f16_scale = half::f16::from_f32(scale);
            let eff_scale = f16_scale.to_f32();
            let inv_scale = if eff_scale > 1e-7 {
                1.0 / eff_scale
            } else {
                0.0
            };

            let mut qs = [0i8; 32];
            for k in 0..32 {
                let q = if eff_scale > 1e-7 {
                    (block_f32[k] * inv_scale).round().clamp(-128.0, 127.0) as i8
                } else {
                    0
                };
                qs[k] = q;
            }

            crate::io::header::Q8_0Block {
                scale: f16_scale,
                qs,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantize_to_q8_0_fidelity() {
        let mut original = vec![0.0f32; 64];
        for (i, v) in original.iter_mut().enumerate() {
            *v = (i as f32 - 32.0) * 0.125;
        }

        let blocks = quantize_to_q8_0(&original);
        assert_eq!(blocks.len(), 2);

        for (i, &orig_val) in original.iter().enumerate() {
            let block_idx = i / 32;
            let within_block = i % 32;
            let dequant = blocks[block_idx].dequantize_weight(within_block);
            let diff = (orig_val - dequant).abs();
            assert!(
                diff < 0.05,
                "Error en idx {}: orig={}, dequant={}, diff={}",
                i,
                orig_val,
                dequant,
                diff
            );
        }
    }

    #[test]
    fn test_quantize_bf16_to_q8_0_equivalence() {
        let mut f32_vals = vec![0.0f32; 32];
        let mut bf16_bytes = vec![0u8; 64];

        for i in 0..32 {
            let val = (i as f32 - 15.5) * 0.25;
            let f32_bits = val.to_bits();
            let bf16_bits = (f32_bits >> 16) as u16;
            let reconstructed_f32 = f32::from_bits((bf16_bits as u32) << 16);
            f32_vals[i] = reconstructed_f32;

            let b = bf16_bits.to_le_bytes();
            bf16_bytes[i * 2] = b[0];
            bf16_bytes[i * 2 + 1] = b[1];
        }

        let blocks_from_f32 = quantize_to_q8_0(&f32_vals);
        let blocks_from_bf16 = quantize_bf16_to_q8_0(&bf16_bytes);

        assert_eq!(blocks_from_f32.len(), 1);
        assert_eq!(blocks_from_bf16.len(), 1);

        assert_eq!(
            blocks_from_f32[0].scale.to_bits(),
            blocks_from_bf16[0].scale.to_bits()
        );
        assert_eq!(blocks_from_f32[0].qs, blocks_from_bf16[0].qs);
    }

    #[test]
    fn test_quantize_to_q4_0_fidelity() {
        let mut original = vec![0.0f32; 64];
        for (i, v) in original.iter_mut().enumerate() {
            *v = (i as f32 - 31.5) * 0.05;
        }

        let blocks = quantize_to_q4_0(&original);
        assert_eq!(blocks.len(), 2);

        let mut dot_orig = 0.0f32;
        let mut dot_dequant = 0.0f32;
        let mut norm_o = 0.0f32;
        let mut norm_d = 0.0f32;
        for (i, &orig_val) in original.iter().enumerate() {
            let dequant = blocks[i / 32].dequantize_weight(i % 32);
            let diff = (orig_val - dequant).abs();
            assert!(
                diff < 0.12,
                "Error Q4_0 en idx {}: orig={}, dequant={}, diff={}",
                i,
                orig_val,
                dequant,
                diff
            );
            dot_orig += orig_val * dequant;
            dot_dequant += orig_val * orig_val;
            norm_o += orig_val * orig_val;
            norm_d += dequant * dequant;
        }
        let cos_sim = dot_orig / (norm_o.sqrt() * norm_d.sqrt());
        assert!(cos_sim > 0.99, "CosSim Q4_0 demasiado bajo: {}", cos_sim);
        let _ = dot_dequant;
    }

    #[test]
    fn test_quantize_to_i2_s_ternary_fidelity() {
        use crate::io::header::I2SBlock;
        let weights: Vec<f32> = vec![
            0.9, -0.8, 0.05, 0.75, -0.95, 0.0, 0.85, -0.7, 0.1, -0.1, 0.9, -0.9, 0.02, 0.8, -0.85,
            0.0, -0.6, 0.65, 0.05, -0.75, 0.9, -0.8, 0.0, 0.7, -0.08, 0.75, -0.9, 0.88, 0.01,
            -0.65, 0.6, -0.02,
        ];
        let blocks = quantize_to_i2_s(&weights);
        assert_eq!(blocks.len(), 1);
        assert_eq!(std::mem::size_of::<I2SBlock>(), 10);

        let scale = { blocks[0].scale }.to_f32();
        assert!(scale > 0.3 && scale < 0.7, "absmean inesperado: {}", scale);
        assert_eq!(blocks[0].trit_value(0), 1);
        assert_eq!(blocks[0].trit_value(1), -1);
        assert_eq!(blocks[0].trit_value(2), 0);
        assert_eq!(blocks[0].trit_value(5), 0);

        // Verificar similitud coseno aceptable tras cuantización ternaria b1.58
        let mut dot = 0.0f32;
        let mut no = 0.0f32;
        let mut nd = 0.0f32;
        for (i, &w) in weights.iter().enumerate() {
            let d = blocks[0].dequantize_weight(i);
            dot += w * d;
            no += w * w;
            nd += d * d;
        }
        let cos = dot / (no.sqrt() * nd.sqrt());
        assert!(cos > 0.95, "CosSim I2_S demasiado bajo: {}", cos);
    }

    #[test]
    fn test_transcode_gguf_q4_0_and_q4_1_lossless() {
        use crate::compute::quantize::dequantize::{dequantize_q4_0_core, dequantize_q4_1_core};

        // 2 filas × 32 cols = 2 bloques
        let mut gguf_q4_0 = Vec::new();
        for blk in 0..2 {
            let d = f16::from_f32(if blk == 0 { 0.0625 } else { 0.125 });
            gguf_q4_0.extend_from_slice(&d.to_le_bytes());
            for j in 0..16u8 {
                let lo = (j + blk as u8) & 0x0F;
                let hi = (15 - j) & 0x0F;
                gguf_q4_0.push(lo | (hi << 4));
            }
        }
        let ref_q4_0 = dequantize_q4_0_core(&gguf_q4_0, 2, 32);
        let blocks_q4_0 = transcode_gguf_q4_0_to_blocks(&gguf_q4_0, 2, 32);
        assert_eq!(blocks_q4_0.len(), 2);
        for i in 0..64 {
            let got = blocks_q4_0[i / 32].dequantize_weight(i % 32);
            assert!(
                (got - ref_q4_0[i]).abs() < 1e-6,
                "Q4_0 mismatch en {}: ref={} got={}",
                i,
                ref_q4_0[i],
                got
            );
        }

        let mut gguf_q4_1 = Vec::new();
        for blk in 0..2 {
            let d = f16::from_f32(0.05 * (blk as f32 + 1.0));
            let m = f16::from_f32(-0.35 * (blk as f32 + 1.0));
            gguf_q4_1.extend_from_slice(&d.to_le_bytes());
            gguf_q4_1.extend_from_slice(&m.to_le_bytes());
            for j in 0..16u8 {
                let lo = (j * 3 + blk as u8) & 0x0F;
                let hi = (j * 5 + 1) & 0x0F;
                gguf_q4_1.push(lo | (hi << 4));
            }
        }
        let ref_q4_1 = dequantize_q4_1_core(&gguf_q4_1, 2, 32);
        let blocks_q4_1 = transcode_gguf_q4_1_to_blocks(&gguf_q4_1, 2, 32);
        assert_eq!(blocks_q4_1.len(), 2);
        for i in 0..64 {
            let got = blocks_q4_1[i / 32].dequantize_weight(i % 32);
            assert!(
                (got - ref_q4_1[i]).abs() < 1e-6,
                "Q4_1 mismatch en {}: ref={} got={}",
                i,
                ref_q4_1[i],
                got
            );
        }
    }
}

/// Cuantiza un slice de pesos FP32 directamente a bloques `Q4_0Block` (20 bytes por 32 pesos:
/// `scale: f16`, `min: f16`, `qs: [u8; 16]`, layout par=nibble bajo / impar=nibble alto).
/// Cuantiza contra `f16(scale)` y `f16(min)` efectivos para evitar sesgo por redondeo `f32 -> f16`.
pub fn quantize_to_q4_0(weights: &[f32]) -> Vec<Q4_0Block> {
    weights
        .par_chunks(32)
        .map(|chunk| {
            let mut min_val = f32::MAX;
            let mut max_val = f32::MIN;
            for &w in chunk {
                if w < min_val {
                    min_val = w;
                }
                if w > max_val {
                    max_val = w;
                }
            }
            if chunk.len() < 32 {
                if 0.0 < min_val {
                    min_val = 0.0;
                }
                if 0.0 > max_val {
                    max_val = 0.0;
                }
            }

            let f16_min = f16::from_f32(min_val);
            let eff_min = f16_min.to_f32();
            let range = (max_val - eff_min).max(0.0);
            let f16_scale = f16::from_f32(if range > 1e-7 { range / 15.0 } else { 0.0 });
            let eff_scale = f16_scale.to_f32();
            let inv_scale = if eff_scale > 1e-7 {
                1.0 / eff_scale
            } else {
                0.0
            };

            let mut qs = [0u8; 16];
            for k in 0..16 {
                let w0 = if k * 2 < chunk.len() {
                    chunk[k * 2]
                } else {
                    0.0
                };
                let w1 = if k * 2 + 1 < chunk.len() {
                    chunk[k * 2 + 1]
                } else {
                    0.0
                };
                let q0 = ((w0 - eff_min) * inv_scale).round().clamp(0.0, 15.0) as u8;
                let q1 = ((w1 - eff_min) * inv_scale).round().clamp(0.0, 15.0) as u8;
                qs[k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }

            Q4_0Block {
                scale: f16_scale,
                min: f16_min,
                qs,
            }
        })
        .collect()
}

/// Transcodifica bloques GGUF `Q4_0` (18 bytes: `d: f16`, `qs[16]` en layout split-half `(j, j+16)`)
/// directamente a bloques GAJE `Q4_0Block` (20 bytes: `scale = d`, `min = -8 * d`, `qs[16]` intercalado
/// `(2k, 2k+1)`) sin pasar por dequantización/recuantización (cero pérdida numérica).
pub fn transcode_gguf_q4_0_to_blocks(
    data_u8: &[u8],
    out_features: usize,
    in_features: usize,
) -> Vec<Q4_0Block> {
    let blocks_per_row = in_features / 32;
    let total_blocks = out_features * blocks_per_row;
    let src_block_bytes = 18usize;
    let mut blocks = vec![
        Q4_0Block {
            scale: f16::from_f32(0.0),
            min: f16::from_f32(0.0),
            qs: [0u8; 16],
        };
        total_blocks
    ];

    blocks
        .par_iter_mut()
        .enumerate()
        .for_each(|(blk_idx, dst)| {
            let offset = blk_idx * src_block_bytes;
            if offset + src_block_bytes > data_u8.len() {
                return;
            }
            let d = f16::from_le_bytes([data_u8[offset], data_u8[offset + 1]]);
            let min_f16 = f16::from_f32(-8.0 * d.to_f32());
            let src_qs = &data_u8[offset + 2..offset + 18];

            let mut vals = [0u8; 32];
            for j in 0..16 {
                let b = src_qs[j];
                vals[j] = b & 0x0F;
                vals[j + 16] = (b >> 4) & 0x0F;
            }
            let mut dst_qs = [0u8; 16];
            for k in 0..16 {
                dst_qs[k] = (vals[k * 2] & 0x0F) | ((vals[k * 2 + 1] & 0x0F) << 4);
            }

            *dst = Q4_0Block {
                scale: d,
                min: min_f16,
                qs: dst_qs,
            };
        });

    blocks
}

/// Transcodifica bloques GGUF `Q4_1` (20 bytes: `d: f16`, `m: f16`, `qs[16]` en layout split-half `(j, j+16)`)
/// directamente a bloques GAJE `Q4_0Block` (`scale = d`, `min = m`, `qs[16]` intercalado `(2k, 2k+1)`)
/// con preservación exacta bit-a-bit (cero doble cuantización).
pub fn transcode_gguf_q4_1_to_blocks(
    data_u8: &[u8],
    out_features: usize,
    in_features: usize,
) -> Vec<Q4_0Block> {
    let blocks_per_row = in_features / 32;
    let total_blocks = out_features * blocks_per_row;
    let src_block_bytes = 20usize;
    let mut blocks = vec![
        Q4_0Block {
            scale: f16::from_f32(0.0),
            min: f16::from_f32(0.0),
            qs: [0u8; 16],
        };
        total_blocks
    ];

    blocks
        .par_iter_mut()
        .enumerate()
        .for_each(|(blk_idx, dst)| {
            let offset = blk_idx * src_block_bytes;
            if offset + src_block_bytes > data_u8.len() {
                return;
            }
            let d = f16::from_le_bytes([data_u8[offset], data_u8[offset + 1]]);
            let m = f16::from_le_bytes([data_u8[offset + 2], data_u8[offset + 3]]);
            let src_qs = &data_u8[offset + 4..offset + 20];

            let mut vals = [0u8; 32];
            for j in 0..16 {
                let b = src_qs[j];
                vals[j] = b & 0x0F;
                vals[j + 16] = (b >> 4) & 0x0F;
            }
            let mut dst_qs = [0u8; 16];
            for k in 0..16 {
                dst_qs[k] = (vals[k * 2] & 0x0F) | ((vals[k * 2 + 1] & 0x0F) << 4);
            }

            *dst = Q4_0Block {
                scale: d,
                min: m,
                qs: dst_qs,
            };
        });

    blocks
}

/// Preserva exactamente pesos ternarios nativos (`{-s, 0, +s}`, provenientes de GGUF `I2_S` o `TQ2_0`)
/// en bloques `I2SBlock` sin distorsionar la escala por la fracción de ceros del bloque.
pub fn transcode_ternary_f32_to_i2_s(weights: &[f32]) -> Vec<crate::io::header::I2SBlock> {
    use crate::io::header::I2SBlock;
    weights
        .par_chunks(32)
        .map(|chunk| {
            let max_abs = chunk.iter().map(|w| w.abs()).fold(0.0f32, f32::max);
            if max_abs < 1e-7 {
                return I2SBlock {
                    scale: f16::from_f32(0.0),
                    qs: [0b01_01_01_01; 8],
                };
            }
            let thresh = 0.5 * max_abs;
            let mut block = I2SBlock {
                scale: f16::from_f32(max_abs),
                qs: [0b01_01_01_01; 8],
            };
            for (idx, &w) in chunk.iter().enumerate() {
                let trit = if w > thresh {
                    1i8
                } else if w < -thresh {
                    -1i8
                } else {
                    0i8
                };
                block.set_trit(idx, trit);
            }
            block
        })
        .collect()
}

/// Cuantiza un slice de pesos FP32 al formato ternario BitNet b1.58 (`I2SBlock`, 10 bytes por 32 pesos):
/// usa absmean `γ = mean(|W|)` por bloque y redondeo ternario a `{-1, 0, +1}`.
pub fn quantize_to_i2_s(weights: &[f32]) -> Vec<crate::io::header::I2SBlock> {
    use crate::io::header::I2SBlock;
    weights
        .par_chunks(32)
        .map(|chunk| {
            let n = chunk.len().max(1) as f32;
            let absmean: f32 = chunk.iter().map(|w| w.abs()).sum::<f32>() / n;
            if absmean < 1e-7 {
                return I2SBlock {
                    scale: f16::from_f32(0.0),
                    qs: [0b01_01_01_01; 8],
                };
            }
            let inv_gamma = 1.0 / absmean;
            let mut block = I2SBlock {
                scale: f16::from_f32(absmean),
                qs: [0b01_01_01_01; 8],
            };
            for (idx, &w) in chunk.iter().enumerate() {
                let trit = (w * inv_gamma).round().clamp(-1.0, 1.0) as i8;
                block.set_trit(idx, trit);
            }
            block
        })
        .collect()
}
