// =============================================================================
// dequantize — Reconstrucción de embeddings y bloques cuantizados
// =============================================================================
use rayon::prelude::*;

pub fn dequantize_embedding_core(
    dna_packed: &[u8],
    dims: usize,
    centroids: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    let c = centroids.unwrap_or(&[-0.68, -0.17, 0.17, 0.68]);
    let mut rec = Vec::with_capacity(dims);
    let mut dp = 0;
    let is_multi = c.len() == dims * 4;
    for &byte in dna_packed {
        for j in 0..4 {
            if dp >= dims {
                break;
            }
            let s = (3 - j) * 2;
            let bits = (byte >> s) & 0b11;
            let cent = if is_multi {
                let b = dp * 4;
                match bits {
                    0b00 => c[b],
                    0b01 => c[b + 1],
                    0b11 => c[b + 2],
                    0b10 => c[b + 3],
                    _ => 0.0,
                }
            } else {
                match bits {
                    0b00 => c[0],
                    0b01 => c[1],
                    0b11 => c[2],
                    0b10 => c[3],
                    _ => 0.0,
                }
            };
            rec.push(cent);
            dp += 1;
        }
    }
    Ok(rec)
}

pub fn dequantize_q8_0_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_blocks = in_features / 32;
    let block_size = 34;
    let mut results = vec![0.0f32; out_features * in_features];
    results
        .par_chunks_mut(in_features)
        .enumerate()
        .for_each(|(i, row)| {
            let row_offset = i * n_blocks * block_size;
            for b in 0..n_blocks {
                let offset = row_offset + b * block_size;
                if offset + 2 > data_u8.len() {
                    break;
                }
                let delta =
                    half::f16::from_le_bytes([data_u8[offset], data_u8[offset + 1]]).to_f32();
                for j in 0..32 {
                    if offset + 2 + j >= data_u8.len() {
                        break;
                    }
                    row[b * 32 + j] = (data_u8[offset + 2 + j] as i8 as f32) * delta;
                }
            }
        });
    results
}

pub fn dequantize_q4_0_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_blocks = in_features / 32;
    let block_size = 18; // 2 bytes delta f16 + 16 bytes nibbles
    let mut results = vec![0.0f32; out_features * in_features];
    results
        .par_chunks_mut(in_features)
        .enumerate()
        .for_each(|(i, row)| {
            let row_offset = i * n_blocks * block_size;
            for b in 0..n_blocks {
                let offset = row_offset + b * block_size;
                if offset + 18 > data_u8.len() {
                    break;
                }
                let delta =
                    half::f16::from_le_bytes([data_u8[offset], data_u8[offset + 1]]).to_f32();
                let qs = &data_u8[offset + 2..offset + 18];
                for j in 0..16 {
                    let byte = qs[j];
                    let v0 = (byte & 0x0F) as i8 - 8;
                    let v1 = ((byte >> 4) & 0x0F) as i8 - 8;
                    row[b * 32 + j] = (v0 as f32) * delta;
                    row[b * 32 + j + 16] = (v1 as f32) * delta;
                }
            }
        });
    results
}

pub fn dequantize_q6_k_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_blocks = in_features / 256;
    let block_size = 210; // 128 (ql) + 64 (qh) + 16 (scales) + 2 (d)
    let mut results = vec![0.0f32; out_features * in_features];
    results
        .par_chunks_mut(in_features)
        .enumerate()
        .for_each(|(i, row)| {
            let row_offset = i * n_blocks * block_size;
            for b in 0..n_blocks {
                let offset = row_offset + b * block_size;
                if offset + block_size > data_u8.len() {
                    break;
                }
                let block = &data_u8[offset..offset + block_size];
                let ql = &block[0..128];
                let qh = &block[128..192];
                let scales = &block[192..208];
                let d = half::f16::from_le_bytes([block[208], block[209]]).to_f32();

                for half in 0..2 {
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &scales[half * 8..(half + 1) * 8];
                    for l in 0..32 {
                        let is_ = l / 16;
                        let sc0 = (sc_h[is_ + 0] as i8) as f32;
                        let sc2 = (sc_h[is_ + 2] as i8) as f32;
                        let sc4 = (sc_h[is_ + 4] as i8) as f32;
                        let sc6 = (sc_h[is_ + 6] as i8) as f32;

                        let q1 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 0x03) << 4)) as i8 - 32;
                        let q2 =
                            ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32;
                        let q3 =
                            (((ql_h[l] >> 4) & 0x0F) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
                        let q4 = (((ql_h[l + 32] >> 4) & 0x0F) | (((qh_h[l] >> 6) & 0x03) << 4))
                            as i8
                            - 32;

                        let base_idx = b * 256 + half * 128 + l;
                        row[base_idx + 0] = d * sc0 * (q1 as f32);
                        row[base_idx + 32] = d * sc2 * (q2 as f32);
                        row[base_idx + 64] = d * sc4 * (q3 as f32);
                        row[base_idx + 96] = d * sc6 * (q4 as f32);
                    }
                }
            }
        });
    results
}

pub fn dequantize_q4_1_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_blocks = in_features / 32;
    let block_size = 20; // 2 bytes d f16 + 2 bytes m f16 + 16 bytes nibbles
    let mut results = vec![0.0f32; out_features * in_features];
    results
        .par_chunks_mut(in_features)
        .enumerate()
        .for_each(|(i, row)| {
            let row_offset = i * n_blocks * block_size;
            for b in 0..n_blocks {
                let offset = row_offset + b * block_size;
                if offset + block_size > data_u8.len() {
                    break;
                }
                let d = half::f16::from_le_bytes([data_u8[offset], data_u8[offset + 1]]).to_f32();
                let m =
                    half::f16::from_le_bytes([data_u8[offset + 2], data_u8[offset + 3]]).to_f32();
                let qs = &data_u8[offset + 4..offset + 20];
                for j in 0..16 {
                    let byte = qs[j];
                    let q0 = (byte & 0x0F) as f32;
                    let q1 = ((byte >> 4) & 0x0F) as f32;
                    row[b * 32 + j] = q0 * d + m;
                    row[b * 32 + j + 16] = q1 * d + m;
                }
            }
        });
    results
}

pub fn dequantize_q5_0_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_blocks = in_features / 32;
    let block_size = 22; // 2 bytes d f16 + 4 bytes qh + 16 bytes qs
    let mut results = vec![0.0f32; out_features * in_features];
    results
        .par_chunks_mut(in_features)
        .enumerate()
        .for_each(|(i, row)| {
            let row_offset = i * n_blocks * block_size;
            for b in 0..n_blocks {
                let offset = row_offset + b * block_size;
                if offset + block_size > data_u8.len() {
                    break;
                }
                let d = half::f16::from_le_bytes([data_u8[offset], data_u8[offset + 1]]).to_f32();
                let qh = u32::from_le_bytes([
                    data_u8[offset + 2],
                    data_u8[offset + 3],
                    data_u8[offset + 4],
                    data_u8[offset + 5],
                ]);
                let qs = &data_u8[offset + 6..offset + 22];
                for j in 0..16 {
                    let byte = qs[j];
                    let xh_0 = (((qh >> j) & 1) << 4) as u8;
                    let xh_1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    let x0 = ((byte & 0x0F) | xh_0) as i32 - 16;
                    let x1 = (((byte >> 4) & 0x0F) | xh_1) as i32 - 16;
                    row[b * 32 + j] = (x0 as f32) * d;
                    row[b * 32 + j + 16] = (x1 as f32) * d;
                }
            }
        });
    results
}

pub fn dequantize_q5_1_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_blocks = in_features / 32;
    let block_size = 24; // 2 bytes d f16 + 2 bytes m f16 + 4 bytes qh + 16 bytes qs
    let mut results = vec![0.0f32; out_features * in_features];
    results
        .par_chunks_mut(in_features)
        .enumerate()
        .for_each(|(i, row)| {
            let row_offset = i * n_blocks * block_size;
            for b in 0..n_blocks {
                let offset = row_offset + b * block_size;
                if offset + block_size > data_u8.len() {
                    break;
                }
                let d = half::f16::from_le_bytes([data_u8[offset], data_u8[offset + 1]]).to_f32();
                let m =
                    half::f16::from_le_bytes([data_u8[offset + 2], data_u8[offset + 3]]).to_f32();
                let qh = u32::from_le_bytes([
                    data_u8[offset + 4],
                    data_u8[offset + 5],
                    data_u8[offset + 6],
                    data_u8[offset + 7],
                ]);
                let qs = &data_u8[offset + 8..offset + 24];
                for j in 0..16 {
                    let byte = qs[j];
                    let xh_0 = (((qh >> j) & 1) << 4) as u8;
                    let xh_1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    let x0 = ((byte & 0x0F) | xh_0) as f32;
                    let x1 = (((byte >> 4) & 0x0F) | xh_1) as f32;
                    row[b * 32 + j] = x0 * d + m;
                    row[b * 32 + j + 16] = x1 * d + m;
                }
            }
        });
    results
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_q4_k_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_blocks = in_features / 256;
    let block_size = 144; // 2 (d) + 2 (dmin) + 12 (scales) + 128 (qs)
    let mut results = vec![0.0f32; out_features * in_features];
    results
        .par_chunks_mut(in_features)
        .enumerate()
        .for_each(|(i, row)| {
            let row_offset = i * n_blocks * block_size;
            for b in 0..n_blocks {
                let offset = row_offset + b * block_size;
                if offset + block_size > data_u8.len() {
                    break;
                }
                let block = &data_u8[offset..offset + block_size];
                let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
                let scales = &block[4..16];
                let qs = &block[16..144];

                for it in 0..4 {
                    let is = it * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);

                    let q = &qs[it * 32..(it + 1) * 32];
                    let base = b * 256 + it * 64;
                    for l in 0..32 {
                        row[base + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                        row[base + l + 32] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
        });
    results
}

pub fn dequantize_bf16_core(data_u8: &[u8], n_elements: usize) -> Vec<f32> {
    let count = n_elements.min(data_u8.len() / 2);
    let mut results = vec![0.0f32; n_elements];
    for i in 0..count {
        let bits = u16::from_le_bytes([data_u8[2 * i], data_u8[2 * i + 1]]);
        results[i] = f32::from_bits((bits as u32) << 16);
    }
    results
}

pub fn dequantize_tq2_0_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_elements = out_features * in_features;
    let n_blocks = n_elements / 256;
    let block_size = 66; // 64 bytes qs + 2 bytes f16 scale
    let mut results = vec![0.0f32; n_elements];

    for b in 0..n_blocks {
        let offset = b * block_size;
        if offset + block_size > data_u8.len() {
            break;
        }
        let qs = &data_u8[offset..offset + 64];
        let d = half::f16::from_le_bytes([data_u8[offset + 64], data_u8[offset + 65]]).to_f32();
        let base = b * 256;
        for j in 0..4 {
            let chunk = &qs[j * 16..(j + 1) * 16];
            for (s_idx, shift) in [0u8, 2, 4, 6].iter().enumerate() {
                let dst = base + j * 64 + s_idx * 16;
                for l in 0..16 {
                    let q = (chunk[l] >> shift) & 0b11;
                    let trit = (q as i8) - 1;
                    results[dst + l] = (trit as f32) * d;
                }
            }
        }
    }
    results
}

pub fn dequantize_i2_s_core(data_u8: &[u8], out_features: usize, in_features: usize) -> Vec<f32> {
    let n_elements = out_features * in_features;
    let packed_len = n_elements / 4;
    let scale = if data_u8.len() >= packed_len + 4 {
        f32::from_le_bytes([
            data_u8[packed_len],
            data_u8[packed_len + 1],
            data_u8[packed_len + 2],
            data_u8[packed_len + 3],
        ])
    } else {
        1.0
    };

    let mut results = vec![0.0f32; n_elements];
    let n_groups = n_elements / 128;
    for g in 0..n_groups {
        let base_b = g * 32;
        let base_w = g * 128;
        if base_b + 32 > data_u8.len() {
            break;
        }
        for k in 0..32 {
            let b = data_u8[base_b + k];
            results[base_w + k] = ((((b >> 6) & 3) as i8) - 1) as f32 * scale;
            results[base_w + k + 32] = ((((b >> 4) & 3) as i8) - 1) as f32 * scale;
            results[base_w + k + 64] = ((((b >> 2) & 3) as i8) - 1) as f32 * scale;
            results[base_w + k + 96] = (((b & 3) as i8) - 1) as f32 * scale;
        }
    }

    let rem_start = n_groups * 128;
    for idx in rem_start..n_elements {
        let byte_idx = idx / 4;
        if byte_idx >= data_u8.len() {
            break;
        }
        let shift = (3 - (idx % 4)) * 2;
        let q = (data_u8[byte_idx] >> shift) & 3;
        results[idx] = ((q as i8) - 1) as f32 * scale;
    }

    results
}

pub fn generate_default_centroids(n_blocks: usize) -> Vec<f32> {
    let mut centroids = Vec::with_capacity(n_blocks * 4);
    for _ in 0..n_blocks {
        centroids.push(-1.51);
        centroids.push(-0.45);
        centroids.push(0.45);
        centroids.push(1.51);
    }
    centroids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dequantize_q4_1_q5_0_q5_1_and_q4_k() {
        // Q4_1: d=0.5, m=1.0 -> idx 0 has low nibble 3 -> 2.5, idx 16 has high nibble 5 -> 3.5
        let mut q4_1 = [0u8; 20];
        q4_1[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q4_1[2..4].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        q4_1[4] = (5 << 4) | 3;
        let out_q4_1 = dequantize_q4_1_core(&q4_1, 1, 32);
        assert!((out_q4_1[0] - 2.5).abs() < 1e-4);
        assert!((out_q4_1[16] - 3.5).abs() < 1e-4);

        // Q5_0: d=0.25, qh bit 0 = 1 (bit0=16+3-16=3), bit 16 = 0 (5-16=-11)
        let mut q5_0 = [0u8; 22];
        q5_0[0..2].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
        q5_0[2..6].copy_from_slice(&1u32.to_le_bytes());
        q5_0[6] = (5 << 4) | 3;
        let out_q5_0 = dequantize_q5_0_core(&q5_0, 1, 32);
        assert!((out_q5_0[0] - 0.75).abs() < 1e-4);
        assert!((out_q5_0[16] - (-2.75)).abs() < 1e-4);

        // Q5_1: d=0.5, m=-1.0, qh bit 0 = 1 -> (16+3)*0.5 - 1 = 8.5; bit 16 = 0 -> 5*0.5 - 1 = 1.5
        let mut q5_1 = [0u8; 24];
        q5_1[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q5_1[2..4].copy_from_slice(&half::f16::from_f32(-1.0).to_le_bytes());
        q5_1[4..8].copy_from_slice(&1u32.to_le_bytes());
        q5_1[8] = (5 << 4) | 3;
        let out_q5_1 = dequantize_q5_1_core(&q5_1, 1, 32);
        assert!((out_q5_1[0] - 8.5).abs() < 1e-4);
        assert!((out_q5_1[16] - 1.5).abs() < 1e-4);

        // Q4_K: d=1.0, dmin=0.5, scales[0]=2, scales[4]=1 -> d1=2, min1=0.5; scales[1]=3, scales[5]=2 -> d2=3, min2=1.0
        let mut q4_k = [0u8; 144];
        q4_k[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        q4_k[2..4].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q4_k[4] = 2;
        q4_k[8] = 1;
        q4_k[5] = 3;
        q4_k[9] = 2;
        q4_k[16] = (4 << 4) | 3;
        let out_q4_k = dequantize_q4_k_core(&q4_k, 1, 256);
        assert!((out_q4_k[0] - 5.5).abs() < 1e-4); // 2 * 3 - 0.5
        assert!((out_q4_k[32] - 11.0).abs() < 1e-4); // 3 * 4 - 1.0
    }

    #[test]
    fn test_dequantize_bf16_tq2_0_and_i2_s() {
        // BF16: 1.5f32 -> 0x3FC0, -2.0f32 -> 0xC000
        let mut bf16_bytes = Vec::new();
        bf16_bytes.extend_from_slice(&0x3FC0u16.to_le_bytes());
        bf16_bytes.extend_from_slice(&0xC000u16.to_le_bytes());
        let out_bf16 = dequantize_bf16_core(&bf16_bytes, 2);
        assert!((out_bf16[0] - 1.5).abs() < 1e-6);
        assert!((out_bf16[1] - (-2.0)).abs() < 1e-6);

        // TQ2_0: 256 trits, d = 0.75. All bytes initialized to 0x55 (trit 0) except qs[0]:
        // shift 0 -> q=2 (+1 -> +0.75), shift 2 -> q=0 (-1 -> -0.75), shift 4 -> q=1 (0), shift 6 -> q=2 (+1 -> +0.75)
        let mut tq2_0 = vec![0x55u8; 66];
        tq2_0[0] = (2 << 6) | (1 << 4) | (0 << 2) | 2;
        tq2_0[64..66].copy_from_slice(&half::f16::from_f32(0.75).to_le_bytes());
        let out_tq2 = dequantize_tq2_0_core(&tq2_0, 1, 256);
        assert!((out_tq2[0] - 0.75).abs() < 1e-4);
        assert!((out_tq2[16] - (-0.75)).abs() < 1e-4);
        assert!((out_tq2[32] - 0.0).abs() < 1e-4);
        assert!((out_tq2[48] - 0.75).abs() < 1e-4);
        assert!((out_tq2[1] - 0.0).abs() < 1e-4);

        // I2_S: 128 elements (32 packed bytes + 32-byte tail with f32 scale = 0.75)
        let mut i2s = vec![0x55u8; 32 + 32];
        // byte 0 encodes w[0]=+1 (code 2), w[32]=-1 (code 0), w[64]=0 (code 1), w[96]=+1 (code 2)
        i2s[0] = (2 << 6) | (0 << 4) | (1 << 2) | 2;
        i2s[32..36].copy_from_slice(&0.75f32.to_le_bytes());
        let out_i2s = dequantize_i2_s_core(&i2s, 1, 128);
        assert!((out_i2s[0] - 0.75).abs() < 1e-6);
        assert!((out_i2s[32] - (-0.75)).abs() < 1e-6);
        assert!((out_i2s[64] - 0.0).abs() < 1e-6);
        assert!((out_i2s[96] - 0.75).abs() < 1e-6);
        assert!((out_i2s[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_dequantize_q6_k_reference() {
        // Bloque Q6_K de 256 elementos (210 bytes): ql[128], qh[64], scales[16], d: f16
        let mut q6_k = [0u8; 210];
        // d = 0.5
        q6_k[208..210].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        // half 0, l = 0 => is_ = 0: sc0=scales[0]=2, sc2=scales[2]=-3, sc4=scales[4]=4, sc6=scales[6]=1
        q6_k[192 + 0] = 2u8;
        q6_k[192 + 2] = (-3i8) as u8;
        q6_k[192 + 4] = 4u8;
        q6_k[192 + 6] = 1u8;
        // ql[0]: q1_lo = 5 (low nibble), q3_lo = 9 (high nibble)
        q6_k[0] = (9 << 4) | 5;
        // ql[32]: q2_lo = 12 (low nibble), q4_lo = 1 (high nibble)
        q6_k[32] = (1 << 4) | 12;
        // qh[0]: bits [1:0]=2 -> q1=37 (+5), bits [3:2]=1 -> q2=28 (-4), bits [5:4]=3 -> q3=57 (+25), bits [7:6]=2 -> q4=33 (+1)
        q6_k[128] = (2 << 6) | (3 << 4) | (1 << 2) | 2;

        let out = dequantize_q6_k_core(&q6_k, 1, 256);
        // idx 0:  0.5 * 2  * (37 - 32) = 5.0
        // idx 32: 0.5 * -3 * (28 - 32) = 6.0
        // idx 64: 0.5 * 4  * (57 - 32) = 50.0
        // idx 96: 0.5 * 1  * (33 - 32) = 0.5
        assert!((out[0] - 5.0).abs() < 1e-4, "q6_k[0]={}", out[0]);
        assert!((out[32] - 6.0).abs() < 1e-4, "q6_k[32]={}", out[32]);
        assert!((out[64] - 50.0).abs() < 1e-4, "q6_k[64]={}", out[64]);
        assert!((out[96] - 0.5).abs() < 1e-4, "q6_k[96]={}", out[96]);
    }
}
