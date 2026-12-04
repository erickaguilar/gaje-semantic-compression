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
}
