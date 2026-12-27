// =============================================================================
// genomic.rs — Productos punto genómicos (2-bit, 4-bit, Q4_0, Q8_0) + GEMV
// =============================================================================

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use rayon::prelude::*;

/// # Safety
/// Esta función es unsafe porque utiliza instrucciones intrínsecas SIMD, accede a
/// tablas de shuffle estáticas y realiza aritmética de punteros sin comprobación de límites.
#[inline(always)]
pub unsafe fn genomic_dot_product(
    weights: &[u8],
    input: &[f32],
    centroids: &[f32],
    stride: usize,
    n_blocks: usize,
    modulation: &[f32; 4],
) -> f32 {
    // Audit Forense: Forzamos motor escalar para aislar inestabilidad SIMD
    genomic_dot_product_scalar(weights, input, centroids, stride, n_blocks, modulation)
}

// Alias para compatibilidad con rama windows
/// # Safety
/// Ver `genomic_dot_product`.
#[inline(always)]
pub unsafe fn genomic_dot_product_neon(
    weights: &[u8],
    input: &[f32],
    centroids: &[f32],
    stride: usize,
    n_blocks: usize,
) -> f32 {
    genomic_dot_product(weights, input, centroids, stride, n_blocks, &[1.0; 4])
}

/// # Safety
/// Esta función utiliza `get_unchecked` y aritmética de punteros para maximizar
/// el rendimiento. El llamador debe garantizar que los tamaños de los slices
/// sean coherentes con `n_blocks` y `stride`.
#[inline(always)]
pub unsafe fn genomic_dot_product_scalar(
    weights: &[u8],
    input: &[f32],
    centroids: &[f32],
    stride: usize,
    n_blocks: usize,
    modulation: &[f32; 4],
) -> f32 {
    let mut sum = 0.0f32;

    for j in 0..n_blocks {
        let input_block_ptr = input.as_ptr().add(j * stride * 4);
        let weights_block_ptr = weights.as_ptr().add(j * stride);
        let centroids_ptr = centroids.as_ptr().add(j * 4);

        let c0 = *centroids_ptr.add(0) * modulation[0];
        let c1 = *centroids_ptr.add(1) * modulation[1];
        let c2 = *centroids_ptr.add(2) * modulation[2];
        let c3 = *centroids_ptr.add(3) * modulation[3];
        // Swapped mapping to align with Gray code:
        // Index 2 (0b10) maps to c3 (4th centroid).
        // Index 3 (0b11) maps to c2 (3rd centroid).
        let c_arr = [c0, c1, c3, c2];

        let mut k = 0;

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();

            while k + 4 <= stride {
                let b0 = *weights_block_ptr.add(k);
                let b1 = *weights_block_ptr.add(k + 1);
                let b2 = *weights_block_ptr.add(k + 2);
                let b3 = *weights_block_ptr.add(k + 3);

                let w_vals = [
                    c_arr[((b0 >> 6) & 0b11) as usize],
                    c_arr[((b0 >> 4) & 0b11) as usize],
                    c_arr[((b0 >> 2) & 0b11) as usize],
                    c_arr[(b0 & 0b11) as usize],
                    c_arr[((b1 >> 6) & 0b11) as usize],
                    c_arr[((b1 >> 4) & 0b11) as usize],
                    c_arr[((b1 >> 2) & 0b11) as usize],
                    c_arr[(b1 & 0b11) as usize],
                    c_arr[((b2 >> 6) & 0b11) as usize],
                    c_arr[((b2 >> 4) & 0b11) as usize],
                    c_arr[((b2 >> 2) & 0b11) as usize],
                    c_arr[(b2 & 0b11) as usize],
                    c_arr[((b3 >> 6) & 0b11) as usize],
                    c_arr[((b3 >> 4) & 0b11) as usize],
                    c_arr[((b3 >> 2) & 0b11) as usize],
                    c_arr[(b3 & 0b11) as usize],
                ];

                let vw0 = _mm256_loadu_ps(w_vals.as_ptr());
                let vw1 = _mm256_loadu_ps(w_vals.as_ptr().add(8));

                let vi0 = _mm256_loadu_ps(input_block_ptr.add(k * 4));
                let vi1 = _mm256_loadu_ps(input_block_ptr.add(k * 4 + 8));

                acc0 = _mm256_fmadd_ps(vw0, vi0, acc0);
                acc1 = _mm256_fmadd_ps(vw1, vi1, acc1);

                k += 4;
            }

            let acc = _mm256_add_ps(acc0, acc1);
            let hi = _mm256_extractf128_ps(acc, 1);
            let lo = _mm256_castps256_ps128(acc);
            let sum128 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(sum128);
            let sums = _mm_add_ps(sum128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            let result = _mm_add_ss(sums, shuf2);
            sum += _mm_cvtss_f32(result);
        }

        while k < stride {
            let byte = *weights_block_ptr.add(k);
            for b in 0..4usize {
                let shift = (3 - b) * 2;
                let bits = (byte >> shift) & 0b11;
                let weight_val = c_arr[bits as usize];
                sum += weight_val * *input_block_ptr.add(k * 4 + b);
            }
            k += 1;
        }
    }

    if sum.abs() < 1e-5 {
        sum = 0.0;
    }

    sum
}

/// # Safety
/// Implementación de 4 bits (2 pesos por byte). Soporta 16 centroides por bloque.
#[inline(always)]
pub unsafe fn genomic_dot_product_4bit(
    weights: &[u8],
    input: &[f32],
    centroids: &[f32],
    stride_4bit: usize, // stride_4bit = block_size / 2
    n_blocks: usize,
) -> f32 {
    let block_size = stride_4bit * 2;
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;

    for j in 0..n_blocks {
        let input_block_ptr = input.as_ptr().add(j * block_size);
        let weights_block_ptr = weights.as_ptr().add(j * stride_4bit);
        let centroids_ptr = centroids.as_ptr().add(j * 16);
        let c_lut: &[f32; 16] = &*(centroids_ptr as *const [f32; 16]);

        let mut k = 0;
        while k + 4 <= stride_4bit {
            let b0 = *weights_block_ptr.add(k);
            let b1 = *weights_block_ptr.add(k + 1);
            let b2 = *weights_block_ptr.add(k + 2);
            let b3 = *weights_block_ptr.add(k + 3);

            let in_ptr = input_block_ptr.add(k * 2);

            sum0 += c_lut[(b0 >> 4) as usize] * *in_ptr;
            sum1 += c_lut[(b0 & 0x0F) as usize] * *in_ptr.add(1);
            sum2 += c_lut[(b1 >> 4) as usize] * *in_ptr.add(2);
            sum3 += c_lut[(b1 & 0x0F) as usize] * *in_ptr.add(3);

            sum0 += c_lut[(b2 >> 4) as usize] * *in_ptr.add(4);
            sum1 += c_lut[(b2 & 0x0F) as usize] * *in_ptr.add(5);
            sum2 += c_lut[(b3 >> 4) as usize] * *in_ptr.add(6);
            sum3 += c_lut[(b3 & 0x0F) as usize] * *in_ptr.add(7);

            k += 4;
        }

        while k < stride_4bit {
            let byte = *weights_block_ptr.add(k);
            sum0 += c_lut[(byte >> 4) as usize] * *input_block_ptr.add(k * 2);
            sum1 += c_lut[(byte & 0x0F) as usize] * *input_block_ptr.add(k * 2 + 1);
            k += 1;
        }
    }

    let total = sum0 + sum1 + sum2 + sum3;
    if total.abs() < 1e-6 {
        0.0
    } else {
        total
    }
}

/// # Safety
/// Implementación optimizada de producto punto para formato Q4_0 (Variant B).
/// Reduce el número de multiplicaciones flotantes factorizando la escala y el mínimo por bloque.
#[inline(always)]
pub unsafe fn genomic_dot_product_q4_0(
    blocks: &[crate::io::header::Q4_0Block],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return genomic_dot_product_q4_0_avx2(blocks, input, n_blocks);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        genomic_dot_product_q4_0_neon(blocks, input, n_blocks)
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        // Fallback escalar
        let mut total_sum = 0.0f32;

        for j in 0..n_blocks {
            let block = &blocks[j];
            let scale = block.scale.to_f32();
            let min = block.min.to_f32();

            let input_offset = j * 32;
            let mut sum_q_in = 0.0f32;
            let mut sum_in = 0.0f32;

            let qs = &block.qs;

            for k in 0..16 {
                let byte = *qs.get_unchecked(k);
                let q0 = (byte & 0x0F) as f32;
                let q1 = (byte >> 4) as f32;

                let x0 = *input.get_unchecked(input_offset + k * 2);
                let x1 = *input.get_unchecked(input_offset + k * 2 + 1);

                sum_q_in += q0 * x0 + q1 * x1;
                sum_in += x0 + x1;
            }

            total_sum += sum_q_in * scale + sum_in * min;
        }

        if total_sum.abs() < 1e-6 {
            0.0
        } else {
            total_sum
        }
    }
}

/// # Safety
/// Kernel de-cuantización y producto punto AVX2 + FMA para bloques Q4_0
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn genomic_dot_product_q4_0_avx2(
    blocks: &[crate::io::header::Q4_0Block],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);

    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let scale = block.scale.to_f32();
        let min = block.min.to_f32();

        let v_scale = _mm256_set1_ps(scale);
        let v_min = _mm256_set1_ps(min);

        let input_offset = j * 32;

        // Load 16 bytes of qs (128 bits)
        let v_qs = _mm_loadu_si128(block.qs.as_ptr() as *const __m128i);

        // Unpack low and high nibbles
        let low_nibbles = _mm_and_si128(v_qs, mask_low);
        let high_nibbles = _mm_and_si128(_mm_srli_epi16(v_qs, 4), mask_low);

        // Interleave low and high nibbles
        let interleaved_lo = _mm_unpacklo_epi8(low_nibbles, high_nibbles);
        let interleaved_hi = _mm_unpackhi_epi8(low_nibbles, high_nibbles);

        // Process first 8 elements
        let q_lo_0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved_lo));
        let dequant_lo_0 = _mm256_fmadd_ps(q_lo_0, v_scale, v_min);
        let x_lo_0 = _mm256_loadu_ps(input.as_ptr().add(input_offset));
        acc = _mm256_fmadd_ps(dequant_lo_0, x_lo_0, acc);

        // Process next 8 elements
        let q_lo_1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved_lo, 8)));
        let dequant_lo_1 = _mm256_fmadd_ps(q_lo_1, v_scale, v_min);
        let x_lo_1 = _mm256_loadu_ps(input.as_ptr().add(input_offset + 8));
        acc = _mm256_fmadd_ps(dequant_lo_1, x_lo_1, acc);

        // Process next 8 elements
        let q_hi_0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved_hi));
        let dequant_hi_0 = _mm256_fmadd_ps(q_hi_0, v_scale, v_min);
        let x_hi_0 = _mm256_loadu_ps(input.as_ptr().add(input_offset + 16));
        acc = _mm256_fmadd_ps(dequant_hi_0, x_hi_0, acc);

        // Process last 8 elements
        let q_hi_1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved_hi, 8)));
        let dequant_hi_1 = _mm256_fmadd_ps(q_hi_1, v_scale, v_min);
        let x_hi_1 = _mm256_loadu_ps(input.as_ptr().add(input_offset + 24));
        acc = _mm256_fmadd_ps(dequant_hi_1, x_hi_1, acc);
    }

    // Horizontal sum of acc
    let vlow = _mm256_castps256_ps128(acc);
    let vhigh = _mm256_extractf128_ps(acc, 1);
    let v128 = _mm_add_ps(vlow, vhigh);
    let hi = _mm_movehl_ps(v128, v128);
    let sum = _mm_add_ps(v128, hi);
    let shuf = _mm_shuffle_ps(sum, sum, 1);
    let final_sum = _mm_add_ss(sum, shuf);
    let total = _mm_cvtss_f32(final_sum);

    if total.abs() < 1e-6 {
        0.0
    } else {
        total
    }
}

/// Bloque pre-cuantizado de activaciones/entrada en INT8 para kernels ARMv8.2-A `dotprod`.
#[derive(Clone, Copy, Debug)]
pub struct Q8InputBlock {
    pub scale: f32,
    pub sum: f32,
    pub qs: [i8; 32],
    pub qs_even: [i8; 16],
    pub qs_odd: [i8; 16],
}

/// Pre-cuantiza un vector de entrada FP32 en bloques de 32 elementos INT8 una sola vez por proyección,
/// pre-deinterleando índices pares/impares para eliminar `vzip` en el bucle interno Q4_0.
#[inline]
pub fn quantize_input_q8(input: &[f32]) -> Vec<Q8InputBlock> {
    input
        .chunks(32)
        .map(|chunk| {
            let mut max_abs = 0.0f32;
            let mut sum = 0.0f32;
            for &v in chunk {
                sum += v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let mut qs = [0i8; 32];
            for (k, &v) in chunk.iter().enumerate() {
                qs[k] = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
            let mut qs_even = [0i8; 16];
            let mut qs_odd = [0i8; 16];
            for k in 0..16 {
                qs_even[k] = qs[k * 2];
                qs_odd[k] = qs[k * 2 + 1];
            }
            Q8InputBlock {
                scale,
                sum,
                qs,
                qs_even,
                qs_odd,
            }
        })
        .collect()
}

/// Implementación optimizada de producto punto para formato Q8_0.
///
/// # Safety
/// `blocks` debe contener al menos `n_blocks` bloques válidos e `input` debe tener
/// al menos `n_blocks * 32` elementos `f32` contiguos.
#[inline(always)]
pub unsafe fn genomic_dot_product_q8_0(
    blocks: &[crate::io::header::Q8_0Block],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return genomic_dot_product_q8_0_avx2(blocks, input, n_blocks);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        genomic_dot_product_q8_0_neon(blocks, input, n_blocks)
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        // Fallback escalar
        let mut total_sum = 0.0f32;

        for j in 0..n_blocks {
            let block = &blocks[j];
            let scale = block.scale.to_f32();
            let input_offset = j * 32;

            let mut sum_q_in = 0.0f32;
            for k in 0..32 {
                let q = block.qs[k] as f32;
                let x = *input.get_unchecked(input_offset + k);
                sum_q_in += q * x;
            }

            total_sum += sum_q_in * scale;
        }

        if total_sum.abs() < 1e-6 {
            0.0
        } else {
            total_sum
        }
    }
}

/// # Safety
/// Kernel ARM NEON para bloques Q8_0 con 4 acumuladores independientes y escala factorizada por bloque.
#[cfg(target_arch = "aarch64")]
pub unsafe fn genomic_dot_product_q8_0_neon(
    blocks: &[crate::io::header::Q8_0Block],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    let mut total_sum = 0.0f32;

    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let scale = { block.scale }.to_f32();
        let input_offset = j * 32;
        let q_ptr = block.qs.as_ptr();
        let x_ptr = input.as_ptr().add(input_offset);

        let w_lo = vld1q_s8(q_ptr);
        let w_hi = vld1q_s8(q_ptr.add(16));

        let lo_16_0 = vmovl_s8(vget_low_s8(w_lo));
        let lo_16_1 = vmovl_s8(vget_high_s8(w_lo));
        let hi_16_0 = vmovl_s8(vget_low_s8(w_hi));
        let hi_16_1 = vmovl_s8(vget_high_s8(w_hi));

        let mut acc0 = vmulq_f32(
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_16_0))),
            vld1q_f32(x_ptr),
        );
        let mut acc1 = vmulq_f32(
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_16_0))),
            vld1q_f32(x_ptr.add(4)),
        );
        let mut acc2 = vmulq_f32(
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_16_1))),
            vld1q_f32(x_ptr.add(8)),
        );
        let mut acc3 = vmulq_f32(
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_16_1))),
            vld1q_f32(x_ptr.add(12)),
        );

        acc0 = vfmaq_f32(
            acc0,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_16_0))),
            vld1q_f32(x_ptr.add(16)),
        );
        acc1 = vfmaq_f32(
            acc1,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_16_0))),
            vld1q_f32(x_ptr.add(20)),
        );
        acc2 = vfmaq_f32(
            acc2,
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_16_1))),
            vld1q_f32(x_ptr.add(24)),
        );
        acc3 = vfmaq_f32(
            acc3,
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_16_1))),
            vld1q_f32(x_ptr.add(28)),
        );

        let sum01 = vaddq_f32(acc0, acc1);
        let sum23 = vaddq_f32(acc2, acc3);
        let block_dot = vaddvq_f32(vaddq_f32(sum01, sum23));
        total_sum += block_dot * scale;
    }

    if total_sum.abs() < 1e-6 {
        0.0
    } else {
        total_sum
    }
}

/// # Safety
/// Kernel ARMv8.2-A `dotprod` (`vdotq_s32`) para bloques Q4_0 sin `vzip` en el bucle interno
/// (usa `qs_even`/`qs_odd` pre-deinterleados de `Q8InputBlock`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn genomic_dot_product_q4_0_dotprod(
    blocks: &[crate::io::header::Q4_0Block],
    x_blocks: &[Q8InputBlock],
    n_blocks: usize,
) -> f32 {
    let mut total_sum = 0.0f32;
    let mask_low = vdupq_n_u8(0x0F);

    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let x_blk = x_blocks.get_unchecked(j);
        let w_scale = { block.scale }.to_f32();
        let w_min = { block.min }.to_f32();

        let v_qs = vld1q_u8(block.qs.as_ptr());
        let q_even = vreinterpretq_s8_u8(vandq_u8(v_qs, mask_low));
        let q_odd = vreinterpretq_s8_u8(vshrq_n_u8(v_qs, 4));

        let x_even = vld1q_s8(x_blk.qs_even.as_ptr());
        let x_odd = vld1q_s8(x_blk.qs_odd.as_ptr());

        let dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q_even, x_even), q_odd, x_odd);
        let dot_i32 = vaddvq_s32(dot);

        total_sum += (dot_i32 as f32) * (w_scale * x_blk.scale) + w_min * x_blk.sum;
    }

    if total_sum.abs() < 1e-6 {
        0.0
    } else {
        total_sum
    }
}

/// # Safety
/// Micro-kernel multi-fila (4 filas simultáneas) ARMv8.2-A `dotprod` para Q4_0 sobre `mmap` zero-copy.
/// Carga `x_even`/`x_odd` una sola vez por cada 4 filas de pesos (4x menos tráfico L1 de activaciones).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn genomic_dot_4rows_q4_0_dotprod(
    row0: &[crate::io::header::Q4_0Block],
    row1: &[crate::io::header::Q4_0Block],
    row2: &[crate::io::header::Q4_0Block],
    row3: &[crate::io::header::Q4_0Block],
    x_blocks: &[Q8InputBlock],
    n_blocks: usize,
) -> [f32; 4] {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mask_low = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);

    for j in 0..n_blocks {
        let x_blk = x_blocks.get_unchecked(j);
        let x_even = vld1q_s8(x_blk.qs_even.as_ptr());
        let x_odd = vld1q_s8(x_blk.qs_odd.as_ptr());
        let x_scale = x_blk.scale;
        let x_sum = x_blk.sum;

        let b0 = row0.get_unchecked(j);
        let b1 = row1.get_unchecked(j);
        let b2 = row2.get_unchecked(j);
        let b3 = row3.get_unchecked(j);

        let v0 = vld1q_u8(b0.qs.as_ptr());
        let v1 = vld1q_u8(b1.qs.as_ptr());
        let v2 = vld1q_u8(b2.qs.as_ptr());
        let v3 = vld1q_u8(b3.qs.as_ptr());

        let d0 = vdotq_s32(
            vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(v0, mask_low)), x_even),
            vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)),
            x_odd,
        );
        let d1 = vdotq_s32(
            vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(v1, mask_low)), x_even),
            vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)),
            x_odd,
        );
        let d2 = vdotq_s32(
            vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(v2, mask_low)), x_even),
            vreinterpretq_s8_u8(vshrq_n_u8(v2, 4)),
            x_odd,
        );
        let d3 = vdotq_s32(
            vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(v3, mask_low)), x_even),
            vreinterpretq_s8_u8(vshrq_n_u8(v3, 4)),
            x_odd,
        );

        let s0 = { b0.scale }.to_f32();
        let m0 = { b0.min }.to_f32();
        let s1 = { b1.scale }.to_f32();
        let m1 = { b1.min }.to_f32();
        let s2 = { b2.scale }.to_f32();
        let m2 = { b2.min }.to_f32();
        let s3 = { b3.scale }.to_f32();
        let m3 = { b3.min }.to_f32();

        acc0 += (vaddvq_s32(d0) as f32) * (s0 * x_scale) + m0 * x_sum;
        acc1 += (vaddvq_s32(d1) as f32) * (s1 * x_scale) + m1 * x_sum;
        acc2 += (vaddvq_s32(d2) as f32) * (s2 * x_scale) + m2 * x_sum;
        acc3 += (vaddvq_s32(d3) as f32) * (s3 * x_scale) + m3 * x_sum;
    }

    [acc0, acc1, acc2, acc3]
}

/// # Safety
/// Kernel ARMv8.2-A `dotprod` (`vdotq_s32`) para bloques Q8_0 con entrada pre-cuantizada INT8.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn genomic_dot_product_q8_0_dotprod(
    blocks: &[crate::io::header::Q8_0Block],
    x_blocks: &[Q8InputBlock],
    n_blocks: usize,
) -> f32 {
    let mut total_sum = 0.0f32;

    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let x_blk = x_blocks.get_unchecked(j);
        let w_scale = { block.scale }.to_f32();

        let w_lo = vld1q_s8(block.qs.as_ptr());
        let w_hi = vld1q_s8(block.qs.as_ptr().add(16));
        let x_lo = vld1q_s8(x_blk.qs.as_ptr());
        let x_hi = vld1q_s8(x_blk.qs.as_ptr().add(16));

        let dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, x_lo), w_hi, x_hi);
        let dot_i32 = vaddvq_s32(dot);

        total_sum += (dot_i32 as f32) * (w_scale * x_blk.scale);
    }

    if total_sum.abs() < 1e-6 {
        0.0
    } else {
        total_sum
    }
}

/// # Safety
/// Micro-kernel multi-fila (4 filas simultáneas) ARMv8.2-A `dotprod` para Q8_0 (crítico para `lm_head`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn genomic_dot_4rows_q8_0_dotprod(
    row0: &[crate::io::header::Q8_0Block],
    row1: &[crate::io::header::Q8_0Block],
    row2: &[crate::io::header::Q8_0Block],
    row3: &[crate::io::header::Q8_0Block],
    x_blocks: &[Q8InputBlock],
    n_blocks: usize,
) -> [f32; 4] {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let zero = vdupq_n_s32(0);

    for j in 0..n_blocks {
        let x_blk = x_blocks.get_unchecked(j);
        let x_lo = vld1q_s8(x_blk.qs.as_ptr());
        let x_hi = vld1q_s8(x_blk.qs.as_ptr().add(16));
        let x_scale = x_blk.scale;

        let b0 = row0.get_unchecked(j);
        let b1 = row1.get_unchecked(j);
        let b2 = row2.get_unchecked(j);
        let b3 = row3.get_unchecked(j);

        let d0 = vdotq_s32(
            vdotq_s32(zero, vld1q_s8(b0.qs.as_ptr()), x_lo),
            vld1q_s8(b0.qs.as_ptr().add(16)),
            x_hi,
        );
        let d1 = vdotq_s32(
            vdotq_s32(zero, vld1q_s8(b1.qs.as_ptr()), x_lo),
            vld1q_s8(b1.qs.as_ptr().add(16)),
            x_hi,
        );
        let d2 = vdotq_s32(
            vdotq_s32(zero, vld1q_s8(b2.qs.as_ptr()), x_lo),
            vld1q_s8(b2.qs.as_ptr().add(16)),
            x_hi,
        );
        let d3 = vdotq_s32(
            vdotq_s32(zero, vld1q_s8(b3.qs.as_ptr()), x_lo),
            vld1q_s8(b3.qs.as_ptr().add(16)),
            x_hi,
        );

        acc0 += (vaddvq_s32(d0) as f32) * ({ b0.scale }.to_f32() * x_scale);
        acc1 += (vaddvq_s32(d1) as f32) * ({ b1.scale }.to_f32() * x_scale);
        acc2 += (vaddvq_s32(d2) as f32) * ({ b2.scale }.to_f32() * x_scale);
        acc3 += (vaddvq_s32(d3) as f32) * ({ b3.scale }.to_f32() * x_scale);
    }

    [acc0, acc1, acc2, acc3]
}

/// # Safety
/// Kernel LUT ARMv8.2-A (`vqtbl1q_s8` + `vdotq_s32`) para BitNet b1.58 (`I2_S`):
/// decodifica 32 trits por bloque en paralelo vía tabla de búsqueda y acumula en INT8/INT32.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn genomic_dot_product_i2_s_lut_dotprod(
    blocks: &[crate::io::header::I2SBlock],
    x_blocks: &[Q8InputBlock],
    n_blocks: usize,
) -> f32 {
    const IDX_LO: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    const IDX_HI: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
    const SHIFTS: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
    const TRIT_LUT: [i8; 16] = [-1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

    let v_idx_lo = vld1q_u8(IDX_LO.as_ptr());
    let v_idx_hi = vld1q_u8(IDX_HI.as_ptr());
    let v_shifts = vld1q_s8(SHIFTS.as_ptr());
    let v_lut = vld1q_s8(TRIT_LUT.as_ptr());
    let v_mask3 = vdupq_n_u8(0b11);
    let zero = vdupq_n_s32(0);

    let mut total_sum = 0.0f32;
    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let x_blk = x_blocks.get_unchecked(j);

        let raw8 = vcombine_u8(vld1_u8(block.qs.as_ptr()), vdup_n_u8(0));
        let c_lo = vandq_u8(vshlq_u8(vqtbl1q_u8(raw8, v_idx_lo), v_shifts), v_mask3);
        let c_hi = vandq_u8(vshlq_u8(vqtbl1q_u8(raw8, v_idx_hi), v_shifts), v_mask3);

        let w_lo = vqtbl1q_s8(v_lut, c_lo);
        let w_hi = vqtbl1q_s8(v_lut, c_hi);

        let x_lo = vld1q_s8(x_blk.qs.as_ptr());
        let x_hi = vld1q_s8(x_blk.qs.as_ptr().add(16));

        let dot = vdotq_s32(vdotq_s32(zero, w_lo, x_lo), w_hi, x_hi);
        total_sum += (vaddvq_s32(dot) as f32) * ({ block.scale }.to_f32() * x_blk.scale);
    }

    if total_sum.abs() < 1e-6 {
        0.0
    } else {
        total_sum
    }
}

/// # Safety
/// Micro-kernel multi-fila (4 filas simultáneas) LUT NEON + `dotprod` para BitNet b1.58 (`I2_S`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn genomic_dot_4rows_i2_s_lut_dotprod(
    row0: &[crate::io::header::I2SBlock],
    row1: &[crate::io::header::I2SBlock],
    row2: &[crate::io::header::I2SBlock],
    row3: &[crate::io::header::I2SBlock],
    x_blocks: &[Q8InputBlock],
    n_blocks: usize,
) -> [f32; 4] {
    const IDX_LO: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    const IDX_HI: [u8; 16] = [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7];
    const SHIFTS: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
    const TRIT_LUT: [i8; 16] = [-1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

    let v_idx_lo = vld1q_u8(IDX_LO.as_ptr());
    let v_idx_hi = vld1q_u8(IDX_HI.as_ptr());
    let v_shifts = vld1q_s8(SHIFTS.as_ptr());
    let v_lut = vld1q_s8(TRIT_LUT.as_ptr());
    let v_mask3 = vdupq_n_u8(0b11);
    let zero = vdupq_n_s32(0);
    let zero8 = vdup_n_u8(0);

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    for j in 0..n_blocks {
        let x_blk = x_blocks.get_unchecked(j);
        let x_lo = vld1q_s8(x_blk.qs.as_ptr());
        let x_hi = vld1q_s8(x_blk.qs.as_ptr().add(16));
        let x_scale = x_blk.scale;

        let b0 = row0.get_unchecked(j);
        let b1 = row1.get_unchecked(j);
        let b2 = row2.get_unchecked(j);
        let b3 = row3.get_unchecked(j);

        let r0 = vcombine_u8(vld1_u8(b0.qs.as_ptr()), zero8);
        let r1 = vcombine_u8(vld1_u8(b1.qs.as_ptr()), zero8);
        let r2 = vcombine_u8(vld1_u8(b2.qs.as_ptr()), zero8);
        let r3 = vcombine_u8(vld1_u8(b3.qs.as_ptr()), zero8);

        let d0 = vdotq_s32(
            vdotq_s32(
                zero,
                vqtbl1q_s8(
                    v_lut,
                    vandq_u8(vshlq_u8(vqtbl1q_u8(r0, v_idx_lo), v_shifts), v_mask3),
                ),
                x_lo,
            ),
            vqtbl1q_s8(
                v_lut,
                vandq_u8(vshlq_u8(vqtbl1q_u8(r0, v_idx_hi), v_shifts), v_mask3),
            ),
            x_hi,
        );
        let d1 = vdotq_s32(
            vdotq_s32(
                zero,
                vqtbl1q_s8(
                    v_lut,
                    vandq_u8(vshlq_u8(vqtbl1q_u8(r1, v_idx_lo), v_shifts), v_mask3),
                ),
                x_lo,
            ),
            vqtbl1q_s8(
                v_lut,
                vandq_u8(vshlq_u8(vqtbl1q_u8(r1, v_idx_hi), v_shifts), v_mask3),
            ),
            x_hi,
        );
        let d2 = vdotq_s32(
            vdotq_s32(
                zero,
                vqtbl1q_s8(
                    v_lut,
                    vandq_u8(vshlq_u8(vqtbl1q_u8(r2, v_idx_lo), v_shifts), v_mask3),
                ),
                x_lo,
            ),
            vqtbl1q_s8(
                v_lut,
                vandq_u8(vshlq_u8(vqtbl1q_u8(r2, v_idx_hi), v_shifts), v_mask3),
            ),
            x_hi,
        );
        let d3 = vdotq_s32(
            vdotq_s32(
                zero,
                vqtbl1q_s8(
                    v_lut,
                    vandq_u8(vshlq_u8(vqtbl1q_u8(r3, v_idx_lo), v_shifts), v_mask3),
                ),
                x_lo,
            ),
            vqtbl1q_s8(
                v_lut,
                vandq_u8(vshlq_u8(vqtbl1q_u8(r3, v_idx_hi), v_shifts), v_mask3),
            ),
            x_hi,
        );

        acc0 += (vaddvq_s32(d0) as f32) * ({ b0.scale }.to_f32() * x_scale);
        acc1 += (vaddvq_s32(d1) as f32) * ({ b1.scale }.to_f32() * x_scale);
        acc2 += (vaddvq_s32(d2) as f32) * ({ b2.scale }.to_f32() * x_scale);
        acc3 += (vaddvq_s32(d3) as f32) * ({ b3.scale }.to_f32() * x_scale);
    }

    [acc0, acc1, acc2, acc3]
}

/// # Safety
/// Kernel de-cuantización y producto punto AVX2 + FMA para bloques Q8_0
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn genomic_dot_product_q8_0_avx2(
    blocks: &[crate::io::header::Q8_0Block],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    let mut acc = _mm256_setzero_ps();

    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let scale = block.scale.to_f32();
        let v_scale = _mm256_set1_ps(scale);
        let input_offset = j * 32;

        // Cargar 32 bytes de pesos i8 (256 bits)
        let v_qs = _mm256_loadu_si256(block.qs.as_ptr() as *const __m256i);

        // Extraer los bloques de 128 bits inferior y superior
        let lo_128 = _mm256_castsi256_si128(v_qs);
        let hi_128 = _mm256_extracti128_si256(v_qs, 1);

        // Convertir los 16 elementos inferiores (i8) a dos registros de 8 elementos i32
        let lo_lo_16 = _mm_cvtepi8_epi16(lo_128);
        let lo_hi_16 = _mm_cvtepi8_epi16(_mm_srli_si128(lo_128, 8));

        let q_0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo_lo_16));
        let q_1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo_hi_16));

        // Convertir los 16 elementos superiores (i8) a dos registros de 8 elementos i32
        let hi_lo_16 = _mm_cvtepi8_epi16(hi_128);
        let hi_hi_16 = _mm_cvtepi8_epi16(_mm_srli_si128(hi_128, 8));

        let q_2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi_lo_16));
        let q_3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi_hi_16));

        // Cargar inputs (4 registros de 8 floats)
        let x_0 = _mm256_loadu_ps(input.as_ptr().add(input_offset));
        let x_1 = _mm256_loadu_ps(input.as_ptr().add(input_offset + 8));
        let x_2 = _mm256_loadu_ps(input.as_ptr().add(input_offset + 16));
        let x_3 = _mm256_loadu_ps(input.as_ptr().add(input_offset + 24));

        // Dequantizar y FMA directamente al acumulador: dequant = q * scale
        let dq_0 = _mm256_mul_ps(q_0, v_scale);
        let dq_1 = _mm256_mul_ps(q_1, v_scale);
        let dq_2 = _mm256_mul_ps(q_2, v_scale);
        let dq_3 = _mm256_mul_ps(q_3, v_scale);

        acc = _mm256_fmadd_ps(dq_0, x_0, acc);
        acc = _mm256_fmadd_ps(dq_1, x_1, acc);
        acc = _mm256_fmadd_ps(dq_2, x_2, acc);
        acc = _mm256_fmadd_ps(dq_3, x_3, acc);
    }

    // Suma horizontal de acc
    let vlow = _mm256_castps256_ps128(acc);
    let vhigh = _mm256_extractf128_ps(acc, 1);
    let v128 = _mm_add_ps(vlow, vhigh);
    let hi = _mm_movehl_ps(v128, v128);
    let sum = _mm_add_ps(v128, hi);
    let shuf = _mm_shuffle_ps(sum, sum, 1);
    let final_sum = _mm_add_ss(sum, shuf);
    let total = _mm_cvtss_f32(final_sum);

    if total.abs() < 1e-6 {
        0.0
    } else {
        total
    }
}

/// # Safety
/// Producto punto para formato Q2_0 (Variant B): 2 bits por peso + scale/min por bloque.
/// Reduce las multiplicaciones factorizando escala y mínimo por bloque.
#[inline(always)]
pub unsafe fn genomic_dot_product_q2_0(
    blocks: &[crate::io::header::Q2_0Block],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return genomic_dot_product_q2_0_avx2(blocks, input, n_blocks);
        }
    }

    // Fallback escalar (factorizado por bloque)
    let mut total_sum = 0.0f32;

    for j in 0..n_blocks {
        let block = &blocks[j];
        let scale = block.scale.to_f32();
        let min = block.min.to_f32();

        let input_offset = j * 32;
        let mut sum_q_in = 0.0f32;
        let mut sum_in = 0.0f32;

        let qs = &block.qs;

        for k in 0..8 {
            let byte = *qs.get_unchecked(k);
            let q0 = (byte & 0b11) as f32;
            let q1 = ((byte >> 2) & 0b11) as f32;
            let q2 = ((byte >> 4) & 0b11) as f32;
            let q3 = (byte >> 6) as f32;

            let o = input_offset + k * 4;
            let x0 = *input.get_unchecked(o);
            let x1 = *input.get_unchecked(o + 1);
            let x2 = *input.get_unchecked(o + 2);
            let x3 = *input.get_unchecked(o + 3);

            sum_q_in += q0 * x0 + q1 * x1 + q2 * x2 + q3 * x3;
            sum_in += x0 + x1 + x2 + x3;
        }

        total_sum += sum_q_in * scale + sum_in * min;
    }

    if total_sum.abs() < 1e-6 {
        0.0
    } else {
        total_sum
    }
}

/// # Safety
/// Kernel AVX2 + FMA para bloques Q2_0. Cada byte empaqueta 4 códigos de 2 bits;
/// por cada desplazamiento (0,2,4,6) se extraen los 8 códigos de un campo y se
/// aplican sobre los inputs en paso 4 vía gather.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn genomic_dot_product_q2_0_avx2(
    blocks: &[crate::io::header::Q2_0Block],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask3 = _mm_set1_epi8(0b11);
    let offsets = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let scale = block.scale.to_f32();
        let min = block.min.to_f32();
        let v_scale = _mm256_set1_ps(scale);
        let v_min = _mm256_set1_ps(min);

        let input_offset = j * 32;

        let v_qs = _mm_loadu_si64(block.qs.as_ptr());

        // Desplazamiento 0: codigos para pesos 0,4,8,...,28
        let c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(v_qs, mask3)));
        let w0 = _mm256_fmadd_ps(c0, v_scale, v_min);
        let x0 = _mm256_i32gather_ps(input.as_ptr().add(input_offset), offsets, 4);
        acc = _mm256_fmadd_ps(w0, x0, acc);

        // Desplazamiento 2: pesos 1,5,9,...,29
        let c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(
            _mm_srli_epi16(v_qs, 2),
            mask3,
        )));
        let w1 = _mm256_fmadd_ps(c1, v_scale, v_min);
        let x1 = _mm256_i32gather_ps(input.as_ptr().add(input_offset + 1), offsets, 4);
        acc = _mm256_fmadd_ps(w1, x1, acc);

        // Desplazamiento 4: pesos 2,6,10,...,30
        let c2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(
            _mm_srli_epi16(v_qs, 4),
            mask3,
        )));
        let w2 = _mm256_fmadd_ps(c2, v_scale, v_min);
        let x2 = _mm256_i32gather_ps(input.as_ptr().add(input_offset + 2), offsets, 4);
        acc = _mm256_fmadd_ps(w2, x2, acc);

        // Desplazamiento 6: pesos 3,7,11,...,31
        let c3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(
            _mm_srli_epi16(v_qs, 6),
            mask3,
        )));
        let w3 = _mm256_fmadd_ps(c3, v_scale, v_min);
        let x3 = _mm256_i32gather_ps(input.as_ptr().add(input_offset + 3), offsets, 4);
        acc = _mm256_fmadd_ps(w3, x3, acc);
    }

    let vlow = _mm256_castps256_ps128(acc);
    let vhigh = _mm256_extractf128_ps(acc, 1);
    let v128 = _mm_add_ps(vlow, vhigh);
    let hi = _mm_movehl_ps(v128, v128);
    let sum = _mm_add_ps(v128, hi);
    let shuf = _mm_shuffle_ps(sum, sum, 1);
    let final_sum = _mm_add_ss(sum, shuf);
    let total = _mm_cvtss_f32(final_sum);

    if total.abs() < 1e-6 {
        0.0
    } else {
        total
    }
}

/// # Safety
/// Kernel de-cuantización y producto punto ARM NEON para bloques Q4_0
/// con escala/mínimo factorizados por bloque y 4 acumuladores independientes.
#[cfg(target_arch = "aarch64")]
pub unsafe fn genomic_dot_product_q4_0_neon(
    blocks: &[crate::io::header::Q4_0Block],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    let mut total_sum = 0.0f32;
    let mask_low = vdupq_n_u8(0x0F);

    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let scale = { block.scale }.to_f32();
        let min = { block.min }.to_f32();
        let input_offset = j * 32;
        let x_ptr = input.as_ptr().add(input_offset);

        let v_qs = vld1q_u8(block.qs.as_ptr());
        let low_nibbles = vandq_u8(v_qs, mask_low);
        let high_nibbles = vshrq_n_u8(v_qs, 4);

        let interleaved_lo = vzip1q_u8(low_nibbles, high_nibbles);
        let interleaved_hi = vzip2q_u8(low_nibbles, high_nibbles);

        let u16_lo_0 = vmovl_u8(vget_low_u8(interleaved_lo));
        let u16_lo_1 = vmovl_u8(vget_high_u8(interleaved_lo));
        let u16_hi_0 = vmovl_u8(vget_low_u8(interleaved_hi));
        let u16_hi_1 = vmovl_u8(vget_high_u8(interleaved_hi));

        let x_0 = vld1q_f32(x_ptr);
        let x_1 = vld1q_f32(x_ptr.add(4));
        let x_2 = vld1q_f32(x_ptr.add(8));
        let x_3 = vld1q_f32(x_ptr.add(12));
        let x_4 = vld1q_f32(x_ptr.add(16));
        let x_5 = vld1q_f32(x_ptr.add(20));
        let x_6 = vld1q_f32(x_ptr.add(24));
        let x_7 = vld1q_f32(x_ptr.add(28));

        let mut acc_q0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo_0))), x_0);
        let mut acc_q1 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo_0))), x_1);
        let mut acc_q2 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo_1))), x_2);
        let mut acc_q3 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo_1))), x_3);

        acc_q0 = vfmaq_f32(
            acc_q0,
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi_0))),
            x_4,
        );
        acc_q1 = vfmaq_f32(
            acc_q1,
            vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi_0))),
            x_5,
        );
        acc_q2 = vfmaq_f32(
            acc_q2,
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi_1))),
            x_6,
        );
        acc_q3 = vfmaq_f32(
            acc_q3,
            vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi_1))),
            x_7,
        );

        let sum_x0 = vaddq_f32(x_0, x_4);
        let sum_x1 = vaddq_f32(x_1, x_5);
        let sum_x2 = vaddq_f32(x_2, x_6);
        let sum_x3 = vaddq_f32(x_3, x_7);

        let sum_q = vaddvq_f32(vaddq_f32(
            vaddq_f32(acc_q0, acc_q1),
            vaddq_f32(acc_q2, acc_q3),
        ));
        let sum_in = vaddvq_f32(vaddq_f32(
            vaddq_f32(sum_x0, sum_x1),
            vaddq_f32(sum_x2, sum_x3),
        ));

        total_sum += sum_q * scale + sum_in * min;
    }

    if total_sum.abs() < 1e-6 {
        0.0
    } else {
        total_sum
    }
}

// =============================================================================
// Q4_0 GEMV — Motor de dequantización y multiplicación vectorizada
// =============================================================================

/// Dequantiza y multiplica un bloque de 32 pesos Q4_0 usando AVX2 (x86_64)
///
/// # Safety
/// Requiere que `weights` tenga al menos 16 bytes, y `input` al menos 32 floats.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn gemv_q4_0_block_avx2(
    weights_ptr: *const u8,
    scale: f32,
    min: f32,
    input_ptr: *const f32,
) -> f32 {
    // Cargar 16 bytes (32 pesos de 4 bits)
    let packed = _mm_loadu_si128(weights_ptr as *const __m128i);

    // Desempaquetar 4 bits -> 8 bits
    let mask = _mm_set1_epi8(0x0F);
    let low = _mm_and_si128(packed, mask);
    let high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);

    // Interleavar para obtener 16 bytes de pesos de 8 bits
    let interleaved = _mm_unpacklo_epi8(low, high);

    // Convertir a i16 y luego a i32 (dos registros de 8 elementos cada uno)
    let i16_low = _mm_cvtepi8_epi16(interleaved);
    let i16_high = _mm_cvtepi8_epi16(_mm_unpackhi_epi8(interleaved, interleaved));

    // Convertir a f32
    let f32_low = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i16_low));
    let f32_high = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i16_high));

    // Cargar input (32 floats = dos registros de 8 floats)
    let in_low = _mm256_loadu_ps(input_ptr);
    let in_high = _mm256_loadu_ps(input_ptr.add(8));

    // Aplicar dequantización: (q4 - 8) * scale + min
    let eight = _mm256_set1_ps(8.0);
    let scale_v = _mm256_set1_ps(scale);
    let min_v = _mm256_set1_ps(min);

    let dq_low = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(f32_low, eight), scale_v), min_v);
    let dq_high = _mm256_add_ps(
        _mm256_mul_ps(_mm256_sub_ps(f32_high, eight), scale_v),
        min_v,
    );

    // Multiplicar y acumular (FMA)
    let mul_low = _mm256_mul_ps(dq_low, in_low);
    let mul_high = _mm256_mul_ps(dq_high, in_high);

    // Sumar los dos halves
    let sum = _mm256_add_ps(mul_low, mul_high);

    // Horizontal sum de 8 floats a 1 float
    let high128 = _mm256_extractf128_ps(sum, 1);
    let low128 = _mm256_castps256_ps128(sum);
    let sum128 = _mm_add_ps(high128, low128);

    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let final_sum = _mm_add_ss(sums, shuf2);

    _mm_cvtss_f32(final_sum)
}

/// Dequantiza y multiplica un bloque de 32 pesos Q4_0 usando NEON (aarch64).
///
/// # Safety
/// `weights_ptr` debe apuntar a al menos 16 bytes válidos y `input_ptr` a al menos 32 valores `f32`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn gemv_q4_0_block_neon(
    weights_ptr: *const u8,
    scale: f32,
    min: f32,
    input_ptr: *const f32,
) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..32 {
        let byte_idx = i / 2;
        let byte = *weights_ptr.add(byte_idx);
        let q4 = if i % 2 == 0 {
            (byte & 0x0F) as f32
        } else {
            ((byte >> 4) & 0x0F) as f32
        };
        let weight = (q4 - 8.0) * scale + min;
        sum += weight * *input_ptr.add(i);
    }
    sum
}

/// Producto Matriz-Vector (GEMV) optimizado para Q4_0
///
/// # Arguments
/// * `weights` - Pesos empaquetados (2 pesos por byte)
/// * `scales` - Escalas por bloque (f16)
/// * `mins` - Mínimos por bloque (f16)
/// * `input` - Vector de entrada (f32)
/// * `output` - Vector de salida (f32)
pub fn gemv_q4_0(
    weights: &[u8],
    scales: &[u16], // f16 representado como u16
    mins: &[u16],
    input: &[f32],
    output: &mut [f32],
    _out_features: usize,
    in_features: usize,
) {
    let blocks_per_row = in_features / 32;

    // Paralelizar por fila de salida usando Rayon
    output.par_iter_mut().enumerate().for_each(|(i, out_ptr)| {
        let mut row_sum = 0.0f32;
        let row_offset = i * in_features / 2;

        for block_idx in 0..blocks_per_row {
            let w_ptr = unsafe { weights.as_ptr().add(row_offset + block_idx * 16) };
            let in_ptr = unsafe { input.as_ptr().add(block_idx * 32) };

            // Convertir f16 (u16) a f32
            let scale = half::f16::from_bits(scales[i * blocks_per_row + block_idx]).to_f32();
            let min = half::f16::from_bits(mins[i * blocks_per_row + block_idx]).to_f32();

            #[cfg(target_arch = "x86_64")]
            unsafe {
                row_sum += gemv_q4_0_block_avx2(w_ptr, scale, min, in_ptr);
            }

            #[cfg(target_arch = "aarch64")]
            unsafe {
                row_sum += gemv_q4_0_block_neon(w_ptr, scale, min, in_ptr);
            }

            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                // Fallback escalar
                for j in 0..32 {
                    let byte_idx = block_idx * 16 + j / 2;
                    let q4 = if j % 2 == 0 {
                        (weights[row_offset + byte_idx] & 0x0F) as f32
                    } else {
                        ((weights[row_offset + byte_idx] >> 4) & 0x0F) as f32
                    };
                    let weight = (q4 - 8.0) * scale + min;
                    row_sum += weight * input[block_idx * 32 + j];
                }
            }
        }
        *out_ptr = row_sum;
    });
}

/// # Safety
/// Kernel escalar multiplication-free (BitNet b1.58 I2_S): suma o resta activaciones sin
/// multiplicaciones en el bucle interno y aplica `scale` una sola vez por bloque de 32 trits.
#[inline(always)]
pub unsafe fn genomic_dot_product_i2_s_scalar(
    blocks: &[crate::io::header::I2SBlock],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    let mut total_sum = 0.0f32;
    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let scale_f16 = block.scale;
        let scale = scale_f16.to_f32();
        let input_offset = j * 32;
        let mut block_sum = 0.0f32;

        for k in 0..8 {
            let byte = *block.qs.get_unchecked(k);
            let o = input_offset + k * 4;
            for sub in 0..4 {
                let code = (byte >> (sub * 2)) & 0b11;
                let x = *input.get_unchecked(o + sub);
                match code {
                    0b10 => block_sum += x,
                    0b00 => block_sum -= x,
                    _ => {}
                }
            }
        }
        total_sum += block_sum * scale;
    }
    if total_sum.abs() < 1e-6 {
        0.0
    } else {
        total_sum
    }
}

/// # Safety
/// Kernel ARMv8 NEON multiplication-free para BitNet b1.58 (`I2_S`):
/// enmascara bit de signo IEEE-754 con XOR y máscara de actividad sin `vmulq_f32` por peso.
#[cfg(target_arch = "aarch64")]
pub unsafe fn genomic_dot_product_i2_s_neon(
    blocks: &[crate::io::header::I2SBlock],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    let shifts: [i32; 4] = [0, -2, -4, -6];
    let v_shifts = vld1q_s32(shifts.as_ptr());
    let v_one = vdupq_n_u32(1);
    let v_two = vdupq_n_u32(2);
    let v_zero = vdupq_n_u32(0);
    let v_sign = vdupq_n_u32(0x8000_0000);

    let mut total_sum = 0.0f32;
    for j in 0..n_blocks {
        let block = blocks.get_unchecked(j);
        let scale_f16 = block.scale;
        let scale = scale_f16.to_f32();
        let input_offset = j * 32;
        let mut acc = vdupq_n_f32(0.0);

        for k in 0..8 {
            let byte = *block.qs.get_unchecked(k);
            let shifted = vshlq_u32(vdupq_n_u32(byte as u32), v_shifts);
            let m_nonzero = vceqq_u32(vandq_u32(shifted, v_one), v_zero);
            let is_neg = vceqq_u32(vandq_u32(shifted, v_two), v_zero);
            let sign_flip = vandq_u32(is_neg, v_sign);

            let x_bits = vreinterpretq_u32_f32(vld1q_f32(input.as_ptr().add(input_offset + k * 4)));
            let signed = vandq_u32(veorq_u32(x_bits, sign_flip), m_nonzero);
            acc = vaddq_f32(acc, vreinterpretq_f32_u32(signed));
        }
        total_sum += vaddvq_f32(acc) * scale;
    }

    if total_sum.abs() < 1e-6 {
        0.0
    } else {
        total_sum
    }
}

/// # Safety
/// Producto punto BitNet b1.58 (`I2_S`) multiplication-free con despacho automático a NEON en ARM64.
#[inline(always)]
pub unsafe fn genomic_dot_product_i2_s(
    blocks: &[crate::io::header::I2SBlock],
    input: &[f32],
    n_blocks: usize,
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        genomic_dot_product_i2_s_neon(blocks, input, n_blocks)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        genomic_dot_product_i2_s_scalar(blocks, input, n_blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4_0_and_q8_0_kernel_parity() {
        let mut weights = vec![0.0f32; 128];
        let mut input = vec![0.0f32; 128];
        for i in 0..128 {
            weights[i] = ((i as f32 * 0.37).sin()) * 0.5;
            input[i] = ((i as f32 * 0.23).cos()) * 0.8;
        }

        let q4_blocks = crate::compute::quantize::quantize_to_q4_0(&weights);
        let q8_blocks = crate::compute::quantize::quantize_to_q8_0(&weights);

        let mut expected_q4 = 0.0f32;
        let mut expected_q8 = 0.0f32;
        for (i, &x) in input.iter().enumerate() {
            expected_q4 += q4_blocks[i / 32].dequantize_weight(i % 32) * x;
            expected_q8 += q8_blocks[i / 32].dequantize_weight(i % 32) * x;
        }

        let got_q4 = unsafe { genomic_dot_product_q4_0(&q4_blocks, &input, 4) };
        let got_q8 = unsafe { genomic_dot_product_q8_0(&q8_blocks, &input, 4) };
        assert!(
            (got_q4 - expected_q4).abs() < 1e-3,
            "Q4_0 mismatch: got={} expected={}",
            got_q4,
            expected_q4
        );
        assert!(
            (got_q8 - expected_q8).abs() < 1e-3,
            "Q8_0 mismatch: got={} expected={}",
            got_q8,
            expected_q8
        );

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let x_q8 = quantize_input_q8(&input);
            let dot_q4 = unsafe { genomic_dot_product_q4_0_dotprod(&q4_blocks, &x_q8, 4) };
            let dot_q8 = unsafe { genomic_dot_product_q8_0_dotprod(&q8_blocks, &x_q8, 4) };
            assert!(
                (dot_q4 - expected_q4).abs() < 0.05,
                "Q4_0 dotprod mismatch: got={} expected={}",
                dot_q4,
                expected_q4
            );
            assert!(
                (dot_q8 - expected_q8).abs() < 0.05,
                "Q8_0 dotprod mismatch: got={} expected={}",
                dot_q8,
                expected_q8
            );

            // Verificar paridad exacta del micro-kernel multi-fila (4 filas simultáneas)
            let q4_4 = unsafe {
                genomic_dot_4rows_q4_0_dotprod(
                    &q4_blocks, &q4_blocks, &q4_blocks, &q4_blocks, &x_q8, 4,
                )
            };
            let q8_4 = unsafe {
                genomic_dot_4rows_q8_0_dotprod(
                    &q8_blocks, &q8_blocks, &q8_blocks, &q8_blocks, &x_q8, 4,
                )
            };
            for r in 0..4 {
                assert!((q4_4[r] - dot_q4).abs() < 1e-5);
                assert!((q8_4[r] - dot_q8).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_i2_s_kernel_parity() {
        let mut weights = vec![0.0f32; 128];
        let mut input = vec![0.0f32; 128];
        for i in 0..128 {
            weights[i] = match i % 5 {
                0 => 0.9,
                1 => -0.85,
                2 => 0.01,
                3 => 0.7,
                _ => -0.75,
            };
            input[i] = ((i as f32 * 0.19).cos()) * 1.3;
        }

        let i2s_blocks = crate::compute::quantize::quantize_to_i2_s(&weights);
        let mut expected = 0.0f32;
        for (i, &x) in input.iter().enumerate() {
            expected += i2s_blocks[i / 32].dequantize_weight(i % 32) * x;
        }

        let got_dispatch = unsafe { genomic_dot_product_i2_s(&i2s_blocks, &input, 4) };
        let got_scalar = unsafe { genomic_dot_product_i2_s_scalar(&i2s_blocks, &input, 4) };
        assert!(
            (got_dispatch - expected).abs() < 1e-4,
            "I2_S dispatch mismatch: got={} expected={}",
            got_dispatch,
            expected
        );
        assert!(
            (got_scalar - expected).abs() < 1e-4,
            "I2_S scalar mismatch: got={} expected={}",
            got_scalar,
            expected
        );

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let x_q8 = quantize_input_q8(&input);
            let got_lut = unsafe { genomic_dot_product_i2_s_lut_dotprod(&i2s_blocks, &x_q8, 4) };
            let got_lut4 = unsafe {
                genomic_dot_4rows_i2_s_lut_dotprod(
                    &i2s_blocks,
                    &i2s_blocks,
                    &i2s_blocks,
                    &i2s_blocks,
                    &x_q8,
                    4,
                )
            };
            assert!(
                (got_lut - expected).abs() < 0.15,
                "I2_S LUT dotprod mismatch: got={} expected={}",
                got_lut,
                expected
            );
            for r in 0..4 {
                assert!((got_lut4[r] - got_lut).abs() < 1e-5);
            }
        }
    }
}
