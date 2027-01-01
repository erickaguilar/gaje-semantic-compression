// =============================================================================
// birth — Protocolo de Nacimiento Multi-Perfil para Organismos `.gaje` (Born v2)
// =============================================================================
//
// Soporta 4 perfiles arquitectónicos:
// - `AsymLaser` (Propuesta B): Atención Q4_0 + FFN Q2_0 + GQA + QK-Norm + init 1/√(2L)
// - `BitNetBorn` (Propuesta A): Cuerpo I2_S ternario + SubLN + QK-Norm + ReLU² + GQA
// - `Q4Modern` (Propuesta C): Cuerpo Q4_0 uniforme + GQA + QK-Norm + SwiGLU + init 1/√(2L)
// - `LegacyQ2`: Perfil original Q2_0 homogéneo preservado por retrocompatibilidad
// =============================================================================
use crate::io::header::{I2SBlock, Q2_0Block, Q4_0Block};
use crate::nn::attention::GenomicAttention;
use crate::nn::block::RustGenomicBlock;
use crate::nn::linear::database::WeightDatabase;
use crate::nn::linear::GenomicLinear;
use crate::nn::llm::GenomicLLM;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::sync::Arc;

/// Perfil arquitectónico para nacimiento de organismos `.gaje`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BornArchProfile {
    /// Propuesta B: Atención protegida en Q4_0 + FFN comprimido en Q2_0 + GQA + QK-Norm
    AsymLaser,
    /// Propuesta A: BitNet b1.58 nativo en I2_S ternario + SubLN + QK-Norm + ReLU² + GQA
    BitNetBorn,
    /// Propuesta C: Q4_0 moderno uniforme + GQA + QK-Norm + SwiGLU
    Q4Modern,
    /// Perfil heredado Q2_0 uniforme
    LegacyQ2,
}

impl BornArchProfile {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "asym-laser" | "asym_laser" | "asym" | "b" | "propuesta-b" => Some(Self::AsymLaser),
            "bitnet-born" | "bitnet_born" | "bitnet" | "i2_s" | "a" | "propuesta-a" => {
                Some(Self::BitNetBorn)
            }
            "q4-modern" | "q4_modern" | "q4" | "c" | "propuesta-c" => Some(Self::Q4Modern),
            "legacy-q2" | "legacy_q2" | "legacy" | "q2" => Some(Self::LegacyQ2),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AsymLaser => "asym-laser",
            Self::BitNetBorn => "bitnet-born",
            Self::Q4Modern => "q4-modern",
            Self::LegacyQ2 => "legacy-q2",
        }
    }

    pub fn default_ffn_act(&self) -> &'static str {
        match self {
            Self::BitNetBorn => "relu2",
            Self::AsymLaser | Self::Q4Modern | Self::LegacyQ2 => "silu",
        }
    }

    /// Código `quant_format` de cabecera `FlatHeaderV2` representativo del perfil
    /// (cada tensor serializa su propio `bit_depth` en `FlatTensorEntry`).
    pub fn header_quant_format(&self) -> u32 {
        match self {
            Self::AsymLaser | Self::Q4Modern => 1, // Q4_0
            Self::BitNetBorn => 4,                 // I2_S
            Self::LegacyQ2 => 3,                   // Q2_0
        }
    }
}

/// Configuración heredada de nacimiento (retrocompatible con tests existentes)
#[derive(Debug, Clone)]
pub struct BornConfig {
    pub name: String,
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub intermediate_dim: usize,
    pub eps: f32,
    pub k_wta_ratio: f32,
}

impl Default for BornConfig {
    fn default() -> Self {
        Self {
            name: "max".to_string(),
            vocab_size: 4000,
            dim: 256,
            n_layers: 8,
            n_heads: 4,
            intermediate_dim: 768,
            eps: 1e-6,
            k_wta_ratio: 0.15,
        }
    }
}

/// Especificación moderna completa para nacimiento multi-perfil (Born v2)
#[derive(Debug, Clone)]
pub struct BornSpec {
    pub name: String,
    pub profile: BornArchProfile,
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_heads_kv: usize,
    pub intermediate_dim: usize,
    pub ffn_act: String,
    pub rope_base: f32,
    pub qk_norm: bool,
    pub tie_embeddings: bool,
    pub eps: f32,
    pub k_wta_ratio: f32,
    pub seed: u64,
}

impl Default for BornSpec {
    fn default() -> Self {
        Self {
            name: "gaje_asym_512".to_string(),
            profile: BornArchProfile::AsymLaser,
            vocab_size: 5504,
            dim: 512,
            n_layers: 12,
            n_heads: 8,
            n_heads_kv: 2,
            intermediate_dim: 1344,
            ffn_act: "silu".to_string(),
            rope_base: 100000.0,
            qk_norm: true,
            tie_embeddings: false,
            eps: 1e-6,
            k_wta_ratio: 0.0,
            seed: 42,
        }
    }
}

impl From<BornConfig> for BornSpec {
    fn from(c: BornConfig) -> Self {
        Self {
            name: c.name,
            profile: BornArchProfile::LegacyQ2,
            vocab_size: c.vocab_size,
            dim: c.dim,
            n_layers: c.n_layers,
            n_heads: c.n_heads,
            n_heads_kv: c.n_heads,
            intermediate_dim: c.intermediate_dim,
            ffn_act: "silu".to_string(),
            rope_base: 10000.0,
            qk_norm: false,
            tie_embeddings: false,
            eps: c.eps,
            k_wta_ratio: c.k_wta_ratio,
            seed: 42,
        }
    }
}

fn empty_linear_shell(
    weight_db: WeightDatabase,
    out_features: usize,
    in_features: usize,
    block_size: usize,
) -> GenomicLinear {
    GenomicLinear {
        weight_db,
        epi_strands: Arc::new(Vec::new()),
        tri_strands: Arc::new(Vec::new()),
        epi_cols: Arc::new(Vec::new()),
        tri_cols: Arc::new(Vec::new()),
        anchor_indices: Arc::new(Vec::new()),
        anchor_values: Arc::new(Vec::new()),
        anchor_row_ptrs: Arc::new(Vec::new()),
        centroids: Vec::new().into(),
        epigenetic_centroids: Vec::new(),
        triplet_centroids: Vec::new(),
        out_features,
        in_features,
        block_size,
        rmsnorm_weight: vec![1.0; in_features],
        eps: 1e-6,
        bias: Vec::new(),
        stride: 0,
    }
}

/// Muestrea pesos con distribución Normal Truncada `N(0, std_dev^2)` acotada a `±2*std_dev`
/// (Box-Muller determinista). Evita outliers de 3σ dentro de bloques cuantizados de 32 pesos
/// (Q4_0 / Q2_0 / I2_S), maximizando el rango dinámico efectivo desde el paso 0.
fn sample_truncated_normal(
    total: usize,
    std_dev: f32,
    rng: &mut StdRng,
) -> Vec<f32> {
    let mut weights = Vec::with_capacity(total);
    let max_val = 2.0 * std_dev;
    while weights.len() < total {
        let u1: f32 = rng.gen_range(1e-7f32..1.0f32);
        let u2: f32 = rng.gen_range(0.0f32..1.0f32);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        let z0 = (r * theta.cos() * std_dev).clamp(-max_val, max_val);
        weights.push(z0);
        if weights.len() < total {
            let z1 = (r * theta.sin() * std_dev).clamp(-max_val, max_val);
            weights.push(z1);
        }
    }
    weights
}

/// Genera un vector de pesos continuos con inicialización Normal Truncada escalada:
/// `std_dev = (1 / sqrt(in_features)) * residual_scale` (acotada a ±2σ).
fn sample_scaled_weights(
    out_features: usize,
    in_features: usize,
    residual_scale: f32,
    rng: &mut StdRng,
) -> Vec<f32> {
    let std_dev = (1.0f32 / (in_features.max(1) as f32).sqrt()) * residual_scale;
    sample_truncated_normal(out_features * in_features, std_dev, rng)
}

/// Genera una capa lineal FP32 con desviación estándar explícita (µP para `token_embd` y `lm_head`).
pub fn create_born_fp32_linear_std(
    out_features: usize,
    in_features: usize,
    std_dev: f32,
    rng: &mut StdRng,
) -> GenomicLinear {
    let weights = sample_truncated_normal(out_features * in_features, std_dev, rng);
    empty_linear_shell(
        WeightDatabase::GenomicF32(Arc::new(weights).into()),
        out_features,
        in_features,
        32,
    )
}

/// Cuantiza una matriz `f32` a bloques `Q4_0Block` (32 pesos -> 20 bytes)
pub fn create_born_q4_0_linear_seeded(
    out_features: usize,
    in_features: usize,
    residual_scale: f32,
    rng: &mut StdRng,
) -> GenomicLinear {
    let block_size = 32;
    let n_blocks_per_row = (in_features + block_size - 1) / block_size;
    let weights = sample_scaled_weights(out_features, in_features, residual_scale, rng);
    let mut blocks = Vec::with_capacity(out_features * n_blocks_per_row);

    for row in 0..out_features {
        let row_off = row * in_features;
        for b in 0..n_blocks_per_row {
            let start = b * block_size;
            let end = (start + block_size).min(in_features);
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for j in start..end {
                let v = weights[row_off + j];
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            if !min_v.is_finite() || !max_v.is_finite() {
                min_v = 0.0;
                max_v = 0.0;
            }
            let scale = ((max_v - min_v) / 15.0).max(1e-6);
            let inv_scale = 1.0 / scale;
            let mut qs = [0u8; 16];
            for k in 0..16 {
                let j0 = start + k * 2;
                let j1 = start + k * 2 + 1;
                let q0 = if j0 < end {
                    ((weights[row_off + j0] - min_v) * inv_scale)
                        .round()
                        .clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                let q1 = if j1 < end {
                    ((weights[row_off + j1] - min_v) * inv_scale)
                        .round()
                        .clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                qs[k] = q0 | (q1 << 4);
            }
            blocks.push(Q4_0Block {
                scale: half::f16::from_f32(scale),
                min: half::f16::from_f32(min_v),
                qs,
            });
        }
    }

    empty_linear_shell(
        WeightDatabase::GenomicQ4_0(Arc::new(blocks).into()),
        out_features,
        in_features,
        block_size,
    )
}

/// Cuantiza una matriz `f32` a bloques `Q2_0Block` (32 pesos -> 12 bytes)
pub fn create_born_q2_0_linear_seeded(
    out_features: usize,
    in_features: usize,
    residual_scale: f32,
    rng: &mut StdRng,
) -> GenomicLinear {
    let block_size = 32;
    let n_blocks_per_row = (in_features + block_size - 1) / block_size;
    let weights = sample_scaled_weights(out_features, in_features, residual_scale, rng);
    let mut blocks = Vec::with_capacity(out_features * n_blocks_per_row);

    for row in 0..out_features {
        let row_off = row * in_features;
        for b in 0..n_blocks_per_row {
            let start = b * block_size;
            let end = (start + block_size).min(in_features);
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for j in start..end {
                let v = weights[row_off + j];
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            if !min_v.is_finite() || !max_v.is_finite() {
                min_v = 0.0;
                max_v = 0.0;
            }
            let scale = ((max_v - min_v) / 3.0).max(1e-6);
            let inv_scale = 1.0 / scale;
            let mut qs = [0u8; 8];
            for k in 0..8 {
                let mut packed = 0u8;
                for sub in 0..4 {
                    let j = start + k * 4 + sub;
                    let q = if j < end {
                        ((weights[row_off + j] - min_v) * inv_scale)
                            .round()
                            .clamp(0.0, 3.0) as u8
                    } else {
                        0
                    };
                    packed |= (q & 0b11) << (sub * 2);
                }
                qs[k] = packed;
            }
            blocks.push(Q2_0Block {
                scale: half::f16::from_f32(scale),
                min: half::f16::from_f32(min_v),
                qs,
            });
        }
    }

    empty_linear_shell(
        WeightDatabase::GenomicQ2_0(Arc::new(blocks).into()),
        out_features,
        in_features,
        block_size,
    )
}

/// Cuantiza una matriz `f32` a bloques BitNet b1.58 `I2SBlock` (32 pesos ternarios `{-1,0,+1}` -> 10 bytes)
pub fn create_born_i2_s_linear_seeded(
    out_features: usize,
    in_features: usize,
    residual_scale: f32,
    rng: &mut StdRng,
) -> GenomicLinear {
    let block_size = 32;
    let n_blocks_per_row = (in_features + block_size - 1) / block_size;
    let weights = sample_scaled_weights(out_features, in_features, residual_scale, rng);
    let mut blocks = Vec::with_capacity(out_features * n_blocks_per_row);

    for row in 0..out_features {
        let row_off = row * in_features;
        for b in 0..n_blocks_per_row {
            let start = b * block_size;
            let end = (start + block_size).min(in_features);
            let len = (end - start).max(1) as f32;
            let mut sum_abs = 0.0f32;
            for j in start..end {
                sum_abs += weights[row_off + j].abs();
            }
            // Escala absmean canónica de BitNet b1.58: γ = mean(|W|)
            let gamma = (sum_abs / len).max(1e-4);
            let inv_gamma = 1.0 / gamma;
            let mut blk = I2SBlock {
                scale: half::f16::from_f32(gamma),
                qs: [0u8; 8],
            };
            for k in 0..32 {
                let j = start + k;
                let trit = if j < end {
                    (weights[row_off + j] * inv_gamma).round().clamp(-1.0, 1.0) as i8
                } else {
                    0
                };
                blk.set_trit(k, trit);
            }
            blocks.push(blk);
        }
    }

    empty_linear_shell(
        WeightDatabase::BitNetI2S(Arc::new(blocks).into()),
        out_features,
        in_features,
        block_size,
    )
}

/// Genera una capa lineal FP32 con semilla determinista (embeddings o lm_head)
pub fn create_born_fp32_linear_seeded(
    out_features: usize,
    in_features: usize,
    residual_scale: f32,
    rng: &mut StdRng,
) -> GenomicLinear {
    let weights = sample_scaled_weights(out_features, in_features, residual_scale, rng);
    empty_linear_shell(
        WeightDatabase::GenomicF32(Arc::new(weights).into()),
        out_features,
        in_features,
        32,
    )
}

/// Genera una capa lineal nacida en Q2_0 (wrapper retrocompatible)
pub fn create_born_q2_0_linear(out_features: usize, in_features: usize) -> GenomicLinear {
    let mut rng = StdRng::seed_from_u64(42);
    create_born_q2_0_linear_seeded(out_features, in_features, 1.0, &mut rng)
}

/// Genera una capa lineal nacida en Q4_0 (wrapper retrocompatible)
pub fn create_born_q4_0_linear(out_features: usize, in_features: usize) -> GenomicLinear {
    let mut rng = StdRng::seed_from_u64(42);
    create_born_q4_0_linear_seeded(out_features, in_features, 1.0, &mut rng)
}

/// Genera una capa lineal FP32 para embeddings o lm_head (wrapper retrocompatible)
pub fn create_born_fp32_linear(out_features: usize, in_features: usize) -> GenomicLinear {
    let mut rng = StdRng::seed_from_u64(42);
    create_born_fp32_linear_seeded(out_features, in_features, 1.0, &mut rng)
}

/// Da a luz un organismo genómico completo según `BornSpec` (Propuestas A, B, C o Legacy)
pub fn create_born_organism_with_spec(spec: BornSpec) -> GenomicLLM {
    assert!(spec.n_heads > 0, "n_heads debe ser > 0");
    assert!(
        spec.dim % spec.n_heads == 0,
        "dim ({}) debe ser divisible entre n_heads ({})",
        spec.dim,
        spec.n_heads
    );
    let n_heads_kv = spec.n_heads_kv.max(1).min(spec.n_heads);
    assert!(
        spec.n_heads % n_heads_kv == 0,
        "n_heads ({}) debe ser múltiplo de n_heads_kv ({})",
        spec.n_heads,
        n_heads_kv
    );

    let head_dim = spec.dim / spec.n_heads;
    let kv_dim = n_heads_kv * head_dim;
    let residual_scale = 1.0f32 / (2.0f32 * spec.n_layers.max(1) as f32).sqrt();
    let mut rng = StdRng::seed_from_u64(spec.seed);

    // Inicialización tipo µP / Qwen3 / SmolLM3:
    // - token_embd: N(0, 0.02^2) truncada ±2σ
    // - lm_head   : N(0, 0.01^2) truncada ±2σ -> logits iniciales cercanos a 0 y CE ≈ ln(V) sin picos
    let embeddings = create_born_fp32_linear_std(spec.vocab_size, spec.dim, 0.02, &mut rng);
    let mut blocks = Vec::with_capacity(spec.n_layers);

    for idx in 0..spec.n_layers {
        let mut attn = GenomicAttention::new(
            spec.n_heads,
            n_heads_kv,
            head_dim,
            vec![1.0; spec.dim],
            spec.eps,
            spec.rope_base,
            "split".to_string(),
        );
        if spec.qk_norm {
            attn.q_norm = Some(vec![1.0; head_dim]);
            attn.k_norm = Some(vec![1.0; head_dim]);
        }

        let (q_gen, k_gen, v_gen, w_o, gate_gen, up_gen, w_down) = match spec.profile {
            BornArchProfile::AsymLaser => (
                // Atención protegida en Q4_0
                create_born_q4_0_linear_seeded(spec.dim, spec.dim, 1.0, &mut rng),
                create_born_q4_0_linear_seeded(kv_dim, spec.dim, 1.0, &mut rng),
                create_born_q4_0_linear_seeded(kv_dim, spec.dim, 1.0, &mut rng),
                create_born_q4_0_linear_seeded(spec.dim, spec.dim, residual_scale, &mut rng),
                // FFN comprimido en Q2_0
                create_born_q2_0_linear_seeded(spec.intermediate_dim, spec.dim, 1.0, &mut rng),
                create_born_q2_0_linear_seeded(spec.intermediate_dim, spec.dim, 1.0, &mut rng),
                create_born_q2_0_linear_seeded(
                    spec.dim,
                    spec.intermediate_dim,
                    residual_scale,
                    &mut rng,
                ),
            ),
            BornArchProfile::BitNetBorn => (
                create_born_i2_s_linear_seeded(spec.dim, spec.dim, 1.0, &mut rng),
                create_born_i2_s_linear_seeded(kv_dim, spec.dim, 1.0, &mut rng),
                create_born_i2_s_linear_seeded(kv_dim, spec.dim, 1.0, &mut rng),
                create_born_i2_s_linear_seeded(spec.dim, spec.dim, residual_scale, &mut rng),
                create_born_i2_s_linear_seeded(spec.intermediate_dim, spec.dim, 1.0, &mut rng),
                create_born_i2_s_linear_seeded(spec.intermediate_dim, spec.dim, 1.0, &mut rng),
                create_born_i2_s_linear_seeded(
                    spec.dim,
                    spec.intermediate_dim,
                    residual_scale,
                    &mut rng,
                ),
            ),
            BornArchProfile::Q4Modern => (
                create_born_q4_0_linear_seeded(spec.dim, spec.dim, 1.0, &mut rng),
                create_born_q4_0_linear_seeded(kv_dim, spec.dim, 1.0, &mut rng),
                create_born_q4_0_linear_seeded(kv_dim, spec.dim, 1.0, &mut rng),
                create_born_q4_0_linear_seeded(spec.dim, spec.dim, residual_scale, &mut rng),
                create_born_q4_0_linear_seeded(spec.intermediate_dim, spec.dim, 1.0, &mut rng),
                create_born_q4_0_linear_seeded(spec.intermediate_dim, spec.dim, 1.0, &mut rng),
                create_born_q4_0_linear_seeded(
                    spec.dim,
                    spec.intermediate_dim,
                    residual_scale,
                    &mut rng,
                ),
            ),
            BornArchProfile::LegacyQ2 => (
                create_born_q2_0_linear_seeded(spec.dim, spec.dim, 1.0, &mut rng),
                create_born_q2_0_linear_seeded(kv_dim, spec.dim, 1.0, &mut rng),
                create_born_q2_0_linear_seeded(kv_dim, spec.dim, 1.0, &mut rng),
                create_born_q2_0_linear_seeded(spec.dim, spec.dim, residual_scale, &mut rng),
                create_born_q2_0_linear_seeded(spec.intermediate_dim, spec.dim, 1.0, &mut rng),
                create_born_q2_0_linear_seeded(spec.intermediate_dim, spec.dim, 1.0, &mut rng),
                create_born_q2_0_linear_seeded(
                    spec.dim,
                    spec.intermediate_dim,
                    residual_scale,
                    &mut rng,
                ),
            ),
        };

        let ffn_norm = vec![1.0; spec.dim];
        let mut blk = RustGenomicBlock::new(
            idx,
            attn,
            q_gen,
            k_gen,
            v_gen,
            w_o,
            gate_gen,
            up_gen,
            w_down,
            ffn_norm,
            spec.eps,
            spec.ffn_act.clone(),
            false,
            1.0,
            0.0,
        );
        // SubLN nativo para BitNet b1.58 (estabiliza varianza antes de w_o y w_down)
        if spec.profile == BornArchProfile::BitNetBorn {
            blk.attn_sub_norm = Some(vec![1.0; spec.dim]);
            blk.ffn_sub_norm = Some(vec![1.0; spec.intermediate_dim]);
        }
        blocks.push(blk);
    }

    let output_norm = vec![1.0; spec.dim];
    let lm_head = if spec.tie_embeddings {
        embeddings.clone()
    } else {
        create_born_fp32_linear_std(spec.vocab_size, spec.dim, 0.01, &mut rng)
    };

    GenomicLLM {
        embeddings,
        blocks,
        output_norm,
        lm_head,
        eps: spec.eps,
        k_wta_ratio: spec.k_wta_ratio,
        topology: None,
        quantum_embeddings: None,
        gpu_layers: 0,
        use_gpu: false,
    }
}

/// Da a luz a un organismo genómico completo nacido en 2 bits (retrocompatible)
pub fn create_born_organism(config: BornConfig) -> GenomicLLM {
    create_born_organism_with_spec(BornSpec::from(config))
}

/// Da a luz a un organismo Q4_0 control (retrocompatible)
pub fn create_born_q4_0_organism(config: BornConfig) -> GenomicLLM {
    let mut spec = BornSpec::from(config);
    spec.profile = BornArchProfile::Q4Modern;
    create_born_organism_with_spec(spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::config::{default_dni, ArchConfig, ModelConfig};
    use crate::io::flat_reader::GajeFlatFileReader;
    use crate::io::flat_writer::save_genomic_flat_q;

    fn mini_spec(profile: BornArchProfile) -> BornSpec {
        BornSpec {
            name: format!("test_{}", profile.as_str()),
            profile,
            vocab_size: 128,
            dim: 64,
            n_layers: 2,
            n_heads: 4,
            n_heads_kv: 2, // GQA 2:1
            intermediate_dim: 128,
            ffn_act: profile.default_ffn_act().to_string(),
            rope_base: 100000.0,
            qk_norm: true,
            tie_embeddings: false,
            eps: 1e-6,
            k_wta_ratio: 0.0,
            seed: 7,
        }
    }

    #[test]
    fn test_asym_laser_profile_structure_and_training() {
        let mut model = create_born_organism_with_spec(mini_spec(BornArchProfile::AsymLaser));
        assert_eq!(model.blocks.len(), 2);
        let b0 = &model.blocks[0];
        // Atención protegida Q4_0 + GQA 4:2 + QK-Norm
        assert_eq!(b0.q_gen.bit_depth(), 4);
        assert_eq!(b0.k_gen.bit_depth(), 4);
        assert_eq!(b0.k_gen.out_features, 32); // 2 KV heads * 16 head_dim
        assert_eq!(b0.w_o.bit_depth(), 4);
        assert_eq!(b0.attn.q_norm.as_ref().map(|v| v.len()), Some(16));
        assert_eq!(b0.attn.k_norm.as_ref().map(|v| v.len()), Some(16));
        // FFN comprimido Q2_0
        assert_eq!(b0.gate_gen.bit_depth(), 2);
        assert_eq!(b0.up_gen.bit_depth(), 2);
        assert_eq!(b0.w_down.bit_depth(), 2);

        let seq = vec![1usize, 5, 9, 13, 1, 5, 9, 13];
        let loss0 = model
            .train_sequence_cached_layerwise_core(seq.clone(), 0.01, 2, 1.0, 0.95, true, None)
            .unwrap();
        let mut last_loss = loss0;
        for _ in 0..5 {
            last_loss = model
                .train_sequence_cached_layerwise_core(seq.clone(), 0.01, 2, 1.0, 0.95, true, None)
                .unwrap();
        }
        assert!(loss0.is_finite() && last_loss.is_finite());
        assert!(
            last_loss < loss0,
            "AsymLaser debe reducir pérdida: {} -> {}",
            loss0,
            last_loss
        );
    }

    #[test]
    fn test_bitnet_born_and_q4_modern_training_finite() {
        for profile in [BornArchProfile::BitNetBorn, BornArchProfile::Q4Modern] {
            let mut model = create_born_organism_with_spec(mini_spec(profile));
            if profile == BornArchProfile::BitNetBorn {
                assert_eq!(model.blocks[0].q_gen.bit_depth(), 1);
                assert_eq!(model.blocks[0].gate_gen.bit_depth(), 1);
                assert!(model.blocks[0].attn_sub_norm.is_some());
                assert!(model.blocks[0].ffn_sub_norm.is_some());
                assert_eq!(model.blocks[0].act_fn, "relu2");
            } else {
                assert_eq!(model.blocks[0].q_gen.bit_depth(), 4);
                assert_eq!(model.blocks[0].gate_gen.bit_depth(), 4);
            }

            let seq = vec![2usize, 4, 6, 8, 2, 4, 6, 8];
            let l0 = model
                .train_sequence_cached_layerwise_core(seq.clone(), 0.01, 2, 1.0, 0.95, true, None)
                .unwrap();
            let l1 = model
                .train_sequence_cached_layerwise_core(seq.clone(), 0.01, 2, 1.0, 0.95, true, None)
                .unwrap();
            assert!(
                l0.is_finite() && l1.is_finite(),
                "Perfil {:?} produjo NaN/Inf",
                profile
            );
            assert!(
                l1 < l0,
                "Perfil {:?} debe bajar loss: {} -> {}",
                profile,
                l0,
                l1
            );
        }
    }

    #[test]
    fn test_asym_laser_roundtrip_flat_v2_preserves_gqa_qknorm_and_bitdepths() {
        let mut spec = mini_spec(BornArchProfile::AsymLaser);
        spec.tie_embeddings = true;
        let model = create_born_organism_with_spec(spec.clone());

        let cfg = ModelConfig {
            config: ArchConfig {
                name: spec.name.clone(),
                version: "2.0.0-born".to_string(),
                tokenizer_id: "gtok".to_string(),
                rope_base: spec.rope_base,
                ffn_act: spec.ffn_act.clone(),
                use_genomic_norm: false,
                rope_style: "split".to_string(),
                anchor_threshold: 0.1,
                ffn_anchor_threshold: 0.1,
                rna_threshold: 0.5,
                unpermute_weights: false,
                apply_smollm_rope_patch: false,
                tie_word_embeddings: true,
                dni: default_dni(),
                state: "born".to_string(),
            },
            n_embd: spec.dim,
            n_head: spec.n_heads,
            n_head_kv: spec.n_heads_kv,
            n_blocks: spec.n_layers,
            vocab_size: Some(spec.vocab_size),
            eps: spec.eps,
        };

        let tmp = std::env::temp_dir().join("gaje_test_asym_laser_rt.gaje");
        let tmp_str = tmp.to_str().unwrap();
        save_genomic_flat_q(
            tmp_str,
            &model,
            &cfg,
            None,
            spec.profile.header_quant_format(),
        )
        .unwrap();

        let reader = GajeFlatFileReader::open(tmp_str).unwrap();
        let mut loaded = reader.load_genomic().unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.blocks[0].attn.n_head, 4);
        assert_eq!(loaded.blocks[0].attn.n_head_kv, 2);
        assert_eq!(loaded.blocks[0].q_gen.bit_depth(), 4);
        assert_eq!(loaded.blocks[0].gate_gen.bit_depth(), 2);
        assert!(loaded.blocks[0].attn.q_norm.is_some());
        assert!(loaded.blocks[0].attn.k_norm.is_some());

        let logits = loaded.forward_core(1, true).unwrap();
        assert_eq!(logits.len(), 128);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
