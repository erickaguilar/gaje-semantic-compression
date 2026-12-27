//! Tests de Arquitectura BitNet b1.58 Nativo (`SubLN`, `ReLU²`, `ModelFamily::BitNet`,
//! transcodificación ternaria exacta `I2_S` y serialización `.gaje` round-trip) — Prioridad 2.

use _impl::compute::quantize::transcode_ternary_f32_to_i2_s;
use _impl::io::arch::{ArchitectureDescriptor, ModelFamily};
use _impl::io::config::{ArchConfig, ModelConfig};
use _impl::io::flat_reader::GajeFlatFileReader;
use _impl::io::flat_writer::save_genomic_flat_q;
use _impl::nn::linear::storage::{WeightBuffer, WeightStorage};
use _impl::nn::{GenomicAttention, GenomicLLM, GenomicLinear, RustGenomicBlock};

fn make_i2s_linear(out_f: usize, in_f: usize, scale: f32) -> GenomicLinear {
    let mut weights = vec![0.0f32; out_f * in_f];
    for i in 0..weights.len() {
        weights[i] = match i % 3 {
            0 => scale,
            1 => 0.0,
            _ => -scale,
        };
    }
    let blocks = transcode_ternary_f32_to_i2_s(&weights);
    GenomicLinear::from_weight_storage(
        WeightStorage::BitNetI2S(WeightBuffer::from(blocks)),
        &[],
        WeightBuffer::from(Vec::new()),
        out_f,
        in_f,
        32,
        Vec::new(),
        1,
    )
}

#[test]
fn test_bitnet_architecture_descriptor_and_ternary_scale_preservation() {
    let desc = ArchitectureDescriptor::infer_from_name_core(
        "microsoft/BitNet-b1.58-2B-4T",
        2560,
        20,
        5,
        30,
    );
    assert_eq!(desc.family, ModelFamily::BitNet);
    assert_eq!(desc.ffn_act, "relu2");
    assert_eq!(desc.rope_style, "split");
    assert!(!desc.qk_permute);

    // Verificar preservación exacta de escala con 50% ceros en transcode_ternary_f32_to_i2_s
    let mut ternary = vec![0.0f32; 64];
    for i in (0..64).step_by(2) {
        ternary[i] = if (i / 2) % 2 == 0 { 0.375 } else { -0.375 };
    }
    let blocks = transcode_ternary_f32_to_i2_s(&ternary);
    assert_eq!(blocks.len(), 2);
    for blk in &blocks {
        let s = blk.scale;
        assert!(
            (s.to_f32() - 0.375).abs() < 1e-3,
            "La escala ternaria no debe encogerse por los ceros: got={}",
            s.to_f32()
        );
    }
}

#[test]
fn test_bitnet_subln_relu2_block_forward_and_gaje_roundtrip() {
    let dim = 32usize;
    let ffn_dim = 64usize;
    let vocab = 64usize;

    let attn = GenomicAttention::new(
        2,
        2,
        16,
        vec![1.0f32; dim],
        1e-6,
        500000.0,
        "split".to_string(),
    );
    let mut blk = RustGenomicBlock::new(
        0,
        attn,
        make_i2s_linear(dim, dim, 0.25),
        make_i2s_linear(dim, dim, 0.25),
        make_i2s_linear(dim, dim, 0.25),
        make_i2s_linear(dim, dim, 0.25),
        make_i2s_linear(ffn_dim, dim, 0.25),
        make_i2s_linear(ffn_dim, dim, 0.25),
        make_i2s_linear(dim, ffn_dim, 0.25),
        vec![1.0f32; dim],
        1e-6,
        "relu2".to_string(),
        false,
        1.0,
        0.5,
    );
    blk.attn_sub_norm = Some(vec![0.9f32; dim]);
    blk.ffn_sub_norm = Some(vec![1.1f32; ffn_dim]);

    let emb = make_i2s_linear(vocab, dim, 0.5);
    let lm_head = emb.clone();
    let mut llm = GenomicLLM {
        embeddings: emb,
        blocks: vec![blk],
        output_norm: vec![1.0f32; dim],
        lm_head,
        eps: 1e-6,
        k_wta_ratio: 0.0,
        topology: None,
        quantum_embeddings: None,
        gpu_layers: 0,
        use_gpu: false,
    };

    let logits_before = llm
        .forward_core(5, true)
        .expect("forward BitNet SubLN+ReLU2");
    assert_eq!(logits_before.len(), vocab);
    assert!(logits_before.iter().all(|v| v.is_finite()));

    let cfg = ModelConfig {
        config: ArchConfig {
            name: "BitNet-b1.58-Test".to_string(),
            version: "1.7.4".to_string(),
            tokenizer_id: "tokenizer".to_string(),
            rope_base: 500000.0,
            ffn_act: "relu2".to_string(),
            use_genomic_norm: false,
            rope_style: "split".to_string(),
            anchor_threshold: 0.0,
            ffn_anchor_threshold: 0.0,
            rna_threshold: 0.5,
            unpermute_weights: false,
            apply_smollm_rope_patch: false,
            tie_word_embeddings: true,
            dni: Default::default(),
            state: "stable".to_string(),
        },
        n_embd: dim,
        n_head: 2,
        n_head_kv: 2,
        n_blocks: 1,
        vocab_size: Some(vocab),
        eps: 1e-6,
    };

    let tmp_path = std::env::temp_dir().join("gaje_test_bitnet_subln.gaje");
    let tmp_str = tmp_path.to_string_lossy().to_string();
    save_genomic_flat_q(&tmp_str, &llm, &cfg, None, 4).expect("save BitNet .gaje");

    let reader = GajeFlatFileReader::open(&tmp_str).expect("open BitNet .gaje");
    let mut loaded = reader.load_genomic().expect("load BitNet .gaje");
    loaded.k_wta_ratio = 0.0;
    assert!(loaded.blocks[0].attn_sub_norm.is_some());
    assert!(loaded.blocks[0].ffn_sub_norm.is_some());
    assert_eq!(loaded.blocks[0].act_fn, "relu2");

    let logits_after = loaded
        .forward_core(5, true)
        .expect("forward post-roundtrip");
    let max_diff = logits_before
        .iter()
        .zip(logits_after.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Roundtrip BitNet SubLN+ReLU2 divergió: max_diff={}",
        max_diff
    );

    let _ = std::fs::remove_file(&tmp_path);
}
