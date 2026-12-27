//! Suite de Rendimiento, KV-Cache Cuantizado (`FP16`/`Q8_0`), Prefill Batched y Prefix Caching (Prioridad 3)

use _impl::compute::power::{InferenceSlot, PowerManager};
use _impl::compute::quantize::{quantize_to_i2_s, quantize_to_q4_0, quantize_to_q8_0};
use _impl::nn::attention::{GenomicAttention, KvCacheQuant};
use _impl::nn::linear::storage::{WeightBuffer, WeightStorage};
use _impl::nn::{GenomicLLM, GenomicLinear, RustGenomicBlock};

fn cos_sim_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    (cos, max_abs)
}

fn make_q4_linear(out_f: usize, in_f: usize, seed: f32) -> GenomicLinear {
    let weights: Vec<f32> = (0..out_f * in_f)
        .map(|i| (((i as f32) * 0.13 + seed).sin()) * 0.25)
        .collect();
    let blocks = quantize_to_q4_0(&weights);
    GenomicLinear::from_weight_storage(
        WeightStorage::GenomicQ4_0(WeightBuffer::from(blocks)),
        &[],
        WeightBuffer::from(Vec::new()),
        out_f,
        in_f,
        32,
        Vec::new(),
        4,
    )
}

fn make_q8_linear(out_f: usize, in_f: usize, seed: f32) -> GenomicLinear {
    let weights: Vec<f32> = (0..out_f * in_f)
        .map(|i| (((i as f32) * 0.11 + seed).cos()) * 0.3)
        .collect();
    let blocks = quantize_to_q8_0(&weights);
    GenomicLinear::from_weight_storage(
        WeightStorage::GenomicQ8_0(WeightBuffer::from(blocks)),
        &[],
        WeightBuffer::from(Vec::new()),
        out_f,
        in_f,
        32,
        Vec::new(),
        8,
    )
}

#[test]
fn test_multirow_and_batched_linear_parity() {
    let lin_q4 = make_q4_linear(20, 64, 0.7);
    let lin_q8 = make_q8_linear(20, 64, 1.3);

    let i2s_w: Vec<f32> = (0..20 * 64)
        .map(|i| match i % 3 {
            0 => 0.4,
            1 => 0.0,
            _ => -0.4,
        })
        .collect();
    let lin_i2s = GenomicLinear::from_weight_storage(
        WeightStorage::BitNetI2S(WeightBuffer::from(quantize_to_i2_s(&i2s_w))),
        &[],
        WeightBuffer::from(Vec::new()),
        20,
        64,
        32,
        Vec::new(),
        1,
    );

    let inputs: Vec<Vec<f32>> = (0..6)
        .map(|b| {
            (0..64)
                .map(|c| (((b * 13 + c) as f32) * 0.09).sin() * 0.8)
                .collect()
        })
        .collect();

    for (label, lin) in [("Q4_0", &lin_q4), ("Q8_0", &lin_q8), ("I2_S", &lin_i2s)] {
        let batched = lin.forward_batched_core(&inputs).unwrap();
        assert_eq!(batched.len(), inputs.len());
        for (b, inp) in inputs.iter().enumerate() {
            let single = lin.forward_core(inp.clone(), None, false).unwrap();
            let (cos, max_err) = cos_sim_and_max_abs(&single, &batched[b]);
            assert!(
                cos >= 0.9999 && max_err < 1e-4,
                "{} batched vs single mismatch en batch {}: cos={} max_err={}",
                label,
                b,
                cos,
                max_err
            );
        }
    }
}

#[test]
fn test_kv_cache_f16_and_q8_parity_and_memory_savings() {
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 32usize;
    let dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;

    let mut attn_f32 = GenomicAttention::new(
        n_head,
        n_head_kv,
        head_dim,
        vec![1.0; dim],
        1e-6,
        100000.0,
        "split".to_string(),
    );
    attn_f32.set_kv_quant(KvCacheQuant::F32);

    let mut attn_f16 = attn_f32.clone();
    attn_f16.set_kv_quant(KvCacheQuant::F16);

    let mut attn_q8 = attn_f32.clone();
    attn_q8.set_kv_quant(KvCacheQuant::Q8_0);

    let mut last_f32 = Vec::new();
    let mut last_f16 = Vec::new();
    let mut last_q8 = Vec::new();

    for pos in 0..32usize {
        let q: Vec<f32> = (0..dim)
            .map(|i| (((pos * 7 + i) as f32) * 0.05).sin())
            .collect();
        let k: Vec<f32> = (0..kv_dim)
            .map(|i| (((pos * 5 + i) as f32) * 0.07).cos())
            .collect();
        let v: Vec<f32> = (0..kv_dim)
            .map(|i| (((pos * 3 + i) as f32) * 0.09).sin())
            .collect();

        last_f32 = attn_f32
            .forward_attention_core(q.clone(), k.clone(), v.clone(), pos)
            .unwrap();
        last_f16 = attn_f16
            .forward_attention_core(q.clone(), k.clone(), v.clone(), pos)
            .unwrap();
        last_q8 = attn_q8.forward_attention_core(q, k, v, pos).unwrap();
    }

    let (cos_f16, err_f16) = cos_sim_and_max_abs(&last_f32, &last_f16);
    let (cos_q8, err_q8) = cos_sim_and_max_abs(&last_f32, &last_q8);
    assert!(
        cos_f16 >= 0.9999 && err_f16 < 5e-3,
        "KV FP16 drift: cos={} err={}",
        cos_f16,
        err_f16
    );
    assert!(
        cos_q8 >= 0.995 && err_q8 < 5e-2,
        "KV Q8_0 drift: cos={} err={}",
        cos_q8,
        err_q8
    );

    let bytes_f32 = attn_f32.kv_cache_bytes();
    let bytes_f16 = attn_f16.kv_cache_bytes();
    let bytes_q8 = attn_q8.kv_cache_bytes();
    assert_eq!(
        bytes_f32,
        bytes_f16 * 2,
        "FP16 debe usar exactamente la mitad de RAM que FP32"
    );
    assert!(
        bytes_f32 as f32 / bytes_q8 as f32 > 3.5,
        "Q8_0 debe ahorrar >3.5x RAM vs FP32: f32={} q8={}",
        bytes_f32,
        bytes_q8
    );
}

#[test]
fn test_batched_prefill_and_prefix_caching_lcp() {
    let dim = 64usize;
    let ffn_dim = 128usize;
    let vocab = 64usize;

    let attn = GenomicAttention::new(
        2,
        2,
        32,
        vec![1.0; dim],
        1e-6,
        100000.0,
        "split".to_string(),
    );
    let blk = RustGenomicBlock::new(
        0,
        attn,
        make_q4_linear(dim, dim, 0.1),
        make_q4_linear(dim, dim, 0.2),
        make_q4_linear(dim, dim, 0.3),
        make_q4_linear(dim, dim, 0.4),
        make_q4_linear(ffn_dim, dim, 0.5),
        make_q4_linear(ffn_dim, dim, 0.6),
        make_q4_linear(dim, ffn_dim, 0.7),
        vec![1.0; dim],
        1e-6,
        "swiglu".to_string(),
        false,
        1.0,
        0.5,
    );
    let emb = make_q8_linear(vocab, dim, 0.9);
    let lm_head = emb.clone();
    let mut llm_seq = GenomicLLM {
        embeddings: emb,
        blocks: vec![blk],
        output_norm: vec![1.0; dim],
        lm_head,
        eps: 1e-6,
        k_wta_ratio: 0.0,
        topology: None,
        quantum_embeddings: None,
        gpu_layers: 0,
        use_gpu: false,
    };
    let mut llm_opt = llm_seq.clone();

    let turn1: Vec<usize> = (1..=16).collect();
    let mut turn2: Vec<usize> = turn1.clone();
    turn2.extend_from_slice(&[20, 21, 22, 23]);

    // Turno 1: secuencial vs prefill_with_prefix_cache (batched)
    llm_seq.clear_cache_core();
    for &t in &turn1[..turn1.len() - 1] {
        llm_seq.forward_blocks_only(t).unwrap();
    }
    let logits_seq_1 = llm_seq.forward_core(*turn1.last().unwrap(), false).unwrap();

    let (logits_opt_1, reused_1, eval_1) = llm_opt.prefill_with_prefix_cache(&turn1).unwrap();
    assert_eq!(reused_1, 0);
    assert_eq!(eval_1, 16);
    let (cos1, err1) = cos_sim_and_max_abs(&logits_seq_1, &logits_opt_1);
    assert!(
        cos1 >= 0.9999 && err1 < 1e-3,
        "Batched prefill mismatch: cos={} err={}",
        cos1,
        err1
    );

    // Turno 2: reutiliza los 16 tokens del Turno 1 vía Prefix Caching y solo evalúa 4 nuevos
    llm_seq.clear_cache_core();
    for &t in &turn2[..turn2.len() - 1] {
        llm_seq.forward_blocks_only(t).unwrap();
    }
    let logits_seq_2 = llm_seq.forward_core(*turn2.last().unwrap(), false).unwrap();

    let (logits_opt_2, reused_2, eval_2) = llm_opt.prefill_with_prefix_cache(&turn2).unwrap();
    assert_eq!(
        reused_2, 16,
        "Prefix Caching debe reutilizar exactamente los 16 tokens comunes"
    );
    assert_eq!(
        eval_2, 4,
        "Solo deben evaluarse los 4 tokens nuevos del turno 2"
    );
    let (cos2, err2) = cos_sim_and_max_abs(&logits_seq_2, &logits_opt_2);
    assert!(
        cos2 >= 0.9999 && err2 < 1e-3,
        "Prefix Caching mismatch: cos={} err={}",
        cos2,
        err2
    );

    // Verificar InferenceSlot y lectura térmica best-effort
    let mut slot = InferenceSlot::new(0, "session-edge-1");
    slot.cached_tokens = turn1;
    assert_eq!(slot.longest_common_prefix(&turn2), 16);
    let _ = PowerManager::read_thermal_status();
}
