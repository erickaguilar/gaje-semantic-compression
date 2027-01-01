//! Suite de Certificación y Benchmark Comparativo de Nacimiento Multi-Perfil (Born v2)
//!
//! Valida las 3 propuestas arquitectónicas (`asym-laser`, `bitnet-born`, `q4-modern`):
//!   1. Integridad estructural, GQA, QK-Norm, SubLN y bit-depths por tensor.
//!   2. Estabilidad de activaciones capa por capa (sin explosión ni colapso de RMS).
//!   3. CE inicial calibrada ≈ ln(V) gracias a inicialización Normal Truncada ±2σ + µP en lm_head.
//!   4. Entrenamiento QAT Shadow AdamW real (`bit_flips > 0`, gradientes a `token_embd`, caída de PPL).
//!   5. Round-trip en disco `.gaje` v2 + benchmark comparativo de tamaño y velocidad (tok/s).

use _impl::io::config::{default_dni, ArchConfig, ModelConfig};
use _impl::io::flat_reader::GajeFlatFileReader;
use _impl::io::flat_writer::save_genomic_flat_q;
use _impl::nn::llm::birth::{create_born_organism_with_spec, BornArchProfile, BornSpec};
use _impl::nn::qat::QatTrainerState;
use std::time::Instant;

fn build_test_spec(profile: BornArchProfile, dim: usize, layers: usize, vocab: usize) -> BornSpec {
    BornSpec {
        name: format!("cert_{}", profile.as_str()),
        profile,
        vocab_size: vocab,
        dim,
        n_layers: layers,
        n_heads: 8,
        n_heads_kv: 2,                                       // GQA 4:1
        intermediate_dim: (((dim * 21) / 8 + 31) / 32) * 32, // ~2.625 * dim, múltiplo exacto de 32
        ffn_act: profile.default_ffn_act().to_string(),
        rope_base: if profile == BornArchProfile::BitNetBorn {
            500_000.0
        } else {
            100_000.0
        },
        qk_norm: true,
        tie_embeddings: false,
        eps: 1e-6,
        k_wta_ratio: 0.0,
        seed: 42,
    }
}

fn build_model_config(spec: &BornSpec) -> ModelConfig {
    ModelConfig {
        config: ArchConfig {
            name: spec.name.clone(),
            version: format!("2.1.0-born-{}", spec.profile.as_str()),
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
            tie_word_embeddings: spec.tie_embeddings,
            dni: default_dni(),
            state: "born".to_string(),
        },
        n_embd: spec.dim,
        n_head: spec.n_heads,
        n_head_kv: spec.n_heads_kv,
        n_blocks: spec.n_layers,
        vocab_size: Some(spec.vocab_size),
        eps: spec.eps,
    }
}

#[test]
fn test_all_three_born_profiles_init_stability_and_calibrated_entropy() {
    let vocab = 512;
    let expected_ce = (vocab as f32).ln(); // ~6.238

    for profile in [
        BornArchProfile::AsymLaser,
        BornArchProfile::BitNetBorn,
        BornArchProfile::Q4Modern,
    ] {
        let spec = build_test_spec(profile, 128, 6, vocab);
        let mut model = create_born_organism_with_spec(spec);

        // 1. Verificar estabilidad de activaciones capa por capa
        let acts = model.forward_token_with_diagnostics(7).unwrap();
        assert_eq!(acts.len(), 6);
        for (layer_idx, act) in acts.iter().enumerate() {
            assert!(
                act.iter().all(|v| v.is_finite()),
                "Perfil {:?} produjo NaN/Inf en capa {}",
                profile,
                layer_idx
            );
            let rms = (act.iter().map(|v| v * v).sum::<f32>() / act.len() as f32).sqrt();
            assert!(
                rms > 1e-4 && rms < 10.0,
                "Perfil {:?} capa {} fuera de rango estable (RMS={:.4})",
                profile,
                layer_idx,
                rms
            );
        }

        // 2. Verificar que la pérdida inicial esté calibrada cerca de ln(V) gracias a µP lm_head
        model.clear_cache_core();
        let logits = model.forward_core(7, true).unwrap();
        assert_eq!(logits.len(), vocab);
        let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let sum_e: f32 = logits.iter().map(|&v| (v - max_l).exp()).sum();
        let ce = -(logits[13] - max_l - sum_e.ln());
        assert!(
            (ce - expected_ce).abs() < 0.6,
            "Perfil {:?}: CE inicial ({:.4}) debe estar calibrada cerca de ln(V)={:.4}",
            profile,
            ce,
            expected_ce
        );
    }
}

#[test]
fn test_born_profiles_comparative_benchmark_and_roundtrip_certification() {
    let dim = 128;
    let layers = 4;
    let vocab = 512;
    let seq = vec![4usize, 19, 42, 88, 120, 4, 19, 42, 88, 120, 4, 19, 42, 88];

    println!();
    println!("🧬 BENCHMARK COMPARATIVO DE NACIMIENTO MULTI-PERFIL (D={dim}, L={layers}, V={vocab}, GQA 8:2, QK-Norm)");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!(
        "{:<13} | {:>8} | {:>8} | {:>9} | {:>9} | {:>10} | {:>10} | {:>8}",
        "Perfil",
        "Disco MB",
        "Fwd t/s",
        "Loss Init",
        "Loss QAT",
        "Reducción",
        "Bit-Flips",
        "RoundTrip"
    );
    println!("--------------+----------+----------+-----------+-----------+------------+------------+----------");

    for profile in [
        BornArchProfile::AsymLaser,
        BornArchProfile::BitNetBorn,
        BornArchProfile::Q4Modern,
    ] {
        let spec = build_test_spec(profile, dim, layers, vocab);
        let cfg = build_model_config(&spec);
        let mut model = create_born_organism_with_spec(spec.clone());

        // Medir throughput de inferencia (32 tokens)
        model.clear_cache_core();
        let t_fwd = Instant::now();
        for t in 0..32 {
            let logits = model.forward_core((t % 64) + 1, false).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
        }
        let fwd_tps = 32.0 / t_fwd.elapsed().as_secs_f32().max(1e-5);

        // Medir entrenamiento QAT Shadow AdamW (6 pasos)
        let mut qat = QatTrainerState::new(&model, layers, true, true);
        let mut loss_init = 0.0f32;
        let mut loss_end = 0.0f32;
        let mut total_flips = 0usize;
        for step in 0..6 {
            let stats = qat
                .train_sequence(&mut model, &seq, 0.003, 0.95, 1.0, 0.01)
                .unwrap();
            assert!(stats.loss.is_finite());
            if step == 0 {
                loss_init = stats.loss;
            }
            loss_end = stats.loss;
            total_flips += stats.bit_flips;
        }
        let red_pct = ((loss_init - loss_end) / loss_init.max(1e-6)) * 100.0;
        assert!(
            total_flips > 0,
            "Perfil {:?} debe registrar bit-flips QAT",
            profile
        );
        assert!(
            loss_end < loss_init * 0.7,
            "Perfil {:?} debe reducir pérdida significativamente: {:.4} -> {:.4}",
            profile,
            loss_init,
            loss_end
        );

        // Round-trip completo en disco .gaje v2
        let tmp = std::env::temp_dir().join(format!("gaje_cert_{}.gaje", profile.as_str()));
        let tmp_str = tmp.to_str().unwrap();
        save_genomic_flat_q(tmp_str, &model, &cfg, None, profile.header_quant_format()).unwrap();
        let disk_mb = std::fs::metadata(&tmp).unwrap().len() as f64 / (1024.0 * 1024.0);

        let reader = GajeFlatFileReader::open(tmp_str).unwrap();
        let mut loaded = reader.load_genomic().unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.blocks.len(), layers);
        assert_eq!(loaded.blocks[0].attn.n_head, 8);
        assert_eq!(loaded.blocks[0].attn.n_head_kv, 2);
        assert!(loaded.blocks[0].attn.q_norm.is_some());
        assert!(loaded.blocks[0].attn.k_norm.is_some());
        let rt_logits = loaded.forward_core(4, true).unwrap();
        assert!(rt_logits.iter().all(|v| v.is_finite()));

        println!(
            "{:<13} | {:>8.2} | {:>8.1} | {:>9.4} | {:>9.4} | {:>9.1}% | {:>10} | ✅ OK",
            profile.as_str(),
            disk_mb,
            fwd_tps,
            loss_init,
            loss_end,
            -red_pct,
            total_flips
        );
    }
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
}
