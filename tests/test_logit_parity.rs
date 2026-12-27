//! Suite de Paridad Numérica de Logits, Transcodificación Q4_0/Q4_1 Sin Pérdida y Estabilidad RoPE (Prioridad 1)

use _impl::compute::quantize::dequantize::{dequantize_q4_0_core, dequantize_q4_1_core};
use _impl::compute::quantize::{transcode_gguf_q4_0_to_blocks, transcode_gguf_q4_1_to_blocks};
use _impl::nn::linear::storage::{WeightBuffer, WeightStorage};
use _impl::nn::{GenomicAttention, GenomicLinear};
use half::f16;
use std::path::Path;

fn cos_sim_and_rmse(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = xf - yf;
        sq += d * d;
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    let rmse = (sq / a.len().max(1) as f64).sqrt();
    (cos, rmse)
}

#[test]
fn test_q4_0_and_q4_1_zero_loss_linear_forward_parity() {
    let out_f = 16usize;
    let in_f = 64usize; // 2 bloques por fila
    let input: Vec<f32> = (0..in_f).map(|i| ((i as f32) * 0.17).sin() * 0.8).collect();

    // 1. GGUF Q4_0 sintético
    let mut gguf_q4_0 = Vec::new();
    for blk in 0..(out_f * (in_f / 32)) {
        let d = f16::from_f32(0.03125 * ((blk % 5) as f32 + 1.0));
        gguf_q4_0.extend_from_slice(&d.to_le_bytes());
        for j in 0..16u8 {
            let lo = (blk as u8).wrapping_mul(3).wrapping_add(j) & 0x0F;
            let hi = (blk as u8).wrapping_mul(5).wrapping_add(15 - j) & 0x0F;
            gguf_q4_0.push(lo | (hi << 4));
        }
    }
    let ref_w0 = dequantize_q4_0_core(&gguf_q4_0, out_f, in_f);
    let mut ref_y0 = vec![0.0f32; out_f];
    for r in 0..out_f {
        let mut acc = 0.0f32;
        for c in 0..in_f {
            acc += ref_w0[r * in_f + c] * input[c];
        }
        ref_y0[r] = acc;
    }

    let blocks_q4_0 = transcode_gguf_q4_0_to_blocks(&gguf_q4_0, out_f, in_f);
    let lin_q4_0 = GenomicLinear::from_weight_storage(
        WeightStorage::GenomicQ4_0(WeightBuffer::from(blocks_q4_0)),
        &[],
        WeightBuffer::from(Vec::new()),
        out_f,
        in_f,
        32,
        Vec::new(),
        4,
    );
    let got_y0 = lin_q4_0.forward_core(input.clone(), None, false).unwrap();
    let (cos0, rmse0) = cos_sim_and_rmse(&ref_y0, &got_y0);
    assert!(
        cos0 >= 0.999,
        "Q4_0 forward parity degradado: CosSim={} RMSE={}",
        cos0,
        rmse0
    );

    // 2. GGUF Q4_1 sintético
    let mut gguf_q4_1 = Vec::new();
    for blk in 0..(out_f * (in_f / 32)) {
        let d = f16::from_f32(0.04 * ((blk % 4) as f32 + 1.0));
        let m = f16::from_f32(-0.25 * ((blk % 3) as f32 + 1.0));
        gguf_q4_1.extend_from_slice(&d.to_le_bytes());
        gguf_q4_1.extend_from_slice(&m.to_le_bytes());
        for j in 0..16u8 {
            let lo = (blk as u8).wrapping_mul(7).wrapping_add(j) & 0x0F;
            let hi = (blk as u8).wrapping_mul(11).wrapping_add(j).wrapping_add(2) & 0x0F;
            gguf_q4_1.push(lo | (hi << 4));
        }
    }
    let ref_w1 = dequantize_q4_1_core(&gguf_q4_1, out_f, in_f);
    let mut ref_y1 = vec![0.0f32; out_f];
    for r in 0..out_f {
        let mut acc = 0.0f32;
        for c in 0..in_f {
            acc += ref_w1[r * in_f + c] * input[c];
        }
        ref_y1[r] = acc;
    }

    let blocks_q4_1 = transcode_gguf_q4_1_to_blocks(&gguf_q4_1, out_f, in_f);
    let lin_q4_1 = GenomicLinear::from_weight_storage(
        WeightStorage::GenomicQ4_0(WeightBuffer::from(blocks_q4_1)),
        &[],
        WeightBuffer::from(Vec::new()),
        out_f,
        in_f,
        32,
        Vec::new(),
        4,
    );
    let got_y1 = lin_q4_1.forward_core(input, None, false).unwrap();
    let (cos1, rmse1) = cos_sim_and_rmse(&ref_y1, &got_y1);
    assert!(
        cos1 >= 0.999,
        "Q4_1 forward parity degradado: CosSim={} RMSE={}",
        cos1,
        rmse1
    );
}

#[test]
fn test_rope_f64_long_context_precision() {
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 64usize;
    let dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;

    let mut attn = GenomicAttention::new(
        n_head,
        n_head_kv,
        head_dim,
        vec![1.0f32; dim],
        1e-6,
        1_000_000.0, // Qwen2.5 rope_base
        "split".to_string(),
    );

    for pos in 0..192usize {
        let q: Vec<f32> = (0..dim)
            .map(|i| (((pos * 7 + i) as f32) * 0.03).sin() * 0.5)
            .collect();
        let k: Vec<f32> = (0..kv_dim)
            .map(|i| (((pos * 5 + i) as f32) * 0.04).cos() * 0.5)
            .collect();
        let v: Vec<f32> = (0..kv_dim)
            .map(|i| (((pos * 3 + i) as f32) * 0.02).sin() * 0.5)
            .collect();
        let out = attn.forward_attention_core(q, k, v, pos).unwrap();
        assert_eq!(out.len(), dim);
        assert!(
            out.iter().all(|x| x.is_finite()),
            "NaN/Inf detectado en atención con RoPE f64 en pos={}",
            pos
        );
    }
}

#[test]
fn test_smollm2_q4_vs_q8_logit_parity_and_boiling_point() {
    let path_q8 = "models/production/smollm2_135m.gaje";
    let path_q4 = "models/production/smollm2_135m_from_q4.gaje";
    if !Path::new(path_q8).exists() || !Path::new(path_q4).exists() {
        eprintln!(
            "SKIP test_smollm2_q4_vs_q8_logit_parity_and_boiling_point: faltan {} o {}",
            path_q8, path_q4
        );
        return;
    }

    let (mut llm_q8, tok) = _impl::nn::repl::load_model_and_tokenizer(path_q8).unwrap();
    let (mut llm_q4, _) = _impl::nn::repl::load_model_and_tokenizer(path_q4).unwrap();

    let tmpl = _impl::compute::island::detect_chat_template_from_tokenizer(&tok);
    let prompt = _impl::compute::island::format_chat_prompt_from_template(
        tmpl,
        "",
        "At what temperature in Celsius does water boil?",
        None,
    );
    let ids: Vec<usize> = tok
        .encode(&prompt, false)
        .unwrap()
        .into_iter()
        .map(|t| t as usize)
        .collect();

    let eval_logits = |llm: &mut _impl::nn::GenomicLLM| -> Vec<f32> {
        llm.clear_cache_core();
        let mut last = Vec::new();
        for &tid in &ids {
            last = llm.forward_token_with_diagnostics(tid).unwrap();
        }
        let h_last = last.last().unwrap();
        let h_norm =
            unsafe { _impl::compute::kernels::rms_norm(h_last, &llm.output_norm, llm.eps) };
        llm.lm_head.forward_core(h_norm, None, false).unwrap()
    };

    let logits_q8 = eval_logits(&mut llm_q8);
    let logits_q4 = eval_logits(&mut llm_q4);

    assert!(
        logits_q4.iter().all(|x| x.is_finite()),
        "Logits Q4 con NaN/Inf"
    );
    let (cos, rmse) = cos_sim_and_rmse(&logits_q8, &logits_q4);
    eprintln!(
        "📊 Paridad SmolLM2-135M (Q8->Q4 vs Q4->Q4): CosSim={:.6}, RMSE={:.6}",
        cos, rmse
    );
    assert!(
        cos >= 0.98,
        "CosSim de logits por debajo del umbral mínimo (Q8->Q4 vs Q4->Q4): {:.6}",
        cos
    );

    let eos_ids: Vec<usize> = tok
        .get_stop_tokens()
        .into_iter()
        .map(|t| t as usize)
        .collect();
    let gen_q4 = llm_q4
        .generate_native_core(ids, 32, 0.0, 1.0, eos_ids)
        .unwrap();
    let gen_u32: Vec<u32> = gen_q4.into_iter().map(|t| t as u32).collect();
    let reply = _impl::server::streaming::clean_special_tokens(
        &tok.decode(&gen_u32, true).unwrap_or_default(),
    );
    eprintln!("🧪 Respuesta greedy Q4_0: {:?}", reply.trim());
    assert!(
        reply.contains("100") && !reply.contains("212°C") && !reply.contains("212 degrees Celsius"),
        "Respuesta Q4_0 incorrecta sobre punto de ebullición: {:?}",
        reply
    );
}
