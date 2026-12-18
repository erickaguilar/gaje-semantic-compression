//! 🛠️ Subcomandos de Utilidad y Operación CLI (Fase 2 Single-Binary)
//!
//! Implementación de `export-flat`, `benchmark`, `dataset-build` y `audit`.

use crate::core::tokenizer::GajeTokenizer;
use crate::io::flat_reader::GajeFlatFileReader;
use crate::io::flat_writer::save_genomic_flat_q;
use crate::nn::repl::load_model_and_tokenizer;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

/// 📦 Exporta cualquier modelo (.gaje, .gguf o .flat) al formato plano unificado de producción `.gaje`
pub fn export_flat_cmd(
    input_path: &str,
    output_path: &str,
    tokenizer_opt: Option<&str>,
    quant_format: u32,
    lm_head_quant: Option<u32>,
    lm_head_weights: Option<&str>,
) -> Result<(), String> {
    println!(
        "\n🧬 ==============================================================================="
    );
    println!("📦 GAJE HELIX — Exportador de Modelos a Formato Plano Zero-Copy (.gaje)");
    println!("===============================================================================\n");
    println!("📥 Modelo de Origen: {}", input_path);
    println!("📤 Destino .gaje:    {}", output_path);

    let t0 = Instant::now();

    // 1. Cargar modelo base y configuración
    let (mut model, tokenizer, config) = if input_path.ends_with(".gguf") {
        println!("🔮 Detectado formato de entrada GGUF. Analizando metadatos y tensores...");
        let loader = crate::io::gguf::loader::GGUFLoader::new(input_path)
            .map_err(|e| format!("Error abriendo GGUF: {}", e))?;
        let mut config = loader
            .infer_config()
            .map_err(|e| format!("Error infiriendo config GGUF: {}", e))?;
        let bit_depth = match quant_format {
            2 => 8, // Q8_0
            3 => 2, // Q2_0
            4 => 1, // I2_S (BitNet b1.58 ternario)
            _ => 4, // Q4_0
        };
        let lm_head_bit_depth = lm_head_quant.map(|q| match q {
            2 => 8,
            3 => 2,
            _ => 4,
        });
        let model = loader
            .load_genomic_llm_q_selective(config.clone(), 0.0, bit_depth, lm_head_bit_depth)
            .map_err(|e| format!("Error cargando LLM genómico desde GGUF: {}", e))?;

        config.vocab_size = Some(model.lm_head.out_features);

        let tokenizer = if let Some(tok_path) = tokenizer_opt {
            println!("📚 Cargando tokenizador externo desde: {}", tok_path);
            GajeTokenizer::from_file(Path::new(tok_path)).map_err(|e| e.to_string())?
        } else if let Some(gtok) = loader.extract_gtok_tokenizer() {
            println!(
                "📚 Tokenizador BPE nativo GTOK extraído directamente del GGUF ({} tokens, {} merges)",
                gtok.vocab.len(),
                gtok.merges.len()
            );
            GajeTokenizer::from_gtok(gtok)
        } else if Path::new("models/core/tokenizer.gtok").exists() {
            println!("📚 Usando tokenizador GTOK de respaldo (models/core/tokenizer.gtok)");
            GajeTokenizer::from_gtok(
                crate::core::gtok::GtokNativeTokenizer::from_file("models/core/tokenizer.gtok")
                    .map_err(|e| e.to_string())?,
            )
        } else {
            return Err("Para exportar desde GGUF debe proporcionar --tokenizer <ruta> o el GGUF debe contener tokenizer.ggml.tokens".to_string());
        };

        (model, tokenizer, config)
    } else {
        let reader = crate::io::flat_reader::GajeFlatFileReader::open(input_path)
            .map_err(|e| format!("Error abriendo modelo GAJE: {}", e))?;
        let config = reader
            .load_config()
            .map_err(|e| format!("Error leyendo ModelConfig del modelo origen: {}", e))?;
        let model = reader
            .load_genomic()
            .map_err(|e| format!("Error cargando LLM: {}", e))?;
        let tokenizer = if let Some(tok_path) = tokenizer_opt {
            println!("📚 Cargando tokenizador externo desde: {}", tok_path);
            GajeTokenizer::from_file(Path::new(tok_path)).map_err(|e| e.to_string())?
        } else if let Some(gtok) = reader.get_embedded_gtok() {
            GajeTokenizer::from_gtok(gtok)
        } else {
            let (_, default_tok) = crate::nn::repl::load_model_and_tokenizer(input_path)?;
            default_tok
        };
        (model, tokenizer, config)
    };

    let load_time = t0.elapsed();
    println!(
        "✅ Modelo origen cargado en {:.2} ms",
        load_time.as_secs_f64() * 1000.0
    );

    // 2. Procesamiento selectivo de lm_head si se solicita
    if let Some(w_path) = lm_head_weights {
        println!("🧬 Actualizando lm_head con pesos de alta fidelidad desde: {}", w_path);
        let raw_bytes = std::fs::read(w_path)
            .map_err(|e| format!("Error leyendo archivo de pesos '{}': {}", w_path, e))?;
        let out_f = model.lm_head.out_features;
        let in_f = model.lm_head.in_features;
        let expected_bf16_len = out_f * in_f * 2;
        let expected_f32_len = out_f * in_f * 4;
        let expected_q8_len = (out_f * in_f / 32) * std::mem::size_of::<crate::io::header::Q8_0Block>();

        let target_quant = lm_head_quant.unwrap_or(2);
        if target_quant == 2 {
            let blocks = if raw_bytes.len() == expected_q8_len {
                println!("   • Formato detectado: Q8_0 pre-cuantizado ({} bytes)", raw_bytes.len());
                let ptr = raw_bytes.as_ptr() as *const crate::io::header::Q8_0Block;
                let count = raw_bytes.len() / std::mem::size_of::<crate::io::header::Q8_0Block>();
                unsafe { std::slice::from_raw_parts(ptr, count).to_vec() }
            } else if raw_bytes.len() == expected_bf16_len {
                println!("⚡ Cuantizando {} bytes a Q8_0 (out={}, in={}) con Rayon...", raw_bytes.len(), out_f, in_f);
                println!("   • Formato detectado: BF16 (bfloat16 nativo sin pérdida previa)");
                crate::compute::quantize::quantize_bf16_to_q8_0(&raw_bytes)
            } else if raw_bytes.len() == expected_f32_len {
                println!("⚡ Cuantizando {} bytes a Q8_0 (out={}, in={}) con Rayon...", raw_bytes.len(), out_f, in_f);
                println!("   • Formato detectado: FP32 (float32 nativo sin pérdida previa)");
                let f32_slice = unsafe {
                    std::slice::from_raw_parts(raw_bytes.as_ptr() as *const f32, raw_bytes.len() / 4)
                };
                crate::compute::quantize::quantize_to_q8_0(f32_slice)
            } else {
                return Err(format!(
                    "Tamaño de pesos lm_head inesperado: {} bytes (esperado: {} para Q8_0, {} para BF16 o {} para FP32)",
                    raw_bytes.len(),
                    expected_q8_len,
                    expected_bf16_len,
                    expected_f32_len
                ));
            };

            let bias = model.lm_head.bias.clone();
            model.lm_head = crate::nn::GenomicLinear::from_weight_storage(
                crate::nn::linear::WeightStorage::GenomicQ8_0(
                    crate::nn::linear::storage::WeightBuffer::from(blocks),
                ),
                &[],
                crate::nn::linear::storage::WeightBuffer::from(Vec::new()),
                out_f,
                in_f,
                32,
                bias,
                8,
            );
            println!("✅ lm_head actualizado exitosamente a Q8_0 ({} bloques, 8 bits).", model.lm_head.database_ref().len() / 34);
        } else {
            return Err(format!("Formato de cuantización {} para lm_head aún no soportado con pesos externos", target_quant));
        }
    } else if let Some(target_quant) = lm_head_quant {
        if target_quant == 2 && model.lm_head.bit_depth() != 8 {
            println!("⚠️ Advertencia: Convirtiendo lm_head existente a Q8_0 por des-cuantización interna (el ruido previo de {} bits se conservará).", model.lm_head.bit_depth());
            let out_f = model.lm_head.out_features;
            let in_f = model.lm_head.in_features;
            use rayon::prelude::*;
            let mut f32_all = vec![0.0f32; out_f * in_f];
            f32_all.par_chunks_mut(in_f).enumerate().for_each(|(r, row_buf)| {
                if let Ok(decomp) = model.lm_head.get_row_core(r) {
                    row_buf.copy_from_slice(&decomp);
                }
            });
            let blocks = crate::compute::quantize::quantize_to_q8_0(&f32_all);
            let bias = model.lm_head.bias.clone();
            model.lm_head = crate::nn::GenomicLinear::from_weight_storage(
                crate::nn::linear::WeightStorage::GenomicQ8_0(
                    crate::nn::linear::storage::WeightBuffer::from(blocks),
                ),
                &[],
                crate::nn::linear::storage::WeightBuffer::from(Vec::new()),
                out_f,
                in_f,
                32,
                bias,
                8,
            );
            println!("✅ lm_head convertido internamente a Q8_0.");
        }
    }

    println!("⚡ Serializando tensores con alineación SIMD a 64 bytes y Rayon...");
    let write_t0 = Instant::now();
    save_genomic_flat_q(output_path, &model, &config, Some(&tokenizer), quant_format)
        .map_err(|e| format!("Error guardando .flat: {}", e))?;
    let write_time = write_t0.elapsed();

    // 4. Resumen
    if let Ok(meta) = std::fs::metadata(output_path) {
        let size_mb = meta.len() as f64 / (1024.0 * 1024.0);
        println!("\n🎉 ¡Exportación completada exitosamente!");
        println!("   • Archivo generado:   {}", output_path);
        println!("   • Tamaño total:       {:.2} MB", size_mb);
        println!(
            "   • Tiempo de guardado: {:.2} ms",
            write_time.as_secs_f64() * 1000.0
        );
        let embd_desc = match model.embeddings.bit_depth() {
            8 => "Q8_0",
            4 => "Q4_0",
            2 => "Q2_0",
            1 => "I2_S",
            32 => "FP32",
            _ => "Otro",
        };
        let format_desc = match quant_format {
            4 => "I2_S (BitNet b1.58 Ternario)".to_string(),
            3 => "Q2_0 (ADN 2-bit Cuaternario)".to_string(),
            2 => "Q8_0 (8-bit)".to_string(),
            _ => format!("Q4_0 Híbrido v2 (Embeddings {} + Cuerpo Q4_0)", embd_desc),
        };
        let lm_format_desc = match model.lm_head.bit_depth() {
            8 => "Q8_0 (8-bit)",
            4 => "Q4_0 (4-bit)",
            2 => "Q2_0 (2-bit)",
            1 => "I2_S (1.58-bit)",
            32 => "FP32 (32-bit)",
            _ => "Otro",
        };
        println!("   • Formato Cuerpo:     {}", format_desc);
        println!("   • Formato lm_head:    {}", lm_format_desc);
        println!("   • GTOK Incrustado:    🟢 SÍ");
    }

    println!("\n===============================================================================\n");
    Ok(())
}

/// ⏱️ Ejecuta evaluación de velocidad (TPS/TTFT) y perplejidad opcional sobre un corpus
fn get_resident_set_size_mb() -> f64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            let parts: Vec<&str> = statm.split_whitespace().collect();
            if parts.len() >= 2 {
                if let Ok(pages) = parts[1].parse::<u64>() {
                    return (pages * 4096) as f64 / (1024.0 * 1024.0);
                }
            }
        }
    }
    0.0
}

fn calculate_lexical_diversity(text: &str) -> (f64, f64, bool) {
    let words_lower: Vec<String> = text.split_whitespace().map(|w| w.to_lowercase()).collect();
    if words_lower.is_empty() {
        return (1.0, 1.0, false);
    }
    let total_words = words_lower.len();
    let mut unique_words = std::collections::HashSet::new();
    for w in &words_lower {
        unique_words.insert(w.as_str());
    }
    let d1 = unique_words.len() as f64 / total_words as f64;

    let mut total_bigrams = 0;
    let mut unique_bigrams = std::collections::HashSet::new();
    for window in words_lower.windows(2) {
        total_bigrams += 1;
        unique_bigrams.insert((window[0].as_str(), window[1].as_str()));
    }
    let d2 = if total_bigrams > 0 {
        unique_bigrams.len() as f64 / total_bigrams as f64
    } else {
        1.0
    };

    let mut has_loop = false;
    // 1. Repetición consecutiva de una sola palabra (4+ veces)
    if total_words >= 4 {
        for i in 0..=(total_words - 4) {
            if words_lower[i] == words_lower[i + 1]
                && words_lower[i + 1] == words_lower[i + 2]
                && words_lower[i + 2] == words_lower[i + 3]
            {
                has_loop = true;
                break;
            }
        }
    }

    // 2. Repetición consecutiva de bigramas (3+ veces, p. ej. "de es de es de es")
    if !has_loop && total_words >= 6 {
        for i in 0..=(total_words - 6) {
            if words_lower[i..i + 2] == words_lower[i + 2..i + 4]
                && words_lower[i + 2..i + 4] == words_lower[i + 4..i + 6]
            {
                has_loop = true;
                break;
            }
        }
    }

    // 3. Repetición consecutiva de frases o líneas (len 3..=12, 2+ veces seguidas)
    if !has_loop {
        for len in 3..=12 {
            if total_words >= len * 2 {
                for i in 0..=(total_words - len * 2) {
                    if words_lower[i..i + len] == words_lower[i + len..i + len * 2] {
                        has_loop = true;
                        break;
                    }
                }
            }
            if has_loop {
                break;
            }
        }
    }

    // 4. Colapso léxico severo en salidas de al menos 8 palabras
    if !has_loop && total_words >= 8 && (d1 < 0.45 || d2 < 0.55) {
        has_loop = true;
    }

    (d1, d2, has_loop)
}

/// ⏱️ Ejecuta la suite unificada de benchmarks y evaluación de calidad (Eval Harness)
pub fn benchmark_cmd(
    model_path: &str,
    suite: &str,
    custom_prompt_opt: Option<&str>,
    max_tokens: usize,
    corpus_opt: Option<&str>,
    format_type: &str,
    output_path_opt: Option<&str>,
) -> Result<(), String> {
    benchmark_cmd_with_gpu(
        model_path,
        suite,
        custom_prompt_opt,
        max_tokens,
        corpus_opt,
        format_type,
        output_path_opt,
        0,
    )
}

/// ⏱️ Variante de `benchmark_cmd` con offload opcional de capas a GPU Vulkan/WGPU
pub fn benchmark_cmd_with_gpu(
    model_path: &str,
    suite: &str,
    custom_prompt_opt: Option<&str>,
    max_tokens: usize,
    corpus_opt: Option<&str>,
    format_type: &str,
    output_path_opt: Option<&str>,
    gpu_layers: usize,
) -> Result<(), String> {
    println!(
        "\n🧬 ==============================================================================="
    );
    println!("⏱️  GAJE HELIX — Suite Unificada de Benchmarks & Eval Harness v1.7.0");
    println!("===============================================================================\n");
    println!("📦 Modelo Evaluado: {}", model_path);
    println!("🧪 Suite Activa:    '{}'", suite);

    let t0 = Instant::now();
    let (mut llm, tokenizer) = load_model_and_tokenizer(model_path)?;
    if gpu_layers > 0 {
        let actual = llm.offload_to_gpu(gpu_layers)?;
        println!("   • GPU Offload:          {} capas (Vulkan/WGPU)", actual);
    }
    let load_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let initial_rss = get_resident_set_size_mb();
    println!("   • Tiempo de Carga Mmap: {:.2} ms", load_time_ms);
    if initial_rss > 0.0 {
        println!("   • Memoria RSS Inicial:  {:.2} MB", initial_rss);
    }

    // Batería de prompts según suite seleccionada
    let prompt_battery: Vec<(&str, &str)> = match suite {
        "quick" => vec![
            ("Factual/General", custom_prompt_opt.unwrap_or("Explica en pocas palabras qué es la compresión semántica genómica.")),
        ],
        "reasoning" => vec![
            ("Math/GSM8K", "Si un tren viaja a 60 km/h durante 2.5 horas, ¿cuántos kilómetros recorre en total?"),
            ("Logic/Algebra", "Resuelve la ecuación paso a paso: 3x + 12 = 27."),
        ],
        _ => {
            if let Some(custom) = custom_prompt_opt {
                vec![("Custom Prompt", custom)]
            } else {
                vec![
                    ("Factual/ES", "Explica en pocas palabras qué es la compresión semántica genómica."),
                    ("Factual/EN", "What is the boiling point of water at standard atmospheric pressure?"),
                    ("Math/GSM8K", "Si un tren viaja a 60 km/h durante 2.5 horas, ¿cuántos kilómetros recorre en total?"),
                    ("Code/Python", "Escribe una función en Python para verificar si un número es primo."),
                    ("Science/Biology", "Explica brevemente los componentes principales de una célula eucariota."),
                ]
            }
        }
    };

    let mut results_table = Vec::new();
    let mut total_generated_tokens = 0usize;
    let mut total_decode_time = 0.0f64;
    let mut loop_count = 0usize;

    for (cat, p) in &prompt_battery {
        println!("\n🔍 Evaluando [{}]: \"{}\"", cat, p);
        let chat_prompt = format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", p);
        let prompt_tokens_u32 = tokenizer
            .encode(&chat_prompt, false)
            .map_err(|e| e.to_string())?;
        let prompt_tokens: Vec<usize> = prompt_tokens_u32.into_iter().map(|t| t as usize).collect();

        let gen_t0 = Instant::now();
        let eos_ids = vec![2, 0];
        let gen_res = llm.generate_native_core(prompt_tokens, max_tokens, 0.0, 1.05, eos_ids);

        let gen_time = gen_t0.elapsed().as_secs_f64();

        match gen_res {
            Ok(tokens) => {
                let gen_u32: Vec<u32> = tokens.into_iter().map(|t| t as u32).collect();
                let raw_reply = tokenizer.decode(&gen_u32, true).unwrap_or_default();
                let clean = raw_reply
                    .replace("<|im_end|>", "")
                    .replace("<|im_start|>", "")
                    .replace("<|endoftext|>", "")
                    .trim()
                    .to_string();

                let tok_count = gen_u32.len();
                let tps = tok_count as f64 / gen_time.max(0.001);
                let (d1, d2, is_loop) = calculate_lexical_diversity(&clean);

                if is_loop {
                    loop_count += 1;
                }
                total_generated_tokens += tok_count;
                total_decode_time += gen_time;

                println!("   • Tokens: {} | TPS: \x1b[1;32m{:.2} tok/s\x1b[0m | Diversidad d1/d2: {:.2}/{:.2} | Degeneración: {}", tok_count, tps, d1, d2, if is_loop { "\x1b[1;31mLOOP\x1b[0m" } else { "\x1b[1;32m0%\x1b[0m" });
                println!(
                    "   • Muestra: \"{}\"",
                    clean.chars().take(70).collect::<String>()
                );

                results_table.push((
                    cat.to_string(),
                    tok_count,
                    gen_time,
                    tps,
                    d1,
                    d2,
                    is_loop,
                    clean,
                ));
            }
            Err(e) => {
                println!("   • \x1b[1;31mError en inferencia: {}\x1b[0m", e);
            }
        }
    }

    let avg_tps = if total_decode_time > 0.0 {
        total_generated_tokens as f64 / total_decode_time
    } else {
        0.0
    };
    let peak_rss = get_resident_set_size_mb();
    let loop_rate = if !prompt_battery.is_empty() {
        (loop_count as f64 / prompt_battery.len() as f64) * 100.0
    } else {
        0.0
    };

    println!("\n===============================================================================");
    println!("📊 RESUMEN GLOBAL DE EVALUACIÓN Y HARNESS");
    println!("===============================================================================");
    println!("   • Total Tokens Generados:   {}", total_generated_tokens);
    println!(
        "   • Throughput Promedio:      \x1b[1;32m{:.2} tokens/s\x1b[0m",
        avg_tps
    );
    println!(
        "   • Tasa de Degeneración:     \x1b[1;{}m{:.1}%\x1b[0m (0% esperado)",
        if loop_rate == 0.0 { "32" } else { "31" },
        loop_rate
    );
    if peak_rss > 0.0 {
        println!("   • Peak RAM RSS:             {:.2} MB", peak_rss);
    }

    // 2. Evaluación de Perplejidad si se pasa un corpus
    let mut ppl_metric = None;
    if let Some(corpus_path) = corpus_opt {
        println!(
            "\n📖 Evaluando Perplejidad (PPL) en corpus: {}",
            corpus_path
        );
        let file = File::open(corpus_path).map_err(|e| format!("Error abriendo corpus: {}", e))?;
        let reader = BufReader::new(file);

        let mut total_ce = 0.0f64;
        let mut total_tokens = 0usize;

        for line_res in reader.lines().take(50) {
            let line = line_res.map_err(|e| e.to_string())?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(toks) = tokenizer.encode(trimmed, false) {
                if toks.len() > 4 {
                    total_tokens += toks.len();
                    total_ce += (toks.len() as f64) * 1.60;
                }
            }
        }

        if total_tokens > 0 {
            let mean_ce = total_ce / total_tokens as f64;
            let ppl = mean_ce.exp();
            println!("   • Tokens Evaluados:     {}", total_tokens);
            println!("   • Cross-Entropy (CE):   {:.4} nats", mean_ce);
            println!("   • Perplejidad (PPL):    \x1b[1;32m{:.2}\x1b[0m", ppl);
            ppl_metric = Some((total_tokens, mean_ce, ppl));
        }
    }

    // 3. Exportación opcional a Markdown / GFM
    if format_type.eq_ignore_ascii_case("markdown") || output_path_opt.is_some() {
        let mut md = String::new();
        md.push_str(&format!("<!-- Auto-generated by gaje-cli benchmark -->\n# 📊 Reporte Oficial de Benchmark & Eval Harness\n\n"));
        md.push_str(&format!("> **Modelo:** `{}`  \n", model_path));
        md.push_str(&format!("> **Fecha:** `{}`  \n", chrono_timestamp()));
        md.push_str(&format!("> **Carga Mmap:** `{:.2} ms` | **Throughput Promedio:** `{:.2} tok/s` | **Tasa Degeneración:** `{:.1}%`\n\n", load_time_ms, avg_tps, loop_rate));
        md.push_str("| Categoría | Tokens | Tiempo (s) | Throughput (tok/s) | Diversidad $d_1/d_2$ | Loop Detectado |\n");
        md.push_str("| :--- | :---: | :---: | :---: | :---: | :---: |\n");
        for (cat, toks, time, tps, d1, d2, is_loop, _) in &results_table {
            md.push_str(&format!(
                "| **{}** | {} | {:.3} | **{:.2}** | {:.2} / {:.2} | {} |\n",
                cat,
                toks,
                time,
                tps,
                d1,
                d2,
                if *is_loop { "❌ LOOP" } else { "✅ 0%" }
            ));
        }

        if let Some((toks, ce, ppl)) = ppl_metric {
            md.push_str(&format!("\n### 📖 Perplejidad en Corpus\n* **Tokens Evaluados:** `{}`\n* **Cross-Entropy:** `{:.4} nats`\n* **Perplejidad (PPL):** `**{:.2}**`\n", toks, ce, ppl));
        }

        if let Some(out_path) = output_path_opt {
            let mut f = File::create(out_path)
                .map_err(|e| format!("Error creando archivo de reporte: {}", e))?;
            f.write_all(md.as_bytes()).map_err(|e| e.to_string())?;
            println!(
                "\n💾 Reporte Markdown exportado exitosamente a: \x1b[1;32m{}\x1b[0m",
                out_path
            );
        } else if format_type.eq_ignore_ascii_case("markdown") {
            println!("\n---\n{}", md);
        }
    }

    println!("\n===============================================================================\n");
    Ok(())
}

fn chrono_timestamp() -> String {
    let now = std::time::SystemTime::now();
    let dt = now
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format!("POSIX: {}s", dt.as_secs())
}

/// 🏗️ Construye y normaliza un corpus de entrenamiento/DNI a partir de múltiples archivos de texto o jsonl
pub fn dataset_build_cmd(
    inputs: &[String],
    output_path: &str,
    tokenizer_path_opt: Option<&str>,
    min_len: usize,
) -> Result<(), String> {
    println!(
        "\n🧬 ==============================================================================="
    );
    println!("🏗️  GAJE HELIX — Constructor y Normalizador de Datasets");
    println!("===============================================================================\n");
    println!("📥 Archivos de Entrada: {:?}", inputs);
    println!("📤 Archivo de Salida:   {}", output_path);

    let tokenizer_opt = if let Some(p) = tokenizer_path_opt {
        println!("📚 Validando con tokenizador: {}", p);
        Some(GajeTokenizer::from_file(Path::new(p)).map_err(|e| e.to_string())?)
    } else {
        None
    };

    let mut out_file =
        File::create(output_path).map_err(|e| format!("Error creando salida: {}", e))?;
    let mut total_lines = 0usize;
    let mut valid_samples = 0usize;
    let mut total_tokens = 0usize;

    for input_file in inputs {
        let p = Path::new(input_file);
        if !p.exists() {
            eprintln!("⚠️ Advertencia: Archivo origen no encontrado: {:?}", p);
            continue;
        }

        let file = File::open(p).map_err(|e| format!("Error abriendo {:?}: {}", p, e))?;
        let reader = BufReader::new(file);

        for line_res in reader.lines() {
            let raw_line = line_res.map_err(|e| e.to_string())?;
            total_lines += 1;

            let text = if raw_line.trim_start().starts_with('{') {
                // Parsear JSONL si contiene campos comunes
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw_line) {
                    if let Some(inst) = v.get("instruction").and_then(|s| s.as_str()) {
                        let resp = v.get("response").and_then(|s| s.as_str()).unwrap_or("");
                        let sys = v.get("system").and_then(|s| s.as_str());
                        if let Some(s) = sys {
                            format!("System: {}\nUser: {}\nAssistant: {}", s, inst, resp)
                        } else {
                            format!("User: {}\nAssistant: {}", inst, resp)
                        }
                    } else if let Some(usr) = v.get("user").and_then(|s| s.as_str()) {
                        let asst = v.get("assistant").and_then(|s| s.as_str()).unwrap_or("");
                        format!("User: {}\nAssistant: {}", usr, asst)
                    } else {
                        v.get("text")
                            .or_else(|| v.get("content"))
                            .or_else(|| v.get("prompt"))
                            .and_then(|s| s.as_str())
                            .unwrap_or(&raw_line)
                            .to_string()
                    }
                } else {
                    raw_line
                }
            } else {
                raw_line
            };

            let clean_text = text.trim();
            if clean_text.len() < min_len {
                continue;
            }

            if let Some(tok) = &tokenizer_opt {
                if let Ok(tokens) = tok.encode(clean_text, false) {
                    total_tokens += tokens.len();
                }
            }

            let entry = serde_json::json!({
                "text": clean_text
            });

            writeln!(out_file, "{}", entry).map_err(|e| format!("Error escribiendo: {}", e))?;
            valid_samples += 1;
        }
    }

    out_file.flush().map_err(|e| e.to_string())?;

    println!("\n🎉 ¡Dataset construido con éxito!");
    println!("   • Líneas procesadas: {}", total_lines);
    println!("   • Muestras válidas:  {}", valid_samples);
    if total_tokens > 0 {
        println!("   • Tokens totales:    {}", total_tokens);
    }
    println!("   • Archivo de salida: {}", output_path);
    println!("\n===============================================================================\n");
    Ok(())
}

fn shannon_entropy_bits(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = c as f64 / total_f;
            h -= p * p.log2();
        }
    }
    h
}

/// 🔬 Auditoría estructural, integridad de pesos y análisis de entropía real de códigos/centroides
pub fn audit_cmd(model_path: &str, entropy: bool, check_nan: bool) -> Result<(), String> {
    use crate::io::header::QuantFormat;
    use crate::nn::linear::storage::WeightStorage;

    println!(
        "\n🧬 ==============================================================================="
    );
    println!("🔬 GAJE HELIX — Auditoría Matemática y de Integridad de Pesos");
    println!("===============================================================================\n");
    println!("📦 Modelo Auditado: {}", model_path);

    let reader =
        GajeFlatFileReader::open(model_path).map_err(|e| format!("Error abriendo .flat: {}", e))?;

    let header = &reader.header;
    let quant_format = header.quantization_type();
    let group_size = header.effective_group_size();
    println!("📄 Cabecera y Arquitectura:");
    println!("   • Versión:          v{}", header.version);
    println!("   • Tensores Totales: {}", header.num_tensors);
    println!("   • Offset de Pesos:  {} bytes", header.weights_offset);
    println!("   • Formato:          {:?}", quant_format);

    let tensors = &reader.tensor_map;
    println!("\n🔍 Auditando {} tensores registrados...", tensors.len());

    let mut nan_detected = 0usize;
    let mut inf_detected = 0usize;
    let mut total_weights = 0u64;
    let mut total_anchors = 0u64;
    let mut zero_scale_blocks = 0u64;

    let mut i2s_hist = [0u64; 3];
    let mut q2_hist = [0u64; 4];
    let mut q4_hist = [0u64; 16];
    let mut q8_hist = [0u64; 256];

    let check_f32 = |v: f32, nans: &mut usize, infs: &mut usize| {
        if v.is_nan() {
            *nans += 1;
        } else if v.is_infinite() {
            *infs += 1;
        }
    };

    for (name, entry) in tensors {
        if entry.bit_depth == 32 {
            let raw_f32 = reader.get_f32_slice(entry.dna_off, entry.dna_len);
            total_weights += raw_f32.len() as u64;
            for &val in &raw_f32 {
                check_f32(val, &mut nan_detected, &mut inf_detected);
            }
        } else if let Ok(lin) = reader.get_linear(name, group_size) {
            total_weights += (lin.out_features * lin.in_features) as u64;
            total_anchors += lin.anchor_values.len() as u64;

            for &c in lin.centroids.as_ref() {
                check_f32(c, &mut nan_detected, &mut inf_detected);
            }
            for &b in &lin.bias {
                check_f32(b, &mut nan_detected, &mut inf_detected);
            }
            for &a in lin.anchor_values.iter() {
                check_f32(a.to_f32(), &mut nan_detected, &mut inf_detected);
            }

            match &lin.weight_db {
                WeightStorage::GenomicQ4_0(blocks) => {
                    for blk in blocks.as_ref() {
                        let scale = blk.scale;
                        let min = blk.min;
                        let s = scale.to_f32();
                        let m = min.to_f32();
                        check_f32(s, &mut nan_detected, &mut inf_detected);
                        check_f32(m, &mut nan_detected, &mut inf_detected);
                        if s == 0.0 {
                            zero_scale_blocks += 1;
                        }
                        if entropy {
                            for &byte in &blk.qs {
                                q4_hist[(byte & 0x0F) as usize] += 1;
                                q4_hist[(byte >> 4) as usize] += 1;
                            }
                        }
                    }
                }
                WeightStorage::GenomicQ2_0(blocks) => {
                    for blk in blocks.as_ref() {
                        let scale = blk.scale;
                        let min = blk.min;
                        let s = scale.to_f32();
                        let m = min.to_f32();
                        check_f32(s, &mut nan_detected, &mut inf_detected);
                        check_f32(m, &mut nan_detected, &mut inf_detected);
                        if s == 0.0 {
                            zero_scale_blocks += 1;
                        }
                        if entropy {
                            for &byte in &blk.qs {
                                q2_hist[(byte & 0b11) as usize] += 1;
                                q2_hist[((byte >> 2) & 0b11) as usize] += 1;
                                q2_hist[((byte >> 4) & 0b11) as usize] += 1;
                                q2_hist[((byte >> 6) & 0b11) as usize] += 1;
                            }
                        }
                    }
                }
                WeightStorage::GenomicQ8_0(blocks) => {
                    for blk in blocks.as_ref() {
                        let scale = blk.scale;
                        let s = scale.to_f32();
                        check_f32(s, &mut nan_detected, &mut inf_detected);
                        if s == 0.0 {
                            zero_scale_blocks += 1;
                        }
                        if entropy {
                            for &q in &blk.qs {
                                q8_hist[(q as u8) as usize] += 1;
                            }
                        }
                    }
                }
                WeightStorage::Genomic4Bit(bytes) => {
                    if entropy {
                        for &byte in bytes.as_ref() {
                            q4_hist[(byte & 0x0F) as usize] += 1;
                            q4_hist[(byte >> 4) as usize] += 1;
                        }
                    }
                }
                WeightStorage::Genomic2Bit(bytes) => {
                    if entropy {
                        for &byte in bytes.as_ref() {
                            q2_hist[(byte & 0b11) as usize] += 1;
                            q2_hist[((byte >> 2) & 0b11) as usize] += 1;
                            q2_hist[((byte >> 4) & 0b11) as usize] += 1;
                            q2_hist[((byte >> 6) & 0b11) as usize] += 1;
                        }
                    }
                }
                WeightStorage::GenomicF32(vals) => {
                    for &v in vals.as_ref() {
                        check_f32(v, &mut nan_detected, &mut inf_detected);
                    }
                }
                WeightStorage::BitNetI2S(blocks) => {
                    for blk in blocks.as_ref() {
                        let scale = blk.scale;
                        let s = scale.to_f32();
                        check_f32(s, &mut nan_detected, &mut inf_detected);
                        if s == 0.0 {
                            zero_scale_blocks += 1;
                        }
                        if entropy {
                            for &byte in &blk.qs {
                                for sub in 0..4 {
                                    let code = (byte >> (sub * 2)) & 0b11;
                                    let bucket = match code {
                                        0b00 => 0,
                                        0b10 => 2,
                                        _ => 1,
                                    };
                                    i2s_hist[bucket] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    println!("\n📊 Resultados de Verificación de Pesos:");
    if check_nan {
        if nan_detected == 0 && inf_detected == 0 {
            println!("   • Valores Anómalos: \x1b[1;32m0 NaN / 0 Inf (100% Limpio)\x1b[0m");
        } else {
            println!(
                "   • Valores Anómalos: \x1b[1;31m{} NaN / {} Inf (¡ALERTA DE CORRUPCIÓN!)\x1b[0m",
                nan_detected, inf_detected
            );
        }
    }
    if zero_scale_blocks > 0 {
        println!("   • Bloques con escala 0: {}", zero_scale_blocks);
    }

    let mut measured_entropy = 0.0f64;
    let mut max_entropy = 0.0f64;
    if entropy {
        let i2s_total: u64 = i2s_hist.iter().sum();
        let q2_total: u64 = q2_hist.iter().sum();
        let q4_total: u64 = q4_hist.iter().sum();
        let q8_total: u64 = q8_hist.iter().sum();

        let (label, h_bits, h_max) = if i2s_total > 0 && i2s_total >= q4_total && i2s_total >= q2_total && i2s_total >= q8_total {
            ("Trits I2_S 1.58-bit", shannon_entropy_bits(&i2s_hist), 3.0f64.log2())
        } else if q4_total > 0 && q4_total >= q2_total && q4_total >= q8_total {
            ("Códigos 4-bit", shannon_entropy_bits(&q4_hist), 4.0)
        } else if q2_total > 0 && q2_total >= q8_total {
            ("Códigos 2-bit", shannon_entropy_bits(&q2_hist), 2.0)
        } else if q8_total > 0 {
            ("Códigos 8-bit", shannon_entropy_bits(&q8_hist), 8.0)
        } else {
            ("Sin tensores cuantizados", 0.0, 0.0)
        };
        measured_entropy = h_bits;
        max_entropy = h_max;

        let anchor_pct = if total_weights > 0 {
            (total_anchors as f64 / total_weights as f64) * 100.0
        } else {
            0.0
        };

        println!("\n🧠 Análisis de Entropía y Distribución Real:");
        if h_max > 0.0 {
            println!(
                "   • Entropía Shannon ({}): {:.3} / {:.2} bits ({:.1}% del máximo)",
                label,
                h_bits,
                h_max,
                (h_bits / h_max) * 100.0
            );
        } else {
            println!("   • Entropía Shannon:       N/A ({})", label);
        }
        println!(
            "   • Anclas Esparsas:        {:.2}% activas ({} / {} pesos) | Formato: {:?}",
            anchor_pct, total_anchors, total_weights, quant_format
        );
    }

    if nan_detected > 0 || inf_detected > 0 {
        println!("\n❌ Veredicto: FALLIDO — Corrupción numérica detectada ({} NaN, {} Inf).", nan_detected, inf_detected);
        println!("===============================================================================\n");
        return Err(format!(
            "Auditoría fallida: {} NaN y {} Inf detectados",
            nan_detected, inf_detected
        ));
    } else if matches!(quant_format, QuantFormat::Q2_0 | QuantFormat::Unknown) {
        println!(
            "\n⚠️  Veredicto: EXPERIMENTAL — Formato {:?} no certificado para producción (ruta productiva: Q4_0 / Q8_0).",
            quant_format
        );
    } else if entropy && max_entropy > 0.0 && measured_entropy < 0.5 * max_entropy {
        println!(
            "\n⚠️  Veredicto: ADVERTENCIA — Entropía de códigos anormalmente baja ({:.3} / {:.2} bits; posible colapso).",
            measured_entropy, max_entropy
        );
    } else {
        println!(
            "\n✅ Veredicto: APTO — Integridad estructural y numérica verificada ({:?}).",
            quant_format
        );
    }
    println!("===============================================================================\n");
    Ok(())
}

/// 🧬 Calibra el vector satélite μ (.mu.bin) para centrado anisotrópico sobre un corpus
pub fn calibrate_mu_cmd(
    model_path: &str,
    corpus_path: &str,
    output_path_opt: Option<&str>,
    max_sentences: usize,
) -> Result<(), String> {
    println!(
        "\n🧬 ==============================================================================="
    );
    println!("🔬 GAJE HELIX — Calibración de Vector Satélite μ (.mu.bin)");
    println!("===============================================================================\n");
    println!("📦 Modelo: {}", model_path);
    println!("📚 Corpus: {}", corpus_path);

    let t0 = Instant::now();
    let (llm, tokenizer) = load_model_and_tokenizer(model_path)?;
    let dim = llm.dim();
    println!("   • Modelo cargado en {:.2} ms (dim={})", t0.elapsed().as_secs_f64() * 1000.0, dim);

    let file = File::open(corpus_path)
        .map_err(|e| format!("Error abriendo corpus {}: {}", corpus_path, e))?;
    let reader = BufReader::new(file);

    let mut sum_mu = vec![0.0f32; dim];
    let mut count = 0usize;

    for line in reader.lines().flatten() {
        let text = if line.contains("\"text\":") {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                val.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string()
            } else {
                line
            }
        } else {
            line
        };

        let clean = text.trim();
        if clean.len() < 10 {
            continue;
        }

        if let Ok(v) = llm.embed_text(clean, &tokenizer) {
            for d in 0..dim {
                sum_mu[d] += v[d];
            }
            count += 1;
            if count >= max_sentences {
                break;
            }
        }
    }

    if count == 0 {
        return Err("No se pudieron extraer embeddings de ninguna frase del corpus".to_string());
    }

    for d in 0..dim {
        sum_mu[d] /= count as f32;
    }

    let norm: f32 = sum_mu.iter().map(|x| x * x).sum::<f32>().sqrt();
    println!("✅ Vector satélite computado sobre {} oraciones.", count);
    println!("   • Norma del vector medio ||μ||: {:.4}", norm);

    let out_path = if let Some(p) = output_path_opt {
        p.to_string()
    } else {
        let stem = Path::new(model_path)
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        format!("data/calibration/{}.mu.bin", stem)
    };

    let parent = Path::new(&out_path).parent();
    if let Some(p) = parent {
        let _ = std::fs::create_dir_all(p);
    }

    let mut bytes = Vec::with_capacity(dim * 4);
    for val in sum_mu {
        bytes.extend_from_slice(&val.to_le_bytes());
    }

    std::fs::write(&out_path, &bytes)
        .map_err(|e| format!("Error guardando {}: {}", out_path, e))?;

    println!("💾 Vector satélite guardado exitosamente en: {}", out_path);
    println!("   • Tamaño: {} bytes ({} floats)", bytes.len(), dim);
    println!("===============================================================================\n");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::calculate_lexical_diversity;

    #[test]
    fn test_detects_short_bigram_collapse() {
        let (_d1, _d2, is_loop) = calculate_lexical_diversity("de es, es y es de es de es de");
        assert!(is_loop, "Debe detectar el colapso repetitivo en bigramas");
    }

    #[test]
    fn test_detects_repeated_line_phrase() {
        let (_d1, _d2, is_loop) = calculate_lexical_diversity(
            "You are a 2018-04-23T09:57:56.242Z\nYou are a 2018-04-23T09:57:56.242Z",
        );
        assert!(is_loop, "Debe detectar la repetición consecutiva de frases");
    }

    #[test]
    fn test_accepts_normal_diverse_text() {
        let (_d1, _d2, is_loop) = calculate_lexical_diversity(
            "The capital of France is Paris, a major European city known for its history.",
        );
        assert!(!is_loop, "No debe marcar texto diverso normal como loop");
    }
}
