// =============================================================================
// load — load_genomic_llm: construcción del modelo genómico completo
// =============================================================================
use super::GGUFLoader;
use crate::io::config::ModelConfig;
use crate::io::gguf::types::GGMLType;
use crate::nn::{GenomicAttention, GenomicLLM, RustGenomicBlock};

#[derive(Debug, Clone)]
pub struct TensorFidelityEntry {
    pub name: String,
    pub category: String,
    pub src_type: String,
    pub dst_bits: u8,
    pub rmse: f32,
    pub cos_sim: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct GgufExportOptions {
    pub bit_depth: usize,
    pub lm_head_bit_depth: Option<usize>,
    pub preserve_high_prec: bool,
    pub collect_report: bool,
}

impl GGUFLoader {
    pub fn load_genomic_llm(
        &self,
        config: ModelConfig,
        anchor_threshold: f32,
    ) -> std::io::Result<GenomicLLM> {
        self.load_genomic_llm_q(config, anchor_threshold, 4)
    }

    pub fn load_genomic_llm_q(
        &self,
        config: ModelConfig,
        anchor_threshold: f32,
        bit_depth: usize,
    ) -> std::io::Result<GenomicLLM> {
        self.load_genomic_llm_q_selective(config, anchor_threshold, bit_depth, None)
    }

    pub fn load_genomic_llm_q_selective(
        &self,
        config: ModelConfig,
        anchor_threshold: f32,
        bit_depth: usize,
        lm_head_bit_depth: Option<usize>,
    ) -> std::io::Result<GenomicLLM> {
        let opts = GgufExportOptions {
            bit_depth,
            lm_head_bit_depth,
            preserve_high_prec: false,
            collect_report: false,
        };
        let (llm, _) = self.load_genomic_llm_with_options(config, anchor_threshold, opts)?;
        Ok(llm)
    }

    fn tensor_is_high_prec_source(&self, name: &str) -> bool {
        self.reader
            .tensors
            .get(name)
            .map(|info| {
                matches!(
                    info.tensor_type,
                    GGMLType::Q6_K
                        | GGMLType::Q8_0
                        | GGMLType::F16
                        | GGMLType::BF16
                        | GGMLType::F32
                )
            })
            .unwrap_or(false)
    }

    fn effective_layer_bit_depth(
        &self,
        name: &str,
        layer_idx: usize,
        n_blocks: usize,
        is_sensitive_proj: bool,
        has_mixed_low_prec: bool,
        opts: GgufExportOptions,
    ) -> usize {
        if !opts.preserve_high_prec || opts.bit_depth != 4 {
            return opts.bit_depth;
        }
        let is_edge_layer = layer_idx == 0 || layer_idx + 1 == n_blocks;
        if self.tensor_is_high_prec_source(name)
            && (has_mixed_low_prec || (is_edge_layer && is_sensitive_proj))
        {
            8
        } else {
            opts.bit_depth
        }
    }

    pub fn load_genomic_llm_with_options(
        &self,
        config: ModelConfig,
        anchor_threshold: f32,
        opts: GgufExportOptions,
    ) -> std::io::Result<(GenomicLLM, Vec<TensorFidelityEntry>)> {
        let block_size = 32;
        let bit_depth = opts.bit_depth;
        let lm_head_bit_depth = opts.lm_head_bit_depth;
        let mut report: Vec<TensorFidelityEntry> = Vec::new();

        // Detecta si el GGUF es de cuantización mixta (contiene tensores Q4_*/Q5_*)
        let has_mixed_low_prec = self.reader.tensors.values().any(|info| {
            matches!(
                info.tensor_type,
                GGMLType::Q4_0 | GGMLType::Q4_1 | GGMLType::Q5_0 | GGMLType::Q5_1 | GGMLType::Q4_K
            )
        });

        // Detectar si los pesos de entrada y salida están unidos (Tied Weights)
        let has_output_weight = self.reader.tensors.contains_key("output.weight");

        // Embeddings en Q8_0 (o 2-bit si el organismo es 2-bit) para preservar vocabulario sin inflar el archivo
        let embd_bit_depth = if bit_depth == 2 { 2 } else { 8 };
        let embd_threshold = if has_output_weight {
            -1.0
        } else {
            anchor_threshold
        };

        println!(
            "   • Genomizando embeddings (token_embd) en {} bits...",
            embd_bit_depth
        );
        let embd_dna = self.genomize_tensor(
            "token_embd.weight",
            block_size,
            embd_threshold,
            false,
            0,
            0,
            None,
            embd_bit_depth,
        )?;
        if opts.collect_report {
            if let Ok((src_type, rmse, cos_sim)) =
                self.evaluate_tensor_fidelity("token_embd.weight", &embd_dna, false, 0, 0, 64)
            {
                report.push(TensorFidelityEntry {
                    name: "token_embd.weight".to_string(),
                    category: "token_embd".to_string(),
                    src_type,
                    dst_bits: embd_dna.bit_depth(),
                    rmse,
                    cos_sim,
                });
            }
        }

        let mut blocks = Vec::new();
        let head_dim = config.n_embd / config.n_head;
        let mut preserved_count = 0usize;
        for i in 0..config.n_blocks {
            if i == 0 || (i + 1) % 4 == 0 || i + 1 == config.n_blocks {
                println!(
                    "   • Genomizando capa neuronal {}/{}...",
                    i + 1,
                    config.n_blocks
                );
            }
            let p = format!("blk.{}.", i);

            // Carga de Bias (Opcional en GGUF)
            let q_bias = self.load_f32_tensor_optional(&format!("{}attn_q.bias", p));
            let k_bias = self.load_f32_tensor_optional(&format!("{}attn_k.bias", p));
            let v_bias = self.load_f32_tensor_optional(&format!("{}attn_v.bias", p));
            let o_bias = self.load_f32_tensor_optional(&format!("{}attn_output.bias", p));

            let q_name = format!("{}attn_q.weight", p);
            let k_name = format!("{}attn_k.weight", p);
            let v_name = format!("{}attn_v.weight", p);
            let o_name = format!("{}attn_output.weight", p);

            let q_bits = self.effective_layer_bit_depth(
                &q_name,
                i,
                config.n_blocks,
                false,
                has_mixed_low_prec,
                opts,
            );
            let k_bits = self.effective_layer_bit_depth(
                &k_name,
                i,
                config.n_blocks,
                false,
                has_mixed_low_prec,
                opts,
            );
            let v_bits = self.effective_layer_bit_depth(
                &v_name,
                i,
                config.n_blocks,
                true,
                has_mixed_low_prec,
                opts,
            );
            let o_bits = self.effective_layer_bit_depth(
                &o_name,
                i,
                config.n_blocks,
                false,
                has_mixed_low_prec,
                opts,
            );

            let q_gen = self.genomize_tensor(
                &q_name,
                block_size,
                anchor_threshold,
                config.config.unpermute_weights,
                config.n_head,
                head_dim,
                q_bias,
                q_bits,
            )?;
            let k_gen = self.genomize_tensor(
                &k_name,
                block_size,
                anchor_threshold,
                config.config.unpermute_weights,
                config.n_head_kv,
                head_dim,
                k_bias,
                k_bits,
            )?;
            let v_gen = self.genomize_tensor(
                &v_name,
                block_size,
                anchor_threshold,
                false,
                0,
                0,
                v_bias,
                v_bits,
            )?;
            let o_gen = self.genomize_tensor(
                &o_name,
                block_size,
                anchor_threshold,
                false,
                0,
                0,
                o_bias,
                o_bits,
            )?;

            // FFN Tensors (Normalmente sin bias en Llama/SmolLM, pero Qwen puede tenerlos)
            let gate_bias = self.load_f32_tensor_optional(&format!("{}ffn_gate.bias", p));
            let up_bias = self.load_f32_tensor_optional(&format!("{}ffn_up.bias", p));
            let down_bias = self.load_f32_tensor_optional(&format!("{}ffn_down.bias", p));

            let gate_name = format!("{}ffn_gate.weight", p);
            let up_name = format!("{}ffn_up.weight", p);
            let down_name = format!("{}ffn_down.weight", p);

            let gate_bits = self.effective_layer_bit_depth(
                &gate_name,
                i,
                config.n_blocks,
                false,
                has_mixed_low_prec,
                opts,
            );
            let up_bits = self.effective_layer_bit_depth(
                &up_name,
                i,
                config.n_blocks,
                false,
                has_mixed_low_prec,
                opts,
            );
            let down_bits = self.effective_layer_bit_depth(
                &down_name,
                i,
                config.n_blocks,
                true,
                has_mixed_low_prec,
                opts,
            );

            for b in [
                q_bits, k_bits, v_bits, o_bits, gate_bits, up_bits, down_bits,
            ] {
                if b > bit_depth {
                    preserved_count += 1;
                }
            }

            let gate_gen = self.genomize_tensor(
                &gate_name,
                block_size,
                anchor_threshold,
                false,
                0,
                0,
                gate_bias,
                gate_bits,
            )?;
            let up_gen = self.genomize_tensor(
                &up_name,
                block_size,
                anchor_threshold,
                false,
                0,
                0,
                up_bias,
                up_bits,
            )?;
            let down_gen = self.genomize_tensor(
                &down_name,
                block_size,
                anchor_threshold,
                false,
                0,
                0,
                down_bias,
                down_bits,
            )?;

            if opts.collect_report {
                let specs: [(&str, &str, &crate::nn::GenomicLinear, bool, usize, usize); 7] = [
                    (
                        &q_name,
                        "attn_q",
                        &q_gen,
                        config.config.unpermute_weights,
                        config.n_head,
                        head_dim,
                    ),
                    (
                        &k_name,
                        "attn_k",
                        &k_gen,
                        config.config.unpermute_weights,
                        config.n_head_kv,
                        head_dim,
                    ),
                    (&v_name, "attn_v", &v_gen, false, 0, 0),
                    (&o_name, "attn_o", &o_gen, false, 0, 0),
                    (&gate_name, "ffn_gate", &gate_gen, false, 0, 0),
                    (&up_name, "ffn_up", &up_gen, false, 0, 0),
                    (&down_name, "ffn_down", &down_gen, false, 0, 0),
                ];
                for (tname, cat, lin, unp, nh, hd) in specs {
                    if let Ok((src_type, rmse, cos_sim)) =
                        self.evaluate_tensor_fidelity(tname, lin, unp, nh, hd, 32)
                    {
                        report.push(TensorFidelityEntry {
                            name: tname.to_string(),
                            category: cat.to_string(),
                            src_type,
                            dst_bits: lin.bit_depth(),
                            rmse,
                            cos_sim,
                        });
                    }
                }
            }

            let attn_norm = self.load_f32_tensor(&format!("{}attn_norm.weight", p))?;
            let ffn_norm = self.load_f32_tensor(&format!("{}ffn_norm.weight", p))?;
            let attn_sub_norm =
                self.load_f32_tensor_optional(&format!("{}attn_sub_norm.weight", p));
            let ffn_sub_norm = self.load_f32_tensor_optional(&format!("{}ffn_sub_norm.weight", p));
            let attn = GenomicAttention::new(
                config.n_head,
                config.n_head_kv,
                head_dim,
                attn_norm,
                config.eps,
                config.config.rope_base,
                config.config.rope_style.clone(),
            );
            let mut block = RustGenomicBlock::new(
                i,
                attn,
                q_gen,
                k_gen,
                v_gen,
                o_gen,
                gate_gen,
                up_gen,
                down_gen,
                ffn_norm,
                config.eps,
                config.config.ffn_act.clone(),
                config.config.use_genomic_norm,
                1.0,
                config.config.rna_threshold,
            );
            block.attn_sub_norm = attn_sub_norm;
            block.ffn_sub_norm = ffn_sub_norm;
            blocks.push(block);
        }
        let output_norm = self.load_f32_tensor("output_norm.weight")?;
        if preserved_count > 0 {
            println!(
                "   • Precisión mixta (--preserve-high-prec): {} proyecciones sensibles preservadas en Q8_0.",
                preserved_count
            );
        }

        let lm_head = if has_output_weight {
            let default_lm_bit =
                if opts.preserve_high_prec && self.tensor_is_high_prec_source("output.weight") {
                    8
                } else {
                    bit_depth
                };
            let lm_bit = lm_head_bit_depth.unwrap_or(default_lm_bit);
            println!(
                "   • Genomizando cabezal de salida (lm_head) con {} bits...",
                lm_bit
            );
            let lm_head_bias = self.load_f32_tensor_optional("output.bias");
            let lm = self.genomize_tensor(
                "output.weight",
                block_size,
                anchor_threshold,
                false,
                0,
                0,
                lm_head_bias,
                lm_bit,
            )?;
            if opts.collect_report {
                if let Ok((src_type, rmse, cos_sim)) =
                    self.evaluate_tensor_fidelity("output.weight", &lm, false, 0, 0, 64)
                {
                    report.push(TensorFidelityEntry {
                        name: "output.weight".to_string(),
                        category: "lm_head".to_string(),
                        src_type,
                        dst_bits: lm.bit_depth(),
                        rmse,
                        cos_sim,
                    });
                }
            }
            lm
        } else {
            // Tied Weights: si lm_head_bit_depth difiere de embd_bit_depth, genomizar lm_head independientemente
            if let Some(lm_bit) = lm_head_bit_depth {
                if lm_bit != embd_bit_depth {
                    println!(
                        "   • Tied weights detectado: creando lm_head dedicado con {} bits...",
                        lm_bit
                    );
                    self.genomize_tensor(
                        "token_embd.weight",
                        block_size,
                        anchor_threshold,
                        false,
                        0,
                        0,
                        None,
                        lm_bit,
                    )?
                } else {
                    embd_dna.clone()
                }
            } else {
                embd_dna.clone()
            }
        };

        Ok((
            GenomicLLM {
                embeddings: embd_dna,
                blocks,
                output_norm,
                lm_head,
                eps: config.eps,
                k_wta_ratio: 0.50,
                topology: None,
                quantum_embeddings: None,
                gpu_layers: 0,
                use_gpu: false,
            },
            report,
        ))
    }
}
