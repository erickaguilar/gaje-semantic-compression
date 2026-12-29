// =============================================================================
// forward — Forwards, entrenamiento y generación de GenomicLLM
// =============================================================================
use crate::nn::llm::GenomicLLM;

impl GenomicLLM {
    #[inline]
    pub fn dim(&self) -> usize {
        self.output_norm.len()
    }

    #[inline]
    pub fn get_token_embedding(&self, token_id: usize) -> Result<Vec<f32>, String> {
        if let Some(ref qemb) = self.quantum_embeddings {
            let dim = qemb.codebook.dim;
            let mut out = vec![0.0f32; dim];
            qemb.get_embedding(token_id, &mut out);
            Ok(out)
        } else {
            self.embeddings.get_row_core(token_id)
        }
    }

    /// Extrae una representación semántica en R^D para un texto mediante Weighted Mean Pooling sobre los embeddings
    /// de tokens de entrada (sin ejecutar el transformer), excluyendo tokens especiales y atenuando palabras vacías.
    /// Delega a [`embed_text_weighted`](Self::embed_text_weighted) sin mapa IDF externo.
    pub fn embed_text(
        &self,
        text: &str,
        tokenizer: &crate::core::tokenizer::GajeTokenizer,
    ) -> Result<Vec<f32>, String> {
        self.embed_text_weighted(text, tokenizer, None)
    }

    /// Variante ponderada por IDF opcional para extracción de embeddings semánticos en R^D.
    /// Atenúa stopwords frecuentes (ES/EN), puntuación y aplica pesos de `idf_map` si se provee.
    pub fn embed_text_weighted(
        &self,
        text: &str,
        tokenizer: &crate::core::tokenizer::GajeTokenizer,
        idf_map: Option<&std::collections::HashMap<String, f32>>,
    ) -> Result<Vec<f32>, String> {
        let tokens_u32 = tokenizer.encode(text, false).map_err(|e| e.to_string())?;

        let stop_tokens = tokenizer.get_stop_tokens();
        let dim = self.dim();
        let mut sum_vec = vec![0.0f32; dim];
        let mut total_w = 0.0f32;

        let is_stopword = |w: &str| -> bool {
            w.is_empty()
                || w.chars().all(|c| !c.is_alphanumeric())
                || matches!(
                    w,
                    "de" | "la"
                        | "el"
                        | "en"
                        | "es"
                        | "y"
                        | "a"
                        | "un"
                        | "una"
                        | "unos"
                        | "unas"
                        | "con"
                        | "por"
                        | "para"
                        | "que"
                        | "del"
                        | "los"
                        | "las"
                        | "al"
                        | "lo"
                        | "su"
                        | "sus"
                        | "se"
                        | "no"
                        | "si"
                        | "como"
                        | "pero"
                        | "o"
                        | "u"
                        | "the"
                        | "is"
                        | "of"
                        | "and"
                        | "in"
                        | "to"
                        | "an"
                        | "or"
                        | "on"
                        | "at"
                        | "for"
                        | "it"
                        | "this"
                        | "that"
                        | "with"
                        | "by"
                        | "from"
                        | "as"
                        | "be"
                        | "are"
                        | "was"
                        | "were"
                )
        };

        for &tok_u32 in &tokens_u32 {
            let tok = tok_u32 as usize;
            // Omitir tokens especiales para no contaminar el vector de significado
            if stop_tokens.contains(&tok_u32) {
                continue;
            }
            let tok_str = tokenizer
                .decode(&[tok_u32], true)
                .unwrap_or_default()
                .trim()
                .to_lowercase();
            let base_w = if is_stopword(&tok_str) {
                0.10f32
            } else {
                1.0f32
            };
            let idf_w = idf_map
                .and_then(|m| m.get(&tok_str).copied())
                .unwrap_or(1.0f32);
            let w = base_w * idf_w;

            if let Ok(emb) = self.get_token_embedding(tok) {
                if emb.len() == dim {
                    let mut has_nan = false;
                    for &v in &emb {
                        if v.is_nan() || v.is_infinite() {
                            has_nan = true;
                            break;
                        }
                    }
                    if !has_nan {
                        for i in 0..dim {
                            sum_vec[i] += emb[i] * w;
                        }
                        total_w += w;
                    }
                }
            }
        }

        if total_w <= 0.0 {
            // Fallback a hash si el texto estaba vacío o solo contenía tokens especiales
            return Ok(crate::compute::island::IslandOrchestrator::vector_from_text(text, dim));
        }

        // L2 Normalización
        let mut norm_sq = 0.0f32;
        for i in 0..dim {
            sum_vec[i] /= total_w;
            norm_sq += sum_vec[i] * sum_vec[i];
        }
        let norm = norm_sq.sqrt().max(1e-8);
        for val in sum_vec.iter_mut() {
            *val /= norm;
        }

        Ok(sum_vec)
    }

    #[inline]
    pub fn forward_blocks_only(&mut self, token_id: usize) -> Result<(), String> {
        let pos = if self.blocks.is_empty() {
            0
        } else {
            self.blocks[0].attn.k_cache_len()
        };
        let mut h = self.get_token_embedding(token_id)?;
        for block in &mut self.blocks {
            h = block.forward_core(h, pos)?;
        }
        Ok(())
    }

    /// Ejecuta el forward de un token extrayendo las activaciones post-bloque de cada capa neuronal (R^D).
    #[inline]
    pub fn forward_token_with_diagnostics(
        &mut self,
        token_id: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let pos = if self.blocks.is_empty() {
            0
        } else {
            self.blocks[0].attn.k_cache_len()
        };
        let mut h = self.get_token_embedding(token_id)?;
        let mut layer_acts = Vec::with_capacity(self.blocks.len());
        for block in &mut self.blocks {
            h = block.forward_core(h, pos)?;
            layer_acts.push(h.clone());
        }
        Ok(layer_acts)
    }

    /// Procesa una secuencia de tokens y extrae el tensor de activaciones [T, L, D].
    pub fn extract_sequence_activations(
        &mut self,
        token_ids: &[usize],
        clear_cache: bool,
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        if clear_cache {
            self.clear_cache_core();
        }
        let mut seq_acts = Vec::with_capacity(token_ids.len());
        for &tid in token_ids {
            seq_acts.push(self.forward_token_with_diagnostics(tid)?);
        }
        Ok(seq_acts)
    }

    pub fn set_gpu_layers(&mut self, layers: usize) {
        self.gpu_layers = layers;
        self.use_gpu = layers > 0;
    }

    pub fn get_gpu_layers(&self) -> usize {
        self.gpu_layers
    }

    pub fn is_gpu_active(&self) -> bool {
        self.use_gpu && self.gpu_layers > 0
    }

    pub fn offload_to_gpu(&mut self, layers: usize) -> Result<usize, String> {
        let actual_layers = layers.min(self.blocks.len());
        self.set_gpu_layers(actual_layers);

        // Precarga y anclaje persistente de pesos en VRAM
        #[cfg(feature = "gpu")]
        {
            if let Some(ref pipes) = *crate::compute::gpu::pipeline::GLOBAL_GPU_PIPELINES {
                if let crate::nn::linear::WeightDatabase::GenomicF32(ref w) = self.lm_head.weight_db
                {
                    let mut cache = pipes.gemv_weights_cache.lock().map_err(|e| e.to_string())?;
                    let key = w.as_ptr() as usize;
                    if !cache.contains_key(&key) {
                        use wgpu::util::DeviceExt;
                        let buf = std::sync::Arc::new(pipes.ctx.device.create_buffer_init(
                            &wgpu::util::BufferInitDescriptor {
                                label: Some("LM Head Persistent VRAM Buffer"),
                                contents: bytemuck::cast_slice(w),
                                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            },
                        ));
                        cache.insert(
                            key,
                            (buf, self.lm_head.out_features, self.lm_head.in_features),
                        );
                        eprintln!(
                            "🎮 [VRAM Offload] LM Head ({:.1} MB) anclado en VRAM de {}",
                            (w.len() * 4) as f64 / (1024.0 * 1024.0),
                            pipes.ctx.info.device_name
                        );
                    }
                }
            }
        }

        Ok(actual_layers)
    }

    pub fn forward_core(&mut self, token_id: usize, clear_cache: bool) -> Result<Vec<f32>, String> {
        if clear_cache {
            self.clear_cache_core();
        }
        let pos = if self.blocks.is_empty() {
            0
        } else {
            self.blocks[0].attn.k_cache_len()
        };

        // Modulación granular para la capa de salida (usamos la última capa como referencia)
        let modulation = self
            .topology
            .as_ref()
            .map(|t| t.get_modulation_factors(self.blocks.len(), 2, 0.5));

        #[cfg(not(target_arch = "wasm32"))]
        let t_blocks_start = std::time::Instant::now();
        let mut h = self.get_token_embedding(token_id)?;
        for block in &mut self.blocks {
            h = block.forward_core(h, pos)?;
        }
        let h_norm = if self.is_gpu_active() {
            if let Some(gpu_norm) =
                crate::compute::gpu::pipeline::gpu_rms_norm(&h, &self.output_norm, self.eps)
            {
                gpu_norm
            } else {
                unsafe { crate::compute::kernels::rms_norm(&h, &self.output_norm, self.eps) }
            }
        } else {
            unsafe { crate::compute::kernels::rms_norm(&h, &self.output_norm, self.eps) }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let blocks_ms = t_blocks_start.elapsed().as_secs_f32() * 1000.0;

        let entropy = crate::compute::math::calculate_activation_entropy(&h_norm);
        let rna_threshold = if self.blocks.is_empty() {
            0.5
        } else {
            self.blocks[0].rna_threshold
        };
        let activate_rna = crate::compute::math::should_activate_rna(entropy, rna_threshold);

        if self.lm_head.out_features == 0 {
            return Err("LM Head out_features is 0!".to_string());
        }

        #[cfg(not(target_arch = "wasm32"))]
        let t_head_start = std::time::Instant::now();
        let mut logits = if self.is_gpu_active() {
            if let Some(gpu_logits) = self.lm_head.forward_gpu(&h_norm) {
                gpu_logits
            } else {
                self.lm_head
                    .forward_core(h_norm, modulation, activate_rna)?
            }
        } else {
            self.lm_head
                .forward_core(h_norm, modulation, activate_rna)?
        };
        #[cfg(not(target_arch = "wasm32"))]
        let head_ms = t_head_start.elapsed().as_secs_f32() * 1000.0;

        // Visual debug timing if enabled
        #[cfg(not(target_arch = "wasm32"))]
        if std::env::var("GAJE_PROFILE_VERBOSE").is_ok() {
            eprintln!(
                "⏱️ [Profiling Token] Transformer Blocks: {:.2} ms | LM Head: {:.2} ms",
                blocks_ms, head_ms
            );
        }

        // Filtrado K-WTA en Logits de Salida para mitigar ruido de 2-bits
        if self.k_wta_ratio > 0.0 && self.k_wta_ratio < 1.0 {
            let k = ((logits.len() as f32 * self.k_wta_ratio) as usize).max(1);
            crate::compute::kernels::lateral_inhibition_kwta(&mut logits, k);
        }

        Ok(logits)
    }

    pub fn load_topology_core(&mut self, path: &str) -> Result<(), String> {
        let topo = crate::io::loader::load_topology(path).map_err(|e| e.to_string())?;
        let shared_topo = std::sync::Arc::new(topo);
        self.topology = Some(shared_topo.clone());
        for block in &mut self.blocks {
            block.topology = Some(shared_topo.clone());
        }
        Ok(())
    }

    pub fn forward_with_hidden_core(
        &mut self,
        token_id: usize,
        clear_cache: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if clear_cache {
            self.clear_cache_core();
        }
        let pos = if self.blocks.is_empty() {
            0
        } else {
            self.blocks[0].attn.k_cache_len()
        };

        let modulation = self
            .topology
            .as_ref()
            .map(|t| t.get_modulation_factors(self.blocks.len(), 2, 0.5));

        let mut h = self.get_token_embedding(token_id)?;
        for block in &mut self.blocks {
            h = block.forward_core(h, pos)?;
        }
        let h_norm = unsafe { crate::compute::kernels::rms_norm(&h, &self.output_norm, self.eps) };

        let entropy = crate::compute::math::calculate_activation_entropy(&h_norm);
        let rna_threshold = if self.blocks.is_empty() {
            0.5
        } else {
            self.blocks[0].rna_threshold
        };
        let activate_rna = crate::compute::math::should_activate_rna(entropy, rna_threshold);

        let logits = self
            .lm_head
            .forward_core(h_norm.clone(), modulation, activate_rna)?;
        Ok((logits, h_norm))
    }

    pub fn forward_phase_gaje_core(
        &mut self,
        token_id: usize,
        k_wta: usize,
    ) -> Result<Vec<f32>, String> {
        let (_, h_norm) = self.forward_with_hidden_core(token_id, false)?;

        let modulation = self
            .topology
            .as_ref()
            .map(|t| t.get_modulation_factors(self.blocks.len(), 2, 0.5));

        let entropy = crate::compute::math::calculate_activation_entropy(&h_norm);
        let rna_threshold = if self.blocks.is_empty() {
            0.5
        } else {
            self.blocks[0].rna_threshold
        };
        let activate_rna = crate::compute::math::should_activate_rna(entropy, rna_threshold);

        let excitation = self
            .lm_head
            .forward_core(h_norm, modulation, activate_rna)?;

        let n_tokens = excitation.len();
        let max_excitation = excitation.iter().fold(0.0f32, |a, &b| a.max(b));
        let threshold = (max_excitation * 0.7).max(0.1);
        let mut candidates = Vec::with_capacity(n_tokens);
        for i in 0..n_tokens {
            let energy = excitation[i];
            if energy >= threshold {
                let intensity = 1.0 + (energy - threshold) / threshold;
                let excess_ratio = (energy - threshold) / threshold;
                let phase = if excess_ratio >= 1.0 {
                    0
                } else {
                    15 - (excess_ratio * 15.0) as u8
                };
                candidates.push((i, intensity, phase));
            }
        }
        candidates.sort_by(|a, b| {
            let res = a.2.cmp(&b.2);
            if res == std::cmp::Ordering::Equal {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            } else {
                res
            }
        });
        let mut resonance_logits = vec![-100.0f32; n_tokens];
        let num_winners = candidates.len().min(k_wta);
        for i in 0..num_winners {
            let (idx, intensity, phase) = candidates[i];
            let phase_score = (16 - phase) as f32;
            resonance_logits[idx] = intensity * phase_score;
        }
        Ok(resonance_logits)
    }

    pub fn clear_cache_core(&mut self) {
        for block in &mut self.blocks {
            block.clear_cache_core();
        }
    }

    pub fn truncate_cache_core(&mut self, new_len: usize) {
        for block in &mut self.blocks {
            block.truncate_cache_core(new_len);
        }
    }

    pub fn set_kv_quant(&mut self, mode: crate::nn::attention::KvCacheQuant) {
        for block in &mut self.blocks {
            block.attn.set_kv_quant(mode);
        }
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.attn.kv_cache_bytes()).sum()
    }

    /// Prefill inteligente con *Prefix Caching* (reutiliza el prefijo común más largo `LCP` en KV-Cache)
    /// y *Batched GEMM* (lotes de 8 tokens) para acelerar drásticamente el TTFT en prompts largos/multi-turno.
    /// Retorna `(logits_del_ultimo_token, tokens_reutilizados_lcp, tokens_evaluados)`.
    pub fn prefill_with_prefix_cache(
        &mut self,
        prompt_tokens: &[usize],
    ) -> Result<(Vec<f32>, usize, usize), String> {
        let n_prompt = prompt_tokens.len();
        if n_prompt == 0 {
            return Err("Prompt tokens cannot be empty".to_string());
        }

        let cached_len = self
            .blocks
            .first()
            .map(|b| b.attn.k_cache_len())
            .unwrap_or(0);
        let lcp = if let Some(b0) = self.blocks.first() {
            let max_prefix = n_prompt
                .saturating_sub(1)
                .min(cached_len)
                .min(b0.attn.cached_token_ids.len());
            let mut matched = 0usize;
            while matched < max_prefix
                && b0.attn.cached_token_ids[matched] == prompt_tokens[matched]
            {
                matched += 1;
            }
            matched
        } else {
            0
        };

        if lcp == 0 {
            self.clear_cache_core();
        } else if lcp < cached_len {
            self.truncate_cache_core(lcp);
        }

        // Prefill batched para prompt_tokens[lcp .. n_prompt - 1]
        let batch_slice = &prompt_tokens[lcp..n_prompt - 1];
        const PREFILL_CHUNK: usize = 8;
        let mut cur_pos = lcp;
        for chunk in batch_slice.chunks(PREFILL_CHUNK) {
            if chunk.len() >= 2 {
                let mut hs = Vec::with_capacity(chunk.len());
                for &tid in chunk {
                    hs.push(self.get_token_embedding(tid)?);
                }
                for block in &mut self.blocks {
                    hs = block.forward_batch(hs, cur_pos)?;
                }
            } else {
                for &tid in chunk {
                    self.forward_blocks_only(tid)?;
                }
            }
            cur_pos += chunk.len();
        }

        // Evaluar último token con lm_head para obtener logits del primer token generado
        let last_logits = self.forward_core(prompt_tokens[n_prompt - 1], false)?;

        // Sincronizar historial de token IDs en bloque 0 para el siguiente turno (Prefix Caching)
        if let Some(b0) = self.blocks.first_mut() {
            b0.attn.cached_token_ids.clear();
            b0.attn.cached_token_ids.extend_from_slice(prompt_tokens);
        }

        Ok((last_logits, lcp, n_prompt - lcp))
    }

    /// Entrena el cuerpo (último bloque) con el gradiente CE real, además del lm_head.
    /// Propaga d_logits de vuelta: lm_head^T -> output_norm backward -> último bloque.
    pub fn train_sequence_body_core(&mut self, tokens: Vec<usize>, lr: f32) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Ok(0.0);
        }
        let mut total_loss = 0.0;
        self.clear_cache_core();
        let n_blocks = self.blocks.len();

        for i in 0..tokens.len() - 1 {
            let (logits, h_norm) = self.forward_with_hidden_core(tokens[i], false)?;
            let target = tokens[i + 1];
            let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum_e = 0.0f32;
            let mut exps = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                let e = (logits[j] - max_l).exp();
                exps[j] = e;
                sum_e += e;
            }
            let prob = (exps[target] / sum_e).max(1e-12);
            total_loss -= prob.ln();
            let mut d_logits = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                d_logits[j] = exps[j] / sum_e;
            }
            d_logits[target] -= 1.0;
            self.lm_head
                .refine_with_grads_core(h_norm.clone(), d_logits.clone(), lr)?;

            // Backprop CE al cuerpo: d_hidden = W_lm_head^T * d_logits -> rms_norm_backward -> último bloque
            if n_blocks > 0 {
                let d_h = self.lm_head.backward_core(d_logits)?;
                let d_x_final = crate::compute::kernels::rms_norm_backward(
                    &h_norm,
                    &d_h,
                    &self.output_norm,
                    self.eps,
                );
                // Entrada real del último bloque (re-propaga bloques anteriores, cache ya poblada)
                let mut x_in = self.get_token_embedding(tokens[i])?;
                let pos = self.blocks[0].attn.k_cache_len();
                for blk in &mut self.blocks[..n_blocks - 1] {
                    x_in = blk.forward_core(x_in, pos)?;
                }
                self.blocks[n_blocks - 1].refine_with_grads_core(x_in, d_x_final, pos, lr)?;
            }
        }
        Ok(total_loss / (tokens.len() - 1) as f32)
    }

    /// Vía B — reverse-mode completo: propaga el gradiente CE a través de TODOS
    /// los bloques (de atrás hacia adelante), actualizando el cuerpo entero.
    pub fn train_sequence_full_body_core(
        &mut self,
        tokens: Vec<usize>,
        lr: f32,
    ) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Ok(0.0);
        }
        let mut total_loss = 0.0;
        self.clear_cache_core();
        let n = self.blocks.len();

        for i in 0..tokens.len() - 1 {
            let target = tokens[i + 1];
            // Limpiamos el cache por token para evitar corrupción entre pasos
            // reverse (el refine re-ejecuta forwards que alteran el cache KV).
            self.clear_cache_core();
            let pos = if self.blocks.is_empty() {
                0
            } else {
                self.blocks[0].attn.k_cache_len()
            };

            // Forward capturando la entrada de cada bloque.
            let mut block_inputs: Vec<Vec<f32>> = Vec::with_capacity(n);
            let mut h = self.get_token_embedding(tokens[i])?;
            for blk in &mut self.blocks {
                block_inputs.push(h.clone());
                h = blk.forward_core(h, pos)?;
            }
            let h_norm =
                unsafe { crate::compute::kernels::rms_norm(&h, &self.output_norm, self.eps) };
            let modulation = self
                .topology
                .as_ref()
                .map(|t| t.get_modulation_factors(n.max(1), 2, 0.5));
            let logits = self
                .lm_head
                .forward_core(h_norm.clone(), modulation, false)?;

            // Loss CE + d_logits = probs - one_hot
            let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum_e = 0.0f32;
            let mut exps = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                let e = (logits[j] - max_l).exp();
                exps[j] = e;
                sum_e += e;
            }
            let prob = (exps[target] / sum_e).max(1e-12);
            total_loss -= prob.ln();
            let mut d_logits = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                d_logits[j] = exps[j] / sum_e;
            }
            d_logits[target] -= 1.0;
            self.lm_head
                .refine_with_grads_core(h_norm.clone(), d_logits.clone(), lr)?;

            // Backprop: lm_head -> output_norm -> bloques (orden inverso)
            let d_h = self.lm_head.backward_core(d_logits)?;
            let mut d_out = crate::compute::kernels::rms_norm_backward(
                &h_norm,
                &d_h,
                &self.output_norm,
                self.eps,
            );
            for b in (0..n).rev() {
                d_out = self.blocks[b].refine_with_grads_core(
                    block_inputs[b].clone(),
                    d_out,
                    pos,
                    lr,
                )?;
            }
        }
        Ok(total_loss / (tokens.len() - 1) as f32)
    }

    /// Computa la normalización de salida (RMSNorm) y logits con aceleración GPU (WGPU/Vulkan) si está activa.
    #[inline]
    pub fn compute_output_norm_and_logits(
        &self,
        h: &[f32],
        n_blocks: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let h_norm = if self.is_gpu_active() {
            if let Some(gpu_norm) =
                crate::compute::gpu::pipeline::gpu_rms_norm(h, &self.output_norm, self.eps)
            {
                gpu_norm
            } else {
                unsafe { crate::compute::kernels::rms_norm(h, &self.output_norm, self.eps) }
            }
        } else {
            unsafe { crate::compute::kernels::rms_norm(h, &self.output_norm, self.eps) }
        };

        let modulation = self
            .topology
            .as_ref()
            .map(|t| t.get_modulation_factors(n_blocks.max(1), 2, 0.5));

        let logits = if self.is_gpu_active() {
            if let Some(gpu_logits) = self.lm_head.forward_gpu(&h_norm) {
                gpu_logits
            } else {
                self.lm_head
                    .forward_core(h_norm.clone(), modulation, false)?
            }
        } else {
            self.lm_head
                .forward_core(h_norm.clone(), modulation, false)?
        };

        Ok((h_norm, logits))
    }

    /// Entrenamiento del cuerpo con **caché de activaciones** (sin doble-forward).
    /// Guarda las activaciones del forward original de cada bloque y hace el
    /// backward en orden inverso usando exactamente esas activaciones.
    ///
    /// `n_train_blocks`: cuántos bloques desde el final se entrenan (escalera).
    /// `gclip`: grad-clipping global (>0 activo).
    pub fn train_sequence_cached_core(
        &mut self,
        tokens: Vec<usize>,
        lr: f32,
        n_train_blocks: usize,
        gclip: f32,
    ) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Ok(0.0);
        }
        let mut total_loss = 0.0;
        self.clear_cache_core();
        let n = self.blocks.len();
        let start = n.saturating_sub(n_train_blocks);

        for i in 0..tokens.len() - 1 {
            let target = tokens[i + 1];
            let pos = if n > 0 {
                self.blocks[0].attn.k_cache_len()
            } else {
                0
            };

            // Forward con caché por bloque.
            let mut caches: Vec<crate::nn::block::BlockCache> = Vec::with_capacity(n);
            let mut h = self.get_token_embedding(tokens[i])?;
            for blk in &mut self.blocks {
                let (out, cache) = blk.forward_core_cached(h, pos)?;
                caches.push(cache);
                h = out;
            }
            let (h_norm, logits) = self.compute_output_norm_and_logits(&h, n)?;

            // Loss CE + d_logits.
            let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum_e = 0.0f32;
            let mut exps = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                let e = (logits[j] - max_l).exp();
                exps[j] = e;
                sum_e += e;
            }
            let prob = (exps[target] / sum_e).max(1e-12);
            total_loss -= prob.ln();
            let mut d_logits = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                d_logits[j] = exps[j] / sum_e;
            }
            d_logits[target] -= 1.0;
            self.lm_head
                .refine_with_grads_core(h_norm.clone(), d_logits.clone(), lr)?;

            // Backward por caché en orden inverso (entrenan los bloques `start..n`).
            let d_h = self.lm_head.backward_core(d_logits)?;
            let mut d_out = crate::compute::kernels::rms_norm_backward(
                &h_norm,
                &d_h,
                &self.output_norm,
                self.eps,
            );
            for b in (start..n).rev() {
                d_out = self.blocks[b].backward_core_cached(&caches[b], d_out, lr, gclip)?;
            }
        }
        Ok(total_loss / (tokens.len() - 1) as f32)
    }

    /// Entrenamiento del cuerpo con **lr por capas (layer-wise decay)**.
    ///
    /// Igual que `train_sequence_cached_core` pero asigna a cada bloque un lr
    /// que decae desde el último (cercano a la loss) hacia los primeros:
    /// `lr_b = lr * decay^(depth_b)`, donde `depth_b = (n-1) - b`. Con
    /// `lr_decay = 1.0` equivale a lr uniforme. Permite escalar a MÁS bloques
    /// de forma estable: los bloques tempranos reciben un lr menor, los tardíos
    /// el lr completo.
    pub fn train_sequence_cached_layerwise_core(
        &mut self,
        tokens: Vec<usize>,
        lr: f32,
        n_train_blocks: usize,
        gclip: f32,
        lr_decay: f32,
        train_lm_head: bool,
        progress_every: Option<usize>,
    ) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Ok(0.0);
        }
        let mut total_loss = 0.0;
        self.clear_cache_core();
        let n = self.blocks.len();
        let start = n.saturating_sub(n_train_blocks);
        let t0 = std::time::Instant::now();
        let n_tok = tokens.len() - 1;
        let n_active = n.saturating_sub(start);
        let mut block_accums: Vec<crate::nn::block::BlockGradAccum> = (0..n_active)
            .map(|_| crate::nn::block::BlockGradAccum::with_capacity(n_tok))
            .collect();
        let mut lm_inputs: Vec<Vec<f32>> = if train_lm_head {
            Vec::with_capacity(n_tok)
        } else {
            Vec::new()
        };
        let mut lm_grads: Vec<Vec<f32>> = if train_lm_head {
            Vec::with_capacity(n_tok)
        } else {
            Vec::new()
        };

        for i in 0..n_tok {
            if let Some(every) = progress_every {
                if i > 0 && i % every == 0 {
                    eprintln!(
                        "  progress {i}/{n_tok} tokens, {:.1}s ({:.0} tok/min)",
                        t0.elapsed().as_secs_f32(),
                        (i as f32) / (t0.elapsed().as_secs_f32() / 60.0).max(1e-6)
                    );
                }
            }
            let target = tokens[i + 1];
            let pos = if n > 0 {
                self.blocks[0].attn.k_cache_len()
            } else {
                0
            };

            let mut caches: Vec<crate::nn::block::BlockCache> = Vec::with_capacity(n);
            let mut h = self.get_token_embedding(tokens[i])?;
            for blk in &mut self.blocks {
                let (out, cache) = blk.forward_core_cached(h, pos)?;
                caches.push(cache);
                h = out;
            }
            let (h_norm, logits) = self.compute_output_norm_and_logits(&h, n)?;

            let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum_e = 0.0f32;
            let mut exps = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                let e = (logits[j] - max_l).exp();
                exps[j] = e;
                sum_e += e;
            }
            let prob = (exps[target] / sum_e).max(1e-12);
            total_loss -= prob.ln();
            let mut d_logits = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                d_logits[j] = exps[j] / sum_e;
            }
            d_logits[target] -= 1.0;

            if train_lm_head {
                lm_inputs.push(h_norm.clone());
                lm_grads.push(d_logits.clone());
            }

            if n_active > 0 {
                let d_h = self.lm_head.backward_core(d_logits)?;
                let mut d_out = crate::compute::kernels::rms_norm_backward(
                    &h_norm,
                    &d_h,
                    &self.output_norm,
                    self.eps,
                );
                for b in (start..n).rev() {
                    d_out = self.blocks[b].backward_core_cached_accum(
                        &caches[b],
                        d_out,
                        gclip,
                        &mut block_accums[b - start],
                    )?;
                }
            }
        }

        // Una sola actualización paralela por secuencia (gradiente medio 1/T para estabilidad en 12+ capas)
        let seq_scale = 1.0f32 / (n_tok.max(1) as f32);
        if train_lm_head && !lm_inputs.is_empty() {
            let in_refs: Vec<&[f32]> = lm_inputs.iter().map(|v| v.as_slice()).collect();
            let g_refs: Vec<&[f32]> = lm_grads.iter().map(|v| v.as_slice()).collect();
            self.lm_head
                .refine_with_grads_batch_core(&in_refs, &g_refs, lr * seq_scale, false)?;
        }
        for b in (start..n).rev() {
            let depth = (n - 1 - b) as f32;
            let lr_b = lr * lr_decay.powf(depth) * seq_scale;
            self.blocks[b].apply_grad_accum(&block_accums[b - start], lr_b)?;
        }

        Ok(total_loss / (n_tok as f32))
    }

    /// Entrenamiento con regularización "aprender sin olvidar": añade un término KL de
    /// divergencia contra los logits de una referencia congelada del modelo base.
    ///
    /// L = CE + β·KL(softmax(base) ‖ softmax(student))
    ///
    /// El gradiente combinado sobre los logits del estudiante es
    ///   d_logits[j] = (p_student[j] − onehot) + β·(p_base[j] − p_student[j])
    /// que empuja a no alejarse de la distribución generativa del modelo pre-entrenado.
    pub fn train_sequence_cached_layerwise_kl_core(
        &mut self,
        tokens: Vec<usize>,
        lr: f32,
        n_train_blocks: usize,
        gclip: f32,
        lr_decay: f32,
        train_lm_head: bool,
        progress_every: Option<usize>,
        mut base_ref: Option<&mut GenomicLLM>,
        kl_beta: f32,
    ) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Ok(0.0);
        }
        let mut total_ce = 0.0;
        let mut total_kl = 0.0;
        self.clear_cache_core();
        if let Some(base) = base_ref.as_deref_mut() {
            base.clear_cache_core();
        }
        let n = self.blocks.len();
        let start = n.saturating_sub(n_train_blocks);
        let t0 = std::time::Instant::now();
        let n_tok = tokens.len() - 1;

        for i in 0..tokens.len() - 1 {
            if let Some(every) = progress_every {
                if i > 0 && i % every == 0 {
                    eprintln!(
                        "  progress {i}/{n_tok} tokens, {:.1}s ({:.0} tok/min)",
                        t0.elapsed().as_secs_f32(),
                        (i as f32) / (t0.elapsed().as_secs_f32() / 60.0).max(1e-6)
                    );
                }
            }
            let target = tokens[i + 1];
            let pos = if n > 0 {
                self.blocks[0].attn.k_cache_len()
            } else {
                0
            };

            let mut caches: Vec<crate::nn::block::BlockCache> = Vec::with_capacity(n);
            let mut h = self.get_token_embedding(tokens[i])?;
            for blk in &mut self.blocks {
                let (out, cache) = blk.forward_core_cached(h, pos)?;
                caches.push(cache);
                h = out;
            }
            let (h_norm, logits) = self.compute_output_norm_and_logits(&h, n)?;

            let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum_e = 0.0f32;
            let mut p_student = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                let e = (logits[j] - max_l).exp();
                p_student[j] = e;
                sum_e += e;
            }
            for p in p_student.iter_mut() {
                *p /= sum_e;
            }
            let prob = (p_student[target]).max(1e-12);
            total_ce -= prob.ln();

            let mut p_base: Option<Vec<f32>> = None;
            let mut kl = 0.0f32;
            if kl_beta > 0.0 {
                if let Some(base) = base_ref.as_deref_mut() {
                    let base_pos = if n > 0 {
                        base.blocks[0].attn.k_cache_len()
                    } else {
                        0
                    };
                    let mut b_h = base.get_token_embedding(tokens[i])?;
                    for b_blk in &mut base.blocks {
                        let (out, _cache) = b_blk.forward_core_cached(b_h, base_pos)?;
                        b_h = out;
                    }
                    let b_norm = unsafe {
                        crate::compute::kernels::rms_norm(&b_h, &base.output_norm, base.eps)
                    };
                    let b_mod = base
                        .topology
                        .as_ref()
                        .map(|t| t.get_modulation_factors(n.max(1), 2, 0.5));
                    let b_logits = base.lm_head.forward_core(b_norm, b_mod, false)?;
                    let b_max = b_logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let mut b_sum = 0.0f32;
                    let mut pb = vec![0.0f32; b_logits.len()];
                    for j in 0..b_logits.len() {
                        let e = (b_logits[j] - b_max).exp();
                        pb[j] = e;
                        b_sum += e;
                    }
                    for p in pb.iter_mut() {
                        *p /= b_sum;
                    }
                    for j in 0..pb.len() {
                        let ps = p_student[j].max(1e-12);
                        if pb[j] > 1e-12 {
                            kl += pb[j] * (pb[j] / ps).ln();
                        }
                    }
                    total_kl += kl;
                    p_base = Some(pb);
                }
            }

            let mut d_logits = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                // CE: (p_student - onehot); KL(base||student): beta*(p_student - p_base).
                d_logits[j] = p_student[j];
                if let Some(pb) = &p_base {
                    d_logits[j] += kl_beta * (p_student[j] - pb[j]);
                }
            }
            d_logits[target] -= 1.0;
            if train_lm_head {
                self.lm_head
                    .refine_with_grads_core(h_norm.clone(), d_logits.clone(), lr)?;
            }

            let d_h = self.lm_head.backward_core(d_logits)?;
            let mut d_out = crate::compute::kernels::rms_norm_backward(
                &h_norm,
                &d_h,
                &self.output_norm,
                self.eps,
            );
            for b in (start..n).rev() {
                let depth = (n - 1 - b) as f32;
                let lr_b = lr * lr_decay.powf(depth);
                d_out = self.blocks[b].backward_core_cached(&caches[b], d_out, lr_b, gclip)?;
            }
        }
        eprintln!("  mean KL = {:.4}", total_kl / n_tok.max(1) as f32);
        Ok(total_ce / (tokens.len() - 1) as f32)
    }

    pub fn eval_ce_core(&mut self, tokens: &[usize]) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Ok(0.0);
        }
        let mut total_loss = 0.0;
        self.clear_cache_core();
        let n = self.blocks.len();
        let n_tok = tokens.len() - 1;
        for i in 0..tokens.len() - 1 {
            let target = tokens[i + 1];
            let pos = if n > 0 {
                self.blocks[0].attn.k_cache_len()
            } else {
                0
            };
            let mut caches: Vec<crate::nn::block::BlockCache> = Vec::with_capacity(n);
            let mut h = self.get_token_embedding(tokens[i])?;
            for blk in &mut self.blocks {
                let (out, cache) = blk.forward_core_cached(h, pos)?;
                caches.push(cache);
                h = out;
            }
            let h_norm =
                unsafe { crate::compute::kernels::rms_norm(&h, &self.output_norm, self.eps) };
            let modulation = self
                .topology
                .as_ref()
                .map(|t| t.get_modulation_factors(n.max(1), 2, 0.5));
            let logits = self
                .lm_head
                .forward_core(h_norm.clone(), modulation, false)?;
            let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum_e = 0.0f32;
            for j in 0..logits.len() {
                sum_e += (logits[j] - max_l).exp();
            }
            let prob = ((logits[target] - max_l).exp() / sum_e).max(1e-12);
            total_loss -= prob.ln();
        }
        Ok(total_loss / n_tok as f32)
    }

    pub fn train_on_sequence_core(&mut self, tokens: Vec<usize>, lr: f32) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Ok(0.0);
        }
        let mut total_loss = 0.0;
        self.clear_cache_core();

        let _modulation = self
            .topology
            .as_ref()
            .map(|t| t.get_modulation_factors(self.blocks.len(), 2, 0.5));

        for i in 0..tokens.len() - 1 {
            let (logits, h_final) = self.forward_with_hidden_core(tokens[i], false)?;
            let target = tokens[i + 1];
            let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum_e = 0.0f32;
            let mut exps = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                let e = (logits[j] - max_l).exp();
                exps[j] = e;
                sum_e += e;
            }
            let prob = (exps[target] / sum_e).max(1e-12);
            total_loss -= prob.ln();
            let mut d_logits = vec![0.0f32; logits.len()];
            for j in 0..logits.len() {
                d_logits[j] = exps[j] / sum_e;
            }
            d_logits[target] -= 1.0;
            self.lm_head.refine_with_grads_core(h_final, d_logits, lr)?;
        }
        Ok(total_loss / (tokens.len() - 1) as f32)
    }

    pub fn generate_native_core(
        &mut self,
        prompt_tokens: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        repetition_penalty: f32,
        eos_token_ids: Vec<usize>,
    ) -> Result<Vec<usize>, String> {
        if prompt_tokens.is_empty() {
            return Err("Prompt tokens cannot be empty".to_string());
        }

        // Prefill optimizado con Prefix Caching (LCP) + Batched GEMM
        let (mut last_logits, _reused, _evaluated) =
            self.prefill_with_prefix_cache(&prompt_tokens)?;

        let mut generated = Vec::new();

        for _ in 0..max_new_tokens {
            if last_logits.is_empty() {
                break;
            }

            let mut logits = last_logits.clone();

            // Suprimir delimitadores EOS en el paso 0 para forzar al menos un token de respuesta (min_new_tokens = 1)
            if generated.is_empty() {
                for &eos_id in &eos_token_ids {
                    if eos_id < logits.len() {
                        logits[eos_id] = -1e9;
                    }
                }
            }

            if repetition_penalty > 1.0 {
                let mut seen_set = std::collections::HashSet::new();
                for &t in &generated {
                    seen_set.insert(t);
                }
                for &eos_id in &eos_token_ids {
                    seen_set.remove(&eos_id);
                }
                for &t in &seen_set {
                    if t < logits.len() {
                        if logits[t] < 0.0 {
                            logits[t] *= repetition_penalty;
                        } else {
                            logits[t] /= repetition_penalty;
                        }
                    }
                }
            }

            let next_tok =
                crate::compute::sampling::sample_min_p(&logits, temperature, 0.05).unwrap_or(0);

            generated.push(next_tok);

            if eos_token_ids.contains(&next_tok) {
                break;
            }

            // Detector de repeticiones para evitar bucles infinitos en cuantizaciones inestables
            let mut repeated = false;
            for w in 2..=48 {
                if generated.len() >= w * 3 {
                    let last_chunk = &generated[generated.len() - w..];
                    let prev1 = &generated[generated.len() - w * 2..generated.len() - w];
                    let prev2 = &generated[generated.len() - w * 3..generated.len() - w * 2];
                    if last_chunk == prev1 && last_chunk == prev2 {
                        repeated = true;
                        break;
                    }
                }
            }
            if repeated {
                break;
            }

            if let Some(b0) = self.blocks.first_mut() {
                b0.attn.cached_token_ids.push(next_tok);
            }
            last_logits = self.forward_core(next_tok, false)?;
        }

        Ok(generated)
    }

    pub fn generate_native_with_sampler(
        &mut self,
        prompt_tokens: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        eos_token_ids: Vec<usize>,
    ) -> Result<Vec<usize>, String> {
        let n_prompt = prompt_tokens.len();
        if n_prompt == 0 {
            return Err("Prompt tokens cannot be empty".to_string());
        }

        self.clear_cache_core();

        for i in 0..n_prompt - 1 {
            self.forward_blocks_only(prompt_tokens[i])?;
        }

        let mut last_logits = self.forward_core(prompt_tokens[n_prompt - 1], false)?;
        let mut generated = Vec::new();

        for _ in 0..max_new_tokens {
            if last_logits.is_empty() {
                break;
            }

            let mut logits = last_logits.clone();

            if generated.is_empty() {
                for &eos_id in &eos_token_ids {
                    if eos_id < logits.len() {
                        logits[eos_id] = -1e9;
                    }
                }
            }

            if repetition_penalty > 1.0 {
                let mut seen_set = std::collections::HashSet::new();
                for &t in &generated {
                    seen_set.insert(t);
                }
                for &eos_id in &eos_token_ids {
                    seen_set.remove(&eos_id);
                }
                for &t in &seen_set {
                    if t < logits.len() {
                        if logits[t] < 0.0 {
                            logits[t] *= repetition_penalty;
                        } else {
                            logits[t] /= repetition_penalty;
                        }
                    }
                }
            }

            let next_tok =
                crate::compute::sampling::sample_top_k_top_p(&logits, temperature, top_k, top_p)
                    .unwrap_or(0);

            generated.push(next_tok);

            if eos_token_ids.contains(&next_tok) {
                break;
            }

            let mut repeated = false;
            for w in 2..=48 {
                if generated.len() >= w * 3 {
                    let last_chunk = &generated[generated.len() - w..];
                    let prev1 = &generated[generated.len() - w * 2..generated.len() - w];
                    let prev2 = &generated[generated.len() - w * 3..generated.len() - w * 2];
                    if last_chunk == prev1 && last_chunk == prev2 {
                        repeated = true;
                        break;
                    }
                }
            }
            if repeated {
                break;
            }

            if let Some(b0) = self.blocks.first_mut() {
                b0.attn.cached_token_ids.push(next_tok);
            }
            last_logits = self.forward_core(next_tok, false)?;
        }

        Ok(generated)
    }
}
