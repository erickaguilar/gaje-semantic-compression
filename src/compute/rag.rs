use rayon::prelude::*;
use std::sync::Arc;

#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(not(feature = "python"))]
use crate::pyo3_shim::exceptions::PyValueError;
#[cfg(not(feature = "python"))]
use crate::pyo3_shim::*;

/// 🧬 NativeSemanticRAG: Motor de Recuperación Aumentada por Generación Semántica Nativa en Rust.
/// Realiza búsquedas de similitud coseno ultrarrápidas y filtrado en memoria compartida.
#[cfg_attr(feature = "python", pyclass)]
#[derive(Debug, Clone)]
pub struct NativeSemanticRAG {
    pub documents: Vec<String>,
    pub embeddings: Vec<Vec<f32>>,
}

#[cfg_attr(feature = "python", pymethods)]
impl NativeSemanticRAG {
    #[cfg(feature = "python")]
    #[new]
    pub fn new() -> Self {
        Self {
            documents: Vec::new(),
            embeddings: Vec::new(),
        }
    }

    pub fn add_document(&mut self, text: String, embedding: Vec<f32>) -> PyResult<()> {
        if embedding.is_empty() {
            return Err(PyValueError::new_err("Embedding vector cannot be empty"));
        }
        self.documents.push(text);
        self.embeddings.push(embedding);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.documents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    pub fn clear(&mut self) {
        self.documents.clear();
        self.embeddings.clear();
    }

    pub fn search(&self, query_embedding: Vec<f32>, top_k: usize) -> PyResult<Vec<(String, f32)>> {
        if query_embedding.is_empty() {
            return Err(PyValueError::new_err(
                "Query embedding vector cannot be empty",
            ));
        }
        if self.documents.is_empty() {
            return Ok(Vec::new());
        }

        let query = Arc::new(query_embedding);
        let q_norm = query.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if q_norm == 0.0 {
            return Ok(Vec::new());
        }

        let mut scores: Vec<(usize, f32)> = self
            .embeddings
            .par_iter()
            .enumerate()
            .map(|(idx, emb)| {
                if emb.len() != query.len() {
                    return (idx, -1.0f32);
                }
                let dot: f32 = emb.iter().zip(query.iter()).map(|(&a, &b)| a * b).sum();
                let e_norm: f32 = emb.iter().map(|&v| v * v).sum::<f32>().sqrt();
                let sim = if e_norm == 0.0 {
                    0.0
                } else {
                    dot / (q_norm * e_norm)
                };
                (idx, sim)
            })
            .collect();

        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let results: Vec<(String, f32)> = scores
            .into_iter()
            .take(top_k)
            .map(|(idx, sim)| (self.documents[idx].clone(), sim))
            .collect();

        Ok(results)
    }

    pub fn format_context(&self, retrieved: Vec<(String, f32)>) -> String {
        retrieved
            .into_iter()
            .map(|(doc, _score)| doc)
            .collect::<Vec<String>>()
            .join("\n---\n")
    }
}

// =============================================================================
// Prioridad 2 — Interfaz Plug-in `TextEmbedder`, Ponderación IDF Multilingüe
// y Recuperación Híbrida (Vectorial Whitened + BM25 ligero con RRF)
// =============================================================================

use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Trait plug-in para extractores de embeddings textuales.
/// Por defecto GAJE usa `InputEmbeddingMeanPool` (0 MB RAM extra, < 0.5 ms),
/// permitiendo acoplar en el futuro un encoder satélite dedicado sin tocar la lógica RAG.
pub trait TextEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>, String>;
    fn dim(&self) -> usize;
}

/// Tabla de pesos IDF multilingüe (sin lista fija ES/EN).
/// Soporta pesos por `token_id` (para `GajeTokenizer`) y por término normalizado.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct IdfTable {
    pub num_docs: usize,
    pub token_weights: HashMap<u32, f32>,
    pub term_weights: HashMap<String, f32>,
}

impl IdfTable {
    /// Calcula pesos IDF suaves `ln((N + 1) / (df + 1)) + 1.0` a partir de un corpus de oraciones.
    pub fn compute_from_texts<'a, I>(texts: I) -> Self
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut num_docs = 0usize;
        for text in texts {
            num_docs += 1;
            let unique: HashSet<String> = tokenize_lexical(text).into_iter().collect();
            for term in unique {
                *df.entry(term).or_insert(0) += 1;
            }
        }
        let n_f = num_docs as f32;
        let term_weights = df
            .into_iter()
            .map(|(t, c)| {
                let idf = ((n_f + 1.0) / (c as f32 + 1.0)).ln() + 1.0;
                (t, idf)
            })
            .collect();
        Self {
            num_docs,
            token_weights: HashMap::new(),
            term_weights,
        }
    }

    #[cfg(feature = "native")]
    /// Calcula simultáneamente pesos IDF por `token_id` y por término léxico usando `GajeTokenizer`.
    pub fn compute_from_corpus(
        texts: &[String],
        tokenizer: &crate::core::tokenizer::GajeTokenizer,
    ) -> Self {
        let mut tok_df: HashMap<u32, usize> = HashMap::new();
        let mut term_df: HashMap<String, usize> = HashMap::new();
        let num_docs = texts.len();

        for text in texts {
            if let Ok(toks) = tokenizer.encode(text, false) {
                let unique_toks: HashSet<u32> = toks.into_iter().collect();
                for tid in unique_toks {
                    *tok_df.entry(tid).or_insert(0) += 1;
                }
            }
            let unique_terms: HashSet<String> = tokenize_lexical(text).into_iter().collect();
            for term in unique_terms {
                *term_df.entry(term).or_insert(0) += 1;
            }
        }

        let n_f = num_docs.max(1) as f32;
        let token_weights = tok_df
            .into_iter()
            .map(|(tid, c)| (tid, ((n_f + 1.0) / (c as f32 + 1.0)).ln() + 1.0))
            .collect();
        let term_weights = term_df
            .into_iter()
            .map(|(t, c)| (t, ((n_f + 1.0) / (c as f32 + 1.0)).ln() + 1.0))
            .collect();

        Self {
            num_docs,
            token_weights,
            term_weights,
        }
    }

    #[inline]
    pub fn weight_for_token(&self, token_id: u32) -> f32 {
        self.token_weights.get(&token_id).copied().unwrap_or(1.0)
    }

    #[inline]
    pub fn weight_for_term(&self, term: &str) -> f32 {
        self.term_weights.get(term).copied().unwrap_or(1.0)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| format!("Error guardando IDF {:?}: {}", path, e))
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Error leyendo IDF {:?}: {}", path, e))?;
        serde_json::from_str(&raw).map_err(|e| format!("IDF JSON inválido {:?}: {}", path, e))
    }
}

/// Implementación por defecto de `TextEmbedder`: Weighted Mean Pooling sobre `token_embd` (0 MB RAM extra).
pub struct InputEmbeddingMeanPool<'a> {
    pub llm: &'a crate::nn::GenomicLLM,
    pub tokenizer: &'a crate::core::tokenizer::GajeTokenizer,
    pub idf: Option<&'a IdfTable>,
    pub mu_vector: Option<&'a [f32]>,
}

impl<'a> TextEmbedder for InputEmbeddingMeanPool<'a> {
    fn dim(&self) -> usize {
        self.llm.dim()
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let mut vec = if let Some(idf) = self.idf {
            let tokens = self
                .tokenizer
                .encode(text, false)
                .map_err(|e| e.to_string())?;
            let stop_tokens = self.tokenizer.get_stop_tokens();
            let dim = self.llm.dim();
            let mut sum = vec![0.0f32; dim];
            let mut total_w = 0.0f32;
            for &tok in &tokens {
                if stop_tokens.contains(&tok) {
                    continue;
                }
                let w = if !idf.token_weights.is_empty() {
                    idf.weight_for_token(tok)
                } else {
                    let s = self
                        .tokenizer
                        .decode(&[tok], true)
                        .unwrap_or_default()
                        .trim()
                        .to_lowercase();
                    idf.weight_for_term(&s)
                };
                if let Ok(emb) = self.llm.get_token_embedding(tok as usize) {
                    if emb.len() == dim && emb.iter().all(|v| v.is_finite()) {
                        for i in 0..dim {
                            sum[i] += emb[i] * w;
                        }
                        total_w += w;
                    }
                }
            }
            if total_w <= 0.0 {
                self.llm.embed_text(text, self.tokenizer)?
            } else {
                let mut norm_sq = 0.0f32;
                for v in &mut sum {
                    *v /= total_w;
                    norm_sq += (*v) * (*v);
                }
                let norm = norm_sq.sqrt().max(1e-8);
                for v in &mut sum {
                    *v /= norm;
                }
                sum
            }
        } else {
            self.llm.embed_text(text, self.tokenizer)?
        };

        if let Some(mu) = self.mu_vector {
            if mu.len() == vec.len() {
                let mut norm_sq = 0.0f32;
                for i in 0..vec.len() {
                    vec[i] -= mu[i];
                    norm_sq += vec[i] * vec[i];
                }
                let norm = norm_sq.sqrt().max(1e-8);
                for v in &mut vec {
                    *v /= norm;
                }
            }
        }
        Ok(vec)
    }
}

/// Tokenizador léxico multilingüe que preserva entidades técnicas (`AVX2`, `RoPE`, `100°C`, `Q4_0`, `_`, `.`).
pub fn tokenize_lexical(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || matches!(ch, '_' | '°' | '+' | '#') {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Índice invertido compacto Okapi BM25 en memoria para recuperación híbrida (entidades, números, código).
#[derive(Debug, Clone, Default)]
pub struct Bm25Index {
    doc_ids: Vec<u64>,
    doc_lens: Vec<usize>,
    avg_doc_len: f32,
    postings: HashMap<String, Vec<(usize, u32)>>,
}

impl Bm25Index {
    pub fn build<'a, I>(docs: I) -> Self
    where
        I: IntoIterator<Item = (u64, &'a str)>,
    {
        let mut doc_ids = Vec::new();
        let mut doc_lens = Vec::new();
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut total_len = 0usize;

        for (doc_id, text) in docs {
            let idx = doc_ids.len();
            let toks = tokenize_lexical(text);
            let len = toks.len();
            total_len += len;
            doc_ids.push(doc_id);
            doc_lens.push(len);

            let mut tf: HashMap<String, u32> = HashMap::new();
            for t in toks {
                *tf.entry(t).or_insert(0) += 1;
            }
            for (term, freq) in tf {
                postings.entry(term).or_default().push((idx, freq));
            }
        }

        let avg_doc_len = if doc_ids.is_empty() {
            1.0
        } else {
            (total_len as f32 / doc_ids.len() as f32).max(1.0)
        };

        Self {
            doc_ids,
            doc_lens,
            avg_doc_len,
            postings,
        }
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<(u64, f32)> {
        if self.doc_ids.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_terms = tokenize_lexical(query);
        if q_terms.is_empty() {
            return Vec::new();
        }

        let n_docs = self.doc_ids.len() as f32;
        let k1 = 1.5f32;
        let b = 0.75f32;
        let mut scores = vec![0.0f32; self.doc_ids.len()];

        for term in q_terms {
            if let Some(plist) = self.postings.get(&term) {
                let df = plist.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.01);
                for &(doc_idx, freq) in plist {
                    let tf = freq as f32;
                    let dl = self.doc_lens[doc_idx] as f32;
                    let denom = tf + k1 * (1.0 - b + b * (dl / self.avg_doc_len));
                    scores[doc_idx] += idf * (tf * (k1 + 1.0)) / denom.max(1e-6);
                }
            }
        }

        let mut ranked: Vec<(u64, f32)> = scores
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 0.0)
            .map(|(i, s)| (self.doc_ids[i], s))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k);
        ranked
    }
}

/// Fusión de rankings por Reciprocal Rank Fusion (RRF): `score(d) = Σ w / (k + rank(d))`.
pub fn rrf_fuse(vector_ranked_ids: &[u64], bm25_ranked_ids: &[u64], k_rrf: f32) -> Vec<(u64, f32)> {
    let mut fused: HashMap<u64, f32> = HashMap::new();
    for (rank, &id) in vector_ranked_ids.iter().enumerate() {
        *fused.entry(id).or_insert(0.0) += 1.0 / (k_rrf + (rank as f32) + 1.0);
    }
    for (rank, &id) in bm25_ranked_ids.iter().enumerate() {
        *fused.entry(id).or_insert(0.0) += 1.0 / (k_rrf + (rank as f32) + 1.0);
    }
    let mut out: Vec<(u64, f32)> = fused.into_iter().collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bm25_and_rrf_multilingual_technical_entities() {
        let docs = vec![
            (1u64, "El motor GAJE usa AVX2 y NEON dotprod en CPU móvil."),
            (
                2u64,
                "At sea level, water boils at 100°C in standard pressure.",
            ),
            (3u64, "La rotación RoPE en Qwen2.5 usa rope_base 1000000."),
            (4u64, "Das System verwendet Q4_0 Quantisierung mit mmap."),
            (
                5u64,
                "Le système utilise la compression sémantique génomique.",
            ),
        ];
        let idx = Bm25Index::build(docs.iter().map(|&(id, t)| (id, t)));

        let r_avx = idx.search("AVX2 dotprod", 3);
        assert_eq!(r_avx[0].0, 1);

        let r_temp = idx.search("100°C", 3);
        assert_eq!(r_temp[0].0, 2);

        let r_rope = idx.search("RoPE rope_base", 3);
        assert_eq!(r_rope[0].0, 3);

        let r_de = idx.search("Q4_0 Quantisierung", 3);
        assert_eq!(r_de[0].0, 4);

        // Fusión RRF donde BM25 rescata la entidad técnica (ID 3) aunque el vector ranking la puso 3ra
        let fused = rrf_fuse(&[5, 1, 3], &[3, 1], 60.0);
        assert_eq!(fused[0].0, 3);
    }

    #[test]
    fn test_idf_table_downweights_frequent_terms() {
        let texts = [
            "the quick brown fox",
            "the lazy dog",
            "the AVX2 kernel",
            "the RoPE rotation",
        ];
        let idf = IdfTable::compute_from_texts(texts.iter().copied());
        assert!(
            idf.weight_for_term("avx2") > idf.weight_for_term("the"),
            "El término técnico raro debe tener mayor peso IDF que 'the'"
        );
    }
}
