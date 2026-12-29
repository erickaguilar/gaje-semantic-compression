use crate::compute::kernels::*;
use rayon::prelude::*;

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Precalcula tablas `(sin, cos)` de RoPE en `f64` (alta precisión para `rope_base` hasta 1M+)
/// y aplica la rotación (directa o inversa) a `heads` cabezas de dimensión `dim`.
#[inline]
fn apply_rope_heads_f64(
    vec: &mut [f32],
    heads: usize,
    dim: usize,
    pos: usize,
    rope_base: f32,
    is_split: bool,
    inverse: bool,
) {
    let half_dim = dim / 2;
    let base_f64 = rope_base as f64;
    let pos_f64 = pos as f64;
    let dim_f64 = dim as f64;

    // Buffer en stack para dimensiones estándar (<= 256 -> half_dim <= 128), sin allocaciones
    let mut sin_stack = [0.0f32; 128];
    let mut cos_stack = [0.0f32; 128];
    let mut sin_heap = Vec::new();
    let mut cos_heap = Vec::new();

    let (sin_tab, cos_tab): (&mut [f32], &mut [f32]) = if half_dim <= 128 {
        (&mut sin_stack[..half_dim], &mut cos_stack[..half_dim])
    } else {
        sin_heap.resize(half_dim, 0.0);
        cos_heap.resize(half_dim, 0.0);
        (&mut sin_heap[..], &mut cos_heap[..])
    };

    for i in 0..half_dim {
        let freq = 1.0f64 / base_f64.powf((2.0f64 * i as f64) / dim_f64);
        let theta = pos_f64 * freq;
        let (s, c) = theta.sin_cos();
        sin_tab[i] = if inverse { -(s as f32) } else { s as f32 };
        cos_tab[i] = c as f32;
    }

    for h in 0..heads {
        let h_start = h * dim;
        if is_split {
            for i in 0..half_dim {
                let s = sin_tab[i];
                let c = cos_tab[i];
                let v0 = vec[h_start + i];
                let v1 = vec[h_start + i + half_dim];
                vec[h_start + i] = v0 * c - v1 * s;
                vec[h_start + i + half_dim] = v0 * s + v1 * c;
            }
        } else {
            for i in 0..half_dim {
                let s = sin_tab[i];
                let c = cos_tab[i];
                let v0 = vec[h_start + 2 * i];
                let v1 = vec[h_start + 2 * i + 1];
                vec[h_start + 2 * i] = v0 * c - v1 * s;
                vec[h_start + 2 * i + 1] = v0 * s + v1 * c;
            }
        }
    }
}

/// Aplica RMSNorm por cabeza (`head_dim`) in-place sobre un vector `[heads * head_dim]`.
#[inline]
pub fn apply_head_rms_norm(
    vec: &mut [f32],
    heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) {
    if weight.len() != head_dim || head_dim == 0 {
        return;
    }
    for h in 0..heads {
        let off = h * head_dim;
        if off + head_dim > vec.len() {
            break;
        }
        let slice = &mut vec[off..off + head_dim];
        let mut sum_sq = 0.0f32;
        for &v in slice.iter() {
            sum_sq += v * v;
        }
        let inv_rms = 1.0f32 / (sum_sq / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            slice[i] = slice[i] * inv_rms * weight[i];
        }
    }
}

/// Backward de RMSNorm por cabeza (`head_dim`) in-place sobre `d_vec` usando la entrada pre-norma `x_pre`.
#[inline]
pub fn apply_head_rms_norm_backward(
    x_pre: &[f32],
    d_vec: &mut [f32],
    heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) {
    if weight.len() != head_dim || head_dim == 0 {
        return;
    }
    for h in 0..heads {
        let off = h * head_dim;
        if off + head_dim > x_pre.len() || off + head_dim > d_vec.len() {
            break;
        }
        let dx = crate::compute::kernels::rms_norm_backward(
            &x_pre[off..off + head_dim],
            &d_vec[off..off + head_dim],
            weight,
            eps,
        );
        d_vec[off..off + head_dim].copy_from_slice(&dx);
    }
}

/// Precisión de almacenamiento de la caché KV (acumuladores Q·K^T y Softmax siempre en f32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheQuant {
    F32,
    F16,
    Q8_0,
}

impl KvCacheQuant {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Some(Self::F32),
            "f16" | "fp16" => Some(Self::F16),
            "q8" | "q8_0" | "int8" => Some(Self::Q8_0),
            _ => None,
        }
    }
}

/// Vector KV cuantizado por cabeza en INT8 simétrico (`scale: f16` por cabeza + `qs: Vec<i8>`).
#[derive(Clone)]
pub struct KvQ8Entry {
    pub scales: Vec<half::f16>,
    pub qs: Vec<i8>,
}

impl KvQ8Entry {
    fn quantize(vec: &[f32], n_head_kv: usize, head_dim: usize) -> Self {
        let mut scales = Vec::with_capacity(n_head_kv);
        let mut qs = vec![0i8; n_head_kv * head_dim];
        for h in 0..n_head_kv {
            let off = h * head_dim;
            let slice = &vec[off..off + head_dim];
            let max_abs = slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let f16_s = half::f16::from_f32(scale);
            let eff_s = f16_s.to_f32();
            let inv = if eff_s > 0.0 { 1.0 / eff_s } else { 0.0 };
            scales.push(f16_s);
            for i in 0..head_dim {
                qs[off + i] = (slice[i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self { scales, qs }
    }
}

/// Núcleo de Atención Genómica (Pure Rust)
#[cfg_attr(feature = "python", pyclass)]
#[derive(Clone)]
pub struct GenomicAttention {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub k_cache: Vec<Vec<f32>>,
    pub v_cache: Vec<Vec<f32>>,
    pub k_cache_f16: Vec<Vec<half::f16>>,
    pub v_cache_f16: Vec<Vec<half::f16>>,
    pub k_cache_q8: Vec<KvQ8Entry>,
    pub v_cache_q8: Vec<KvQ8Entry>,
    pub kv_quant: KvCacheQuant,
    pub cached_token_ids: Vec<usize>,
    pub rmsnorm_weight: Vec<f32>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_style: String,
}

impl GenomicAttention {
    pub fn new(
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        rmsnorm_weight: Vec<f32>,
        eps: f32,
        rope_base: f32,
        rope_style: String,
    ) -> Self {
        GenomicAttention {
            n_head,
            n_head_kv,
            head_dim,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_cache_f16: Vec::new(),
            v_cache_f16: Vec::new(),
            k_cache_q8: Vec::new(),
            v_cache_q8: Vec::new(),
            kv_quant: KvCacheQuant::F32,
            cached_token_ids: Vec::new(),
            rmsnorm_weight,
            q_norm: None,
            k_norm: None,
            eps,
            rope_base,
            rope_style,
        }
    }

    pub fn set_kv_quant(&mut self, mode: KvCacheQuant) {
        if self.kv_quant != mode {
            self.clear_cache_core();
            self.kv_quant = mode;
        }
    }

    pub fn kv_cache_bytes(&self) -> usize {
        match self.kv_quant {
            KvCacheQuant::F32 => {
                (self.k_cache.iter().map(|v| v.len()).sum::<usize>()
                    + self.v_cache.iter().map(|v| v.len()).sum::<usize>())
                    * 4
            }
            KvCacheQuant::F16 => {
                (self.k_cache_f16.iter().map(|v| v.len()).sum::<usize>()
                    + self.v_cache_f16.iter().map(|v| v.len()).sum::<usize>())
                    * 2
            }
            KvCacheQuant::Q8_0 => {
                self.k_cache_q8
                    .iter()
                    .map(|e| e.qs.len() + e.scales.len() * 2)
                    .sum::<usize>()
                    + self
                        .v_cache_q8
                        .iter()
                        .map(|e| e.qs.len() + e.scales.len() * 2)
                        .sum::<usize>()
            }
        }
    }

    pub fn forward_attention_core(
        &mut self,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let n_head = self.n_head;
        let n_head_kv = self.n_head_kv;
        let head_dim = self.head_dim;
        let n_groups = n_head / n_head_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let rope_base = self.rope_base;
        let is_split = self.rope_style == "split";
        let mut q_rope = q;
        if q_rope.len() < n_head * head_dim {
            q_rope.resize(n_head * head_dim, 0.0);
        }
        let mut k_rope = k;
        if k_rope.len() < n_head_kv * head_dim {
            k_rope.resize(n_head_kv * head_dim, 0.0);
        }
        let mut v_buf = v;
        if v_buf.len() < n_head_kv * head_dim {
            v_buf.resize(n_head_kv * head_dim, 0.0);
        }

        if let Some(ref qn) = self.q_norm {
            apply_head_rms_norm(&mut q_rope, n_head, head_dim, qn, self.eps);
        }
        if let Some(ref kn) = self.k_norm {
            apply_head_rms_norm(&mut k_rope, n_head_kv, head_dim, kn, self.eps);
        }

        apply_rope_heads_f64(
            &mut q_rope,
            n_head,
            head_dim,
            pos,
            rope_base,
            is_split,
            false,
        );
        apply_rope_heads_f64(
            &mut k_rope,
            n_head_kv,
            head_dim,
            pos,
            rope_base,
            is_split,
            false,
        );

        let seq_len = match self.kv_quant {
            KvCacheQuant::F32 => {
                self.k_cache.push(k_rope);
                self.v_cache.push(v_buf);
                self.k_cache.len()
            }
            KvCacheQuant::F16 => {
                self.k_cache_f16
                    .push(k_rope.iter().map(|&x| half::f16::from_f32(x)).collect());
                self.v_cache_f16
                    .push(v_buf.iter().map(|&x| half::f16::from_f32(x)).collect());
                self.k_cache_f16.len()
            }
            KvCacheQuant::Q8_0 => {
                self.k_cache_q8
                    .push(KvQ8Entry::quantize(&k_rope, n_head_kv, head_dim));
                self.v_cache_q8
                    .push(KvQ8Entry::quantize(&v_buf, n_head_kv, head_dim));
                self.k_cache_q8.len()
            }
        };

        let kv_quant = self.kv_quant;
        let compute_head = |h: usize| -> Vec<f32> {
            let kv_h = h / n_groups;
            let kv_h_off = kv_h * head_dim;
            let q_slice = &q_rope[h * head_dim..(h + 1) * head_dim];
            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = -f32::INFINITY;

            match kv_quant {
                KvCacheQuant::F32 => {
                    for t in 0..seq_len {
                        let k_head = &self.k_cache[t][kv_h_off..kv_h_off + head_dim];
                        let s = unsafe { dot_product(q_slice, k_head) } * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                }
                KvCacheQuant::F16 => {
                    for t in 0..seq_len {
                        let k_head = &self.k_cache_f16[t][kv_h_off..kv_h_off + head_dim];
                        let mut acc = 0.0f32;
                        for i in 0..head_dim {
                            acc += q_slice[i] * k_head[i].to_f32();
                        }
                        let s = acc * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                }
                KvCacheQuant::Q8_0 => {
                    for t in 0..seq_len {
                        let entry = &self.k_cache_q8[t];
                        let k_scale = entry.scales[kv_h].to_f32();
                        let k_qs = &entry.qs[kv_h_off..kv_h_off + head_dim];
                        let mut acc = 0.0f32;
                        for i in 0..head_dim {
                            acc += q_slice[i] * (k_qs[i] as f32);
                        }
                        let s = acc * k_scale * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                }
            }

            let mut sum_e = 0.0f32;
            for t in 0..seq_len {
                scores[t] = (scores[t] - max_s).exp();
                sum_e += scores[t];
            }
            let inv_s = 1.0 / (sum_e + 1e-12);
            let mut head_out = vec![0.0f32; head_dim];

            match kv_quant {
                KvCacheQuant::F32 => {
                    for t in 0..seq_len {
                        let w = scores[t] * inv_s;
                        let v_head = &self.v_cache[t][kv_h_off..kv_h_off + head_dim];
                        for i in 0..head_dim {
                            head_out[i] += w * v_head[i];
                        }
                    }
                }
                KvCacheQuant::F16 => {
                    for t in 0..seq_len {
                        let w = scores[t] * inv_s;
                        let v_head = &self.v_cache_f16[t][kv_h_off..kv_h_off + head_dim];
                        for i in 0..head_dim {
                            head_out[i] += w * v_head[i].to_f32();
                        }
                    }
                }
                KvCacheQuant::Q8_0 => {
                    for t in 0..seq_len {
                        let entry = &self.v_cache_q8[t];
                        let w = scores[t] * inv_s * entry.scales[kv_h].to_f32();
                        let v_qs = &entry.qs[kv_h_off..kv_h_off + head_dim];
                        for i in 0..head_dim {
                            head_out[i] += w * (v_qs[i] as f32);
                        }
                    }
                }
            }

            head_out
        };
        let heads_out: Vec<Vec<f32>> = if n_head * seq_len < 4096 {
            (0..n_head).map(compute_head).collect()
        } else {
            (0..n_head).into_par_iter().map(compute_head).collect()
        };

        let mut attn_out = vec![0.0f32; n_head * head_dim];
        for h in 0..n_head {
            let start = h * head_dim;
            attn_out[start..start + head_dim].copy_from_slice(&heads_out[h]);
        }
        Ok(attn_out)
    }

    pub fn clear_cache_core(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
        self.k_cache_f16.clear();
        self.v_cache_f16.clear();
        self.k_cache_q8.clear();
        self.v_cache_q8.clear();
        self.cached_token_ids.clear();
    }

    pub fn truncate_cache(&mut self, new_len: usize) {
        self.k_cache.truncate(new_len);
        self.v_cache.truncate(new_len);
        self.k_cache_f16.truncate(new_len);
        self.v_cache_f16.truncate(new_len);
        self.k_cache_q8.truncate(new_len);
        self.v_cache_q8.truncate(new_len);
        self.cached_token_ids.truncate(new_len);
    }

    pub fn k_cache_len(&self) -> usize {
        if !self.k_cache.is_empty() {
            return self.k_cache.len();
        }
        match self.kv_quant {
            KvCacheQuant::F32 => self.k_cache.len(),
            KvCacheQuant::F16 => self.k_cache_f16.len(),
            KvCacheQuant::Q8_0 => self.k_cache_q8.len(),
        }
    }

    /// Forward de atención que además devuelve (salida, pesos softmax, q_rope)
    /// para poder hacer el backward con caché de activaciones (sin re-forward).
    pub fn forward_attention_cached(
        &mut self,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let n_head = self.n_head;
        let n_head_kv = self.n_head_kv;
        let head_dim = self.head_dim;
        let n_groups = n_head / n_head_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let (mut q_rope, mut k_rope) = (q, k);
        if let Some(ref qn) = self.q_norm {
            apply_head_rms_norm(&mut q_rope, n_head, head_dim, qn, self.eps);
        }
        if let Some(ref kn) = self.k_norm {
            apply_head_rms_norm(&mut k_rope, n_head_kv, head_dim, kn, self.eps);
        }
        let is_split = self.rope_style == "split";
        apply_rope_heads_f64(
            &mut q_rope,
            n_head,
            head_dim,
            pos,
            self.rope_base,
            is_split,
            false,
        );
        apply_rope_heads_f64(
            &mut k_rope,
            n_head_kv,
            head_dim,
            pos,
            self.rope_base,
            is_split,
            false,
        );
        self.k_cache.push(k_rope);
        self.v_cache.push(v);
        let seq_len = self.k_cache.len();

        let compute_head_cached = |h: usize| -> (Vec<f32>, Vec<f32>) {
            let kv_h = h / n_groups;
            let kv_h_off = kv_h * head_dim;
            let q_slice = &q_rope[h * head_dim..(h + 1) * head_dim];
            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = -f32::INFINITY;
            for t in 0..seq_len {
                let k_head = &self.k_cache[t][kv_h_off..kv_h_off + head_dim];
                let s = unsafe { dot_product(q_slice, k_head) } * scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for t in 0..seq_len {
                scores[t] = (scores[t] - max_s).exp();
                sum_e += scores[t];
            }
            let inv_s = 1.0 / (sum_e + 1e-12);
            let weights: Vec<f32> = scores.iter().map(|s| s * inv_s).collect();
            let mut head_out = vec![0.0f32; head_dim];
            for t in 0..seq_len {
                let w = weights[t];
                let v_head = &self.v_cache[t][kv_h_off..kv_h_off + head_dim];
                for i in 0..head_dim {
                    head_out[i] += w * v_head[i];
                }
            }
            (head_out, weights)
        };
        let heads_out: Vec<(Vec<f32>, Vec<f32>)> = if n_head * seq_len < 4096 {
            (0..n_head).map(compute_head_cached).collect()
        } else {
            (0..n_head)
                .into_par_iter()
                .map(compute_head_cached)
                .collect()
        };

        let mut attn_out = vec![0.0f32; n_head * head_dim];
        let mut all_weights = vec![0.0f32; n_head * seq_len];
        for h in 0..n_head {
            let start = h * head_dim;
            attn_out[start..start + head_dim].copy_from_slice(&heads_out[h].0);
            all_weights[h * seq_len..(h + 1) * seq_len].copy_from_slice(&heads_out[h].1);
        }
        Ok((attn_out, all_weights, q_rope))
    }

    /// Backward de atención para el paso actual (sin re-forward).
    /// Devuelve (d_q_unrotado, d_k_actual, d_v_actual). Los gradientes de
    /// atención fluyen SOLO al token actual (pos = cache_len - 1); el cache
    /// de tokens pasados no recibe gradientes aquí (se entrena por token).
    pub fn backward_attention_core(
        &mut self,
        d_attn_out: &[f32],
        q_rope: &[f32],
        softmax_weights: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let n_head = self.n_head;
        let n_head_kv = self.n_head_kv;
        let head_dim = self.head_dim;
        let n_groups = n_head / n_head_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let seq_len = self.k_cache.len();
        let pos = seq_len.saturating_sub(1);
        let t_last = seq_len - 1;

        let mut d_q = vec![0.0f32; n_head * head_dim];
        let mut d_k = vec![0.0f32; n_head_kv * head_dim];
        let mut d_v = vec![0.0f32; n_head_kv * head_dim];

        for h in 0..n_head {
            let kv_h = h / n_groups;
            let kv_h_off = kv_h * head_dim;
            let q_off = h * head_dim;
            let mut d_w = vec![0.0f32; seq_len];
            for t in 0..seq_len {
                let v_head = &self.v_cache[t][kv_h_off..kv_h_off + head_dim];
                d_w[t] = unsafe { dot_product(&d_attn_out[q_off..q_off + head_dim], v_head) };
            }
            // softmax backward: d_s_t = w_t*(d_w_t - Σ w*d_w)
            let mut dot_wd = 0.0f32;
            for t in 0..seq_len {
                dot_wd += softmax_weights[h * seq_len + t] * d_w[t];
            }
            for t in 0..seq_len {
                let w = softmax_weights[h * seq_len + t];
                let d_s = w * (d_w[t] - dot_wd) * scale;
                let k_head = &self.k_cache[t][kv_h_off..kv_h_off + head_dim];
                for i in 0..head_dim {
                    d_q[q_off + i] += d_s * k_head[i];
                }
                if t == t_last {
                    for i in 0..head_dim {
                        d_k[kv_h_off + i] += d_s * q_rope[q_off + i];
                    }
                }
            }
            // d_v
            for i in 0..head_dim {
                d_v[kv_h_off + i] += softmax_weights[h * seq_len + t_last] * d_attn_out[q_off + i];
            }
        }

        // Invertir RoPE sobre d_q y d_k (la rotación es ortogonal: rotar por -theta)
        let is_split = self.rope_style == "split";
        apply_rope_heads_f64(
            &mut d_q,
            n_head,
            head_dim,
            pos,
            self.rope_base,
            is_split,
            true,
        );
        apply_rope_heads_f64(
            &mut d_k,
            n_head_kv,
            head_dim,
            pos,
            self.rope_base,
            is_split,
            true,
        );
        Ok((d_q, d_k, d_v))
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl GenomicAttention {
    #[new]
    #[pyo3(signature = (n_head, n_head_kv, head_dim, rmsnorm_weight=Vec::new(), eps=1e-6, rope_base=10000.0, rope_style="split".to_string()))]
    pub fn py_new(
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        rmsnorm_weight: Vec<f32>,
        eps: f32,
        rope_base: f32,
        rope_style: String,
    ) -> Self {
        GenomicAttention::new(
            n_head,
            n_head_kv,
            head_dim,
            rmsnorm_weight,
            eps,
            rope_base,
            rope_style,
        )
    }
    pub fn forward_attention(
        &mut self,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        pos: usize,
    ) -> PyResult<Vec<f32>> {
        self.forward_attention_core(q, k, v, pos)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
    pub fn clear_cache(&mut self) -> PyResult<()> {
        self.clear_cache_core();
        Ok(())
    }
}

/// Tipo de Atención Soportada en GAJE (GQA o MLA)
#[derive(Clone)]
pub enum AttentionKind {
    Gqa(GenomicAttention),
    Mla(MlaAttention),
}

/// Capa de Atención Latente Multi-Head (MLA - Multi-Head Latent Attention)
/// Arquitectura nativa para DeepSeek V2/V3/R1.
/// Comprime la memoria KV en un vector latente de baja dimensión `c_kv`,
/// reduciendo el consumo de VRAM/RAM hasta un 93% en inferencia larga.
#[derive(Clone)]
pub struct MlaAttention {
    pub n_head: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rmsnorm_weight: Vec<f32>,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_style: String,
    /// Caché latente KV: [seq_len, kv_lora_rank]
    pub kv_latent_cache: Vec<Vec<f32>>,
    /// Caché de claves desacopladas RoPE: [seq_len, qk_rope_head_dim]
    pub k_rope_cache: Vec<Vec<f32>>,
    /// Matriz de descompresión de claves NoPE: [kv_lora_rank, n_head * qk_nope_head_dim] (opcional si precalculada)
    pub w_uk: Option<Vec<f32>>,
    /// Matriz de descompresión de valores: [kv_lora_rank, n_head * v_head_dim] (opcional si precalculada)
    pub w_uv: Option<Vec<f32>>,
}

impl MlaAttention {
    pub fn new(
        n_head: usize,
        q_lora_rank: usize,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
        rmsnorm_weight: Vec<f32>,
        eps: f32,
        rope_base: f32,
        rope_style: String,
    ) -> Self {
        Self {
            n_head,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            rmsnorm_weight,
            eps,
            rope_base,
            rope_style,
            kv_latent_cache: Vec::new(),
            k_rope_cache: Vec::new(),
            w_uk: None,
            w_uv: None,
        }
    }

    pub fn clear_cache(&mut self) {
        self.kv_latent_cache.clear();
        self.k_rope_cache.clear();
    }

    pub fn cache_len(&self) -> usize {
        self.kv_latent_cache.len()
    }

    /// Forward principal de MLA:
    /// - `q_nope`: queries desacopladas no-rotativas [n_head * qk_nope_head_dim]
    /// - `q_rope`: queries desacopladas rotativas [n_head * qk_rope_head_dim]
    /// - `kv_latent`: vector latente comprimido c_kv [kv_lora_rank]
    /// - `k_rope`: clave rotativa desacoplada [qk_rope_head_dim]
    /// - `pos`: posición del token actual en la secuencia
    pub fn forward_mla_core(
        &mut self,
        q_nope: &[f32],
        q_rope: &[f32],
        kv_latent: Vec<f32>,
        mut k_rope: Vec<f32>,
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let n_head = self.n_head;
        let nope_dim = self.qk_nope_head_dim;
        let rope_dim = self.qk_rope_head_dim;
        let v_dim = self.v_head_dim;
        let total_q_dim = nope_dim + rope_dim;
        let scale = 1.0 / (total_q_dim as f32).sqrt();

        // 1. Asegurar dimensiones y aplicar RoPE a q_rope y k_rope
        let mut q_nope_buf = q_nope.to_vec();
        if q_nope_buf.len() < n_head * nope_dim {
            q_nope_buf.resize(n_head * nope_dim, 0.0);
        }

        let mut q_rope_rot = q_rope.to_vec();
        if q_rope_rot.len() < n_head * rope_dim {
            q_rope_rot.resize(n_head * rope_dim, 0.0);
        }

        if k_rope.len() < rope_dim {
            k_rope.resize(rope_dim, 0.0);
        }

        let rope_base = self.rope_base;
        let is_split = self.rope_style == "split";

        // Rotar queries rope por cabeza y k_rope compartido (precisión f64)
        apply_rope_heads_f64(
            &mut q_rope_rot,
            n_head,
            rope_dim,
            pos,
            rope_base,
            is_split,
            false,
        );
        apply_rope_heads_f64(&mut k_rope, 1, rope_dim, pos, rope_base, is_split, false);

        // 2. Guardar en caché latente (zero-copy / mínimo consumo)
        self.kv_latent_cache.push(kv_latent);
        self.k_rope_cache.push(k_rope);
        let seq_len = self.kv_latent_cache.len();

        // 3. Cómputo de atención por cabeza
        let compute_mla_head = |h: usize| -> Vec<f32> {
            let q_nope_slice = &q_nope_buf[h * nope_dim..(h + 1) * nope_dim];
            let q_rope_slice = &q_rope_rot[h * rope_dim..(h + 1) * rope_dim];

            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = -f32::INFINITY;

            for t in 0..seq_len {
                let s_rope = unsafe { dot_product(q_rope_slice, &self.k_rope_cache[t]) };

                let s_nope = if let Some(ref w_uk) = self.w_uk {
                    let mut k_nope_head = vec![0.0f32; nope_dim];
                    let c_kv = &self.kv_latent_cache[t];
                    for d in 0..nope_dim {
                        let mut dot = 0.0f32;
                        for r in 0..self.kv_lora_rank {
                            let w_idx = r * (n_head * nope_dim) + (h * nope_dim + d);
                            dot += c_kv[r] * w_uk[w_idx];
                        }
                        k_nope_head[d] = dot;
                    }
                    unsafe { dot_product(q_nope_slice, &k_nope_head) }
                } else {
                    0.0f32
                };

                let s = (s_nope + s_rope) * scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            // Softmax
            let mut sum_e = 0.0f32;
            for t in 0..seq_len {
                scores[t] = (scores[t] - max_s).exp();
                sum_e += scores[t];
            }
            let inv_s = 1.0 / (sum_e + 1e-12);

            // Agregación de valores V
            let mut head_out = vec![0.0f32; v_dim];
            for t in 0..seq_len {
                let w = scores[t] * inv_s;
                if let Some(ref w_uv) = self.w_uv {
                    let c_kv = &self.kv_latent_cache[t];
                    for d in 0..v_dim {
                        let mut v_val = 0.0f32;
                        for r in 0..self.kv_lora_rank {
                            let w_idx = r * (n_head * v_dim) + (h * v_dim + d);
                            v_val += c_kv[r] * w_uv[w_idx];
                        }
                        head_out[d] += w * v_val;
                    }
                }
            }
            head_out
        };
        let heads_out: Vec<Vec<f32>> = if n_head * seq_len < 4096 {
            (0..n_head).map(compute_mla_head).collect()
        } else {
            (0..n_head).into_par_iter().map(compute_mla_head).collect()
        };

        // 4. Concatenar salida de todas las cabezas
        let mut attn_out = vec![0.0f32; n_head * v_dim];
        for h in 0..n_head {
            let start = h * v_dim;
            attn_out[start..start + v_dim].copy_from_slice(&heads_out[h]);
        }

        Ok(attn_out)
    }
}
