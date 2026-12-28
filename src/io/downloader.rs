//! Motor nativo de descargas multi-stream concurrentes estilo DNF / hf_transfer para modelos GAJE.
//!
//! Implementa:
//! - Petición inicial HEAD/Range para detección de tamaño total y soporte de HTTP 206 Partial Content.
//! - Pre-asignación zero-copy del archivo en disco (`File::set_len`) para eliminar fragmentación.
//! - Descarga multi-stream particionada en N hilos con Rayon.
//! - Escritura concurrente por offsets exactos en el archivo parcial.
//! - Telemetría en tiempo real con velocidad (MB/s), ETA y barra de progreso (`indicatif`).
//! - Descarga atómica con archivo temporal `.part` y reemplazo atómico para evitar corrupción.

#[cfg(feature = "native")]
use indicatif::{ProgressBar, ProgressStyle};
#[cfg(feature = "native")]
use std::fs::{File, OpenOptions};
#[cfg(feature = "native")]
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(feature = "native")]
use std::path::Path;
use std::path::PathBuf;
#[cfg(feature = "native")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(feature = "native")]
use std::sync::Arc;
#[cfg(feature = "native")]
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DownloadOptions {
    pub concurrency: usize,
    pub chunk_size_min: u64,
    pub user_agent: String,
    pub expected_sha256: Option<String>,
    pub resume: bool,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            concurrency: 8,
            chunk_size_min: 2 * 1024 * 1024, // 2 MB mínimo por chunk
            user_agent: "GAJE-Helix-Engine/1.7.4 (Rust; Native-Downloader)".to_string(),
            expected_sha256: None,
            resume: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DownloadStats {
    pub total_bytes: u64,
    pub elapsed_secs: f64,
    pub speed_mb_s: f64,
    pub destination: PathBuf,
    pub sha256: Option<String>,
}

/// Implementación ligera FIPS 180-4 SHA-256 sin dependencias externas.
struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256Hasher {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{:08x}", word));
        }
        out
    }
}

/// Calcula el hash SHA-256 hexadecimal en minúsculas de un slice en memoria.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize_hex()
}

#[cfg(feature = "native")]
/// Calcula el hash SHA-256 hexadecimal en minúsculas de un archivo en disco por streaming.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

#[derive(Debug, Clone)]
pub struct CatalogEntry {
    pub alias: &'static str,
    pub filename: &'static str,
    pub repo_id: &'static str,
    pub quant_profile: &'static str,
    pub status: &'static str,
}

#[derive(Debug, Clone)]
pub struct CatalogCheckResult {
    pub entry: CatalogEntry,
    pub url: String,
    pub status_code: u16,
    pub available: bool,
    pub size_bytes: u64,
    pub error: Option<String>,
}

/// Catálogo canónico de modelos `.gaje` de GAJE Helix.
pub const OFFICIAL_CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        alias: "pico",
        filename: "smollm2_135m.gaje",
        repo_id: "eaguilar/gaje-models",
        quant_profile: "Q4_0 + Q8_0 tied",
        status: "production",
    },
    CatalogEntry {
        alias: "nano",
        filename: "qwen2_5_0_5b.gaje",
        repo_id: "eaguilar/gaje-models",
        quant_profile: "Q4_0 + Q8_0 tied",
        status: "production",
    },
    CatalogEntry {
        alias: "1.5b",
        filename: "gaje_nano_1.5b.gaje",
        repo_id: "eaguilar/gaje-models",
        quant_profile: "Q4_0 + Q8_0 tied",
        status: "production",
    },
    CatalogEntry {
        alias: "prime",
        filename: "gaje_prime_3b.gaje",
        repo_id: "eaguilar/gaje-models",
        quant_profile: "Q4_0 + Q8_0 tied",
        status: "production",
    },
    CatalogEntry {
        alias: "max",
        filename: "max.gaje",
        repo_id: "eaguilar/gaje-models",
        quant_profile: "Q2_0 Born",
        status: "experimental",
    },
    CatalogEntry {
        alias: "max-pro",
        filename: "max_512_pro.gaje",
        repo_id: "eaguilar/gaje-models",
        quant_profile: "Q2_0 Born",
        status: "experimental",
    },
];

/// Resuelve un identificador de modelo o URL directa al endpoint real de Hugging Face.
pub fn resolve_model_url(model_identifier: &str) -> (String, String) {
    if model_identifier.starts_with("http://") || model_identifier.starts_with("https://") {
        let filename = model_identifier
            .split('?')
            .next()
            .unwrap_or(model_identifier)
            .split('/')
            .next_back()
            .filter(|s| !s.is_empty())
            .unwrap_or("model.gaje")
            .to_string();
        return (model_identifier.to_string(), filename);
    }

    let (repo_id, filename) = match model_identifier {
        "max.gaje" | "max" => ("eaguilar/gaje-models", "max.gaje"),
        "max_512_pro.gaje" | "max_512_pro" | "max-pro" => {
            ("eaguilar/gaje-models", "max_512_pro.gaje")
        }
        "smollm2_135m.gaje"
        | "smollm2_135m"
        | "gaje_pico_135m.gaje"
        | "gaje_pico_135m"
        | "pico"
        | "135m" => ("eaguilar/gaje-models", "smollm2_135m.gaje"),
        "gaje_pico_135m.flat" => ("eaguilar/gaje-models", "gaje_pico_135m.flat"),
        "qwen2_5_0_5b.gaje"
        | "qwen2_5_0_5b"
        | "gaje_nano_0_5b.gaje"
        | "gaje_nano_0_5b"
        | "nano_0_5b"
        | "nano"
        | "qwen_0_5b"
        | "0.5b"
        | "qwen2.5-0.5b" => ("eaguilar/gaje-models", "qwen2_5_0_5b.gaje"),
        "gaje_nano_0_5b.flat" => ("eaguilar/gaje-models", "gaje_nano_0_5b.flat"),
        "gaje_nano_1.5b.gaje" | "gaje_nano_1.5b" | "1.5b" => {
            ("eaguilar/gaje-models", "gaje_nano_1.5b.gaje")
        }
        "gaje_nano_1.5b.flat" => ("eaguilar/gaje-models", "gaje_nano_1.5b.flat"),
        "gaje_coder_3b.gaje" | "gaje_coder_3b" | "coder" | "coder_3b" => {
            ("eaguilar/gaje-models", "gaje_coder_3b.gaje")
        }
        "gaje_coder_3b.flat" => ("eaguilar/gaje-models", "gaje_coder_3b.flat"),
        "gaje_prime_3b.gaje" | "gaje_prime_3b" | "prime" | "3b" => {
            ("eaguilar/gaje-models", "gaje_prime_3b.gaje")
        }
        "gaje_prime_3b.flat" => ("eaguilar/gaje-models", "gaje_prime_3b.flat"),
        "gaje_ultra_7b.gaje" | "gaje_ultra_7b" | "ultra" | "7b" => {
            ("eaguilar/gaje-models", "gaje_ultra_7b.gaje")
        }
        "gaje_ultra_7b.flat" => ("eaguilar/gaje-models", "gaje_ultra_7b.flat"),
        "deepseek_r1_1.5b.gaje" | "deepseek_r1_1.5b" | "deepseek-r1" | "r1" | "r1-1.5b" => {
            ("eaguilar/gaje-models", "deepseek_r1_distill_qwen_1.5b.gaje")
        }
        "deepseek_r1_1.5b.flat" => ("eaguilar/gaje-models", "deepseek_r1_distill_qwen_1.5b.flat"),
        "deepseek_r1_7b.gaje" | "deepseek_r1_7b" | "deepseek-r1-7b" | "r1-7b" => {
            ("eaguilar/gaje-models", "deepseek_r1_distill_qwen_7b.gaje")
        }
        "deepseek_r1_7b.flat" => ("eaguilar/gaje-models", "deepseek_r1_distill_qwen_7b.flat"),
        "gaje_gemma_2b.gaje" | "gaje_gemma_2b" | "gemma_2b" | "gemma-2b" | "gemma-2" | "gemma" => {
            ("eaguilar/gaje-models", "gaje_gemma_2b.gaje")
        }
        "gaje_gemma_2b.flat" => ("eaguilar/gaje-models", "gaje_gemma_2b.flat"),
        custom => {
            if custom.contains('/') {
                let parts: Vec<&str> = custom.split('/').collect();
                let last = parts.last().copied().unwrap_or("model.gaje");
                let fname = if last.ends_with(".flat") || last.ends_with(".gaje") {
                    last
                } else {
                    "model.gaje"
                };
                (custom, fname)
            } else {
                let fname = if custom.ends_with(".flat") || custom.ends_with(".gaje") {
                    custom
                } else {
                    "model.gaje"
                };
                let repo = format!(
                    "eaguilar/{}",
                    custom.trim_end_matches(".flat").trim_end_matches(".gaje")
                );
                return (
                    format!("https://huggingface.co/{}/resolve/main/{}", repo, fname),
                    fname.to_string(),
                );
            }
        }
    };

    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        repo_id, filename
    );
    (url, filename.to_string())
}

#[cfg(feature = "native")]
/// Descarga un archivo a máxima velocidad utilizando streams paralelos HTTP Range.
pub fn download_model(
    model_identifier: &str,
    target_dir: Option<&Path>,
    options: Option<DownloadOptions>,
    running: Option<Arc<AtomicBool>>,
) -> Result<DownloadStats, Box<dyn std::error::Error + Send + Sync>> {
    let (url, filename) = resolve_model_url(model_identifier);
    let out_dir = target_dir.unwrap_or_else(|| Path::new("models"));
    std::fs::create_dir_all(out_dir)?;
    let destination = out_dir.join(filename);

    download_file_direct(&url, &destination, options, running)
}

#[cfg(feature = "native")]
/// Descarga un archivo desde una URL directa hacia una ruta de destino local.
pub fn download_file_direct(
    url: &str,
    destination: &Path,
    options: Option<DownloadOptions>,
    running: Option<Arc<AtomicBool>>,
) -> Result<DownloadStats, Box<dyn std::error::Error + Send + Sync>> {
    let opts = options.unwrap_or_default();
    let agent = ureq::AgentBuilder::new()
        .user_agent(&opts.user_agent)
        .timeout(std::time::Duration::from_secs(45))
        .build();

    println!("⚡ [GAJE-Downloader] Conectando con: {}", url);

    // 1. Petición inicial HEAD / probe para determinar Content-Length y soporte de Range
    let head_resp = agent.head(url).call();
    let (content_length, supports_range) = match head_resp {
        Ok(resp) => {
            let len = resp
                .header("content-length")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let accept_ranges = resp
                .header("accept-ranges")
                .map(|v| v.to_lowercase().contains("bytes"))
                .unwrap_or(false);
            (len, accept_ranges)
        }
        Err(_) => {
            // Fallback con GET Range 0-0 si HEAD no está permitido por el CDN
            let probe = agent.get(url).set("Range", "bytes=0-0").call();
            match probe {
                Ok(resp) => {
                    let len = resp
                        .header("content-range")
                        .and_then(|cr| cr.split('/').next_back())
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0);
                    let is_partial = resp.status() == 206;
                    (len, is_partial)
                }
                Err(e) => {
                    let msg = e.to_string();
                    if msg.contains("404") {
                        return Err(format!(
                            "Modelo no encontrado en remoto (404): {}. Ejecuta 'gaje-cli models verify-catalog' para inspeccionar el catálogo remoto, pasa una URL HTTPS directa, o exporta un GGUF local con 'gaje-cli export-flat <modelo.gguf> -o <salida.gaje>'",
                            url
                        )
                        .into());
                    }
                    return Err(format!("Error conectando con el servidor remoto: {}", e).into());
                }
            }
        }
    };

    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let part_file_path = PathBuf::from(format!("{}.part", destination.display()));
    let existing_part_len = if opts.resume && part_file_path.exists() {
        std::fs::metadata(&part_file_path)
            .map(|m| m.len())
            .unwrap_or(0)
    } else {
        0
    };
    let can_resume_linear = opts.resume
        && supports_range
        && content_length > 0
        && existing_part_len > 0
        && existing_part_len < content_length;
    let start_time = Instant::now();

    println!(
        "📦 [GAJE-Downloader] Tamaño: {:.2} MB | Range HTTP 206: {}",
        content_length as f64 / (1024.0 * 1024.0),
        if can_resume_linear {
            "Reanudando descarga parcial (HTTP Range)"
        } else if supports_range {
            "Soportado (Multi-Stream Activo)"
        } else {
            "No soportado (1 Stream Lineal)"
        }
    );

    // 2. Si reanuda descarga parcial, no soporta Range, el archivo es < 4 MB o concurrency es 1 -> Descarga lineal
    if can_resume_linear
        || !supports_range
        || content_length < 4 * 1024 * 1024
        || opts.concurrency <= 1
    {
        let (mut file, resp, mut downloaded) = if can_resume_linear {
            let range_hdr = format!("bytes={}-", existing_part_len);
            let resp = agent
                .get(url)
                .set("Range", &range_hdr)
                .call()
                .map_err(|e| {
                    format!(
                        "Error reanudando descarga ({}) en {}: {}",
                        range_hdr, url, e
                    )
                })?;
            if resp.status() == 206 {
                let f = OpenOptions::new().append(true).open(&part_file_path)?;
                (f, resp, existing_part_len)
            } else {
                let f = File::create(&part_file_path)?;
                (f, resp, 0u64)
            }
        } else {
            let f = File::create(&part_file_path)?;
            let resp = agent.get(url).call().map_err(|e| {
                let msg = e.to_string();
                if msg.contains("404") {
                    format!(
                        "Modelo no encontrado en remoto (404): {}. Ejecuta 'gaje-cli models verify-catalog' para inspeccionar el catálogo remoto o usa 'gaje-cli export-flat' con un GGUF local.",
                        url
                    )
                } else {
                    format!("Error descargando {}: {}", url, e)
                }
            })?;
            (f, resp, 0u64)
        };
        let mut reader = resp.into_reader();

        let pb = ProgressBar::new(content_length);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{spinner:.green} [{elapsed_precise}] [{bar:38.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA: {eta})")
                .unwrap_or_else(|_| ProgressStyle::default_bar())
                .progress_chars("━╸━"),
        );
        pb.set_position(downloaded);

        let mut buf = [0u8; 64 * 1024];
        loop {
            if let Some(ref r) = running {
                if !r.load(Ordering::Relaxed) {
                    if !(opts.resume && supports_range) {
                        let _ = std::fs::remove_file(&part_file_path);
                    }
                    return Err("Descarga cancelada por el usuario".into());
                }
            }
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            downloaded += n as u64;
            pb.set_position(downloaded);
        }
        pb.finish_with_message("Descarga completada");
    } else {
        // 3. Descarga Multi-Stream Paralela estilo DNF / hf_transfer
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&part_file_path)?;

        // Pre-asignación en disco zero-copy
        file.set_len(content_length)?;
        drop(file);

        let num_workers = opts
            .concurrency
            .min((content_length / opts.chunk_size_min).max(1) as usize);
        let chunk_size = (content_length + num_workers as u64 - 1) / num_workers as u64;

        let pb = ProgressBar::new(content_length);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{spinner:.green} [{elapsed_precise}] [{bar:38.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA: {eta}) [Streams: {msg}]")
                .unwrap_or_else(|_| ProgressStyle::default_bar())
                .progress_chars("━╸━"),
        );
        pb.set_message(format!("{}", num_workers));

        let pb_arc = Arc::new(pb);
        let downloaded_bytes = Arc::new(AtomicU64::new(0));

        use rayon::prelude::*;
        let chunks: Vec<(usize, u64, u64)> = (0..num_workers)
            .map(|i| {
                let start = i as u64 * chunk_size;
                let end = (start + chunk_size - 1).min(content_length - 1);
                (i, start, end)
            })
            .collect();

        let errors: Vec<_> = chunks
            .into_par_iter()
            .map(|(_worker_id, start, end)| -> Result<(), String> {
                let mut chunk_file = OpenOptions::new()
                    .write(true)
                    .open(&part_file_path)
                    .map_err(|e| format!("Error abriendo archivo parcial: {}", e))?;

                chunk_file
                    .seek(SeekFrom::Start(start))
                    .map_err(|e| format!("Error en seek: {}", e))?;

                let range_header = format!("bytes={}-{}", start, end);
                let resp = agent
                    .get(url)
                    .set("Range", &range_header)
                    .call()
                    .map_err(|e| format!("Error en petición Range {}: {}", range_header, e))?;

                let mut reader = resp.into_reader();
                let mut buf = vec![0u8; 128 * 1024]; // Buffer de 128 KB
                let mut remaining = end - start + 1;

                while remaining > 0 {
                    if let Some(ref r) = running {
                        if !r.load(Ordering::Relaxed) {
                            return Err("Descarga cancelada".into());
                        }
                    }
                    let to_read = (buf.len() as u64).min(remaining) as usize;
                    let n = reader
                        .read(&mut buf[..to_read])
                        .map_err(|e| format!("Error leyendo socket: {}", e))?;
                    if n == 0 {
                        break;
                    }

                    chunk_file
                        .write_all(&buf[..n])
                        .map_err(|e| format!("Error escribiendo a disco: {}", e))?;

                    remaining -= n as u64;
                    downloaded_bytes.fetch_add(n as u64, Ordering::Relaxed);
                    pb_arc.inc(n as u64);
                }

                Ok(())
            })
            .filter_map(|r| r.err())
            .collect();

        if !errors.is_empty() {
            let _ = std::fs::remove_file(&part_file_path);
            return Err(format!("Fallo en descarga multi-stream: {}", errors.join("; ")).into());
        }

        pb_arc.finish_with_message("Descarga OK");
    }

    // Verificación SHA-256 post-descarga (antes del reemplazo atómico)
    let verified_sha256 = if let Some(ref expected) = opts.expected_sha256 {
        let actual = sha256_file(&part_file_path)?;
        let exp_norm = expected.trim().to_ascii_lowercase();
        if actual != exp_norm {
            let _ = std::fs::remove_file(&part_file_path);
            return Err(format!(
                "Integridad SHA-256 fallida para {}: esperado {}, obtenido {}",
                destination.display(),
                exp_norm,
                actual
            )
            .into());
        }
        println!("🔐 [GAJE-Downloader] SHA-256 verificado: {}", actual);
        Some(actual)
    } else {
        None
    };

    // Reemplazo atómico
    if destination.exists() {
        std::fs::remove_file(destination)?;
    }
    std::fs::rename(&part_file_path, destination)?;

    let elapsed = start_time.elapsed().as_secs_f64();
    let speed_mb_s = if elapsed > 0.0 {
        (content_length as f64 / (1024.0 * 1024.0)) / elapsed
    } else {
        0.0
    };

    println!(
        "\n✅ [GAJE-Downloader] Modelo guardado en: {:?}\n   Velocidad Promedio: {:.2} MB/s | Tiempo: {:.2}s",
        destination, speed_mb_s, elapsed
    );

    Ok(DownloadStats {
        total_bytes: content_length,
        elapsed_secs: elapsed,
        speed_mb_s,
        destination: destination.to_path_buf(),
        sha256: verified_sha256,
    })
}

#[cfg(feature = "native")]
/// Verifica mediante HTTP HEAD (con fallback GET Range 0-0) la disponibilidad remota del catálogo oficial.
pub fn verify_catalog(include_experimental: bool, timeout_secs: u64) -> Vec<CatalogCheckResult> {
    let agent = ureq::AgentBuilder::new()
        .user_agent("GAJE-Helix-Engine/1.7.4 (Rust; Catalog-Verifier)")
        .timeout(std::time::Duration::from_secs(timeout_secs.max(1)))
        .build();

    OFFICIAL_CATALOG
        .iter()
        .filter(|entry| include_experimental || entry.status == "production")
        .map(|entry| {
            let url = format!(
                "https://huggingface.co/{}/resolve/main/{}",
                entry.repo_id, entry.filename
            );
            match agent.head(&url).call() {
                Ok(resp) => {
                    let status = resp.status();
                    let size = resp
                        .header("content-length")
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0);
                    CatalogCheckResult {
                        entry: entry.clone(),
                        url,
                        status_code: status,
                        available: (200..300).contains(&status),
                        size_bytes: size,
                        error: None,
                    }
                }
                Err(ureq::Error::Status(405, _)) => {
                    match agent.get(&url).set("Range", "bytes=0-0").call() {
                        Ok(resp) => {
                            let status = resp.status();
                            let size = resp
                                .header("content-range")
                                .and_then(|cr| cr.split('/').next_back())
                                .and_then(|v| v.parse::<u64>().ok())
                                .or_else(|| {
                                    resp.header("content-length")
                                        .and_then(|v| v.parse::<u64>().ok())
                                })
                                .unwrap_or(0);
                            CatalogCheckResult {
                                entry: entry.clone(),
                                url,
                                status_code: status,
                                available: status == 200 || status == 206,
                                size_bytes: size,
                                error: None,
                            }
                        }
                        Err(ureq::Error::Status(code, _)) => CatalogCheckResult {
                            entry: entry.clone(),
                            url,
                            status_code: code,
                            available: false,
                            size_bytes: 0,
                            error: Some(format!("HTTP {}", code)),
                        },
                        Err(e) => CatalogCheckResult {
                            entry: entry.clone(),
                            url,
                            status_code: 0,
                            available: false,
                            size_bytes: 0,
                            error: Some(e.to_string()),
                        },
                    }
                }
                Err(ureq::Error::Status(code, _)) => CatalogCheckResult {
                    entry: entry.clone(),
                    url,
                    status_code: code,
                    available: false,
                    size_bytes: 0,
                    error: Some(format!("HTTP {}", code)),
                },
                Err(e) => CatalogCheckResult {
                    entry: entry.clone(),
                    url,
                    status_code: 0,
                    available: false,
                    size_bytes: 0,
                    error: Some(e.to_string()),
                },
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_official_catalog_aliases_match_resolver() {
        assert!(!OFFICIAL_CATALOG.is_empty());
        for entry in OFFICIAL_CATALOG {
            assert!(
                entry.filename.ends_with(".gaje"),
                "Entrada '{}' debe usar extensión canónica .gaje",
                entry.alias
            );
            assert!(
                entry.status == "production" || entry.status == "experimental",
                "Estado inválido '{}' en '{}'",
                entry.status,
                entry.alias
            );
            let (url, fname) = resolve_model_url(entry.alias);
            assert_eq!(fname, entry.filename, "Alias '{}' desalineado", entry.alias);
            assert_eq!(
                url,
                format!(
                    "https://huggingface.co/{}/resolve/main/{}",
                    entry.repo_id, entry.filename
                )
            );
        }
    }

    #[test]
    fn test_resolve_model_url_direct_and_legacy() {
        let (u1, f1) = resolve_model_url("https://example.com/weights/custom.gaje?download=true");
        assert_eq!(u1, "https://example.com/weights/custom.gaje?download=true");
        assert_eq!(f1, "custom.gaje");

        let (u2, f2) = resolve_model_url("gaje_pico_135m.flat");
        assert!(u2.ends_with("/gaje_pico_135m.flat"));
        assert_eq!(f2, "gaje_pico_135m.flat");
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}
