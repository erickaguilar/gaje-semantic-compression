//! 📦 Subcomando `gaje-cli models` (list, inspect, verify)

use crate::io::header::FlatHeaderV2;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct ModelSummary {
    pub path: PathBuf,
    pub filename: String,
    pub size_mb: f64,
    pub arch_name: String,
    pub quant_format: String,
    pub n_embd: u32,
    pub n_layers: u32,
    pub has_gtok: bool,
}

/// Lista recursivamente todos los modelos .flat en el directorio especificado
pub fn list_models(search_dir: &Path) -> Result<Vec<ModelSummary>, String> {
    let mut results = Vec::new();
    if !search_dir.exists() {
        return Ok(results);
    }

    scan_directory(search_dir, &mut results)?;
    results.sort_by(|a, b| a.filename.cmp(&b.filename));
    Ok(results)
}

fn scan_directory(dir: &Path, acc: &mut Vec<ModelSummary>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("Error leyendo directorio {:?}: {}", dir, e))?;

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let _ = scan_directory(&path, acc);
        } else if let Some(ext) = path.extension() {
            if ext == "flat" || ext == "gaje" {
                if let Ok(summary) = read_model_summary(&path) {
                    acc.push(summary);
                }
            }
        }
    }
    Ok(())
}

fn read_model_summary(path: &Path) -> Result<ModelSummary, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    let size_mb = meta.len() as f64 / (1024.0 * 1024.0);

    let mut header_bytes = [0u8; FlatHeaderV2::SIZE];
    file.read_exact(&mut header_bytes)
        .map_err(|e| e.to_string())?;

    let header = FlatHeaderV2::from_bytes(&header_bytes).map_err(|e| format!("{:?}", e))?;

    let arch_name = if let Some(desc) = header.architecture_descriptor() {
        format!("{:?}", desc.family)
    } else {
        "Desconocido / Genérico".to_string()
    };

    let quant_format = match header.quant_format {
        1 => "Q4_0 (4-bit)",
        2 => "Q8_0 (8-bit)",
        3 => "Q2_0 (2-bit)",
        4 => "I2_S (BitNet 1.58-bit)",
        _ => "FP32 / Legacy",
    }
    .to_string();

    let has_gtok = header.gtok_len > 0;
    let filename = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();

    Ok(ModelSummary {
        path: path.to_path_buf(),
        filename,
        size_mb,
        arch_name,
        quant_format,
        n_embd: header.arch_n_embd,
        n_layers: header.arch_n_blocks,
        has_gtok,
    })
}

pub fn print_models_table(models: &[ModelSummary]) {
    println!("\n🧬 ===========================================================================================");
    println!("📦 GAJE HELIX — Catálogo de Organismos Genómicos Locales");
    println!("===========================================================================================\n");

    if models.is_empty() {
        println!("  ⚠️ No se encontraron modelos (.flat) en el directorio especificado.");
        println!("  💡 Tip: Descarga un modelo con: gaje-cli pull pico\n");
        return;
    }

    println!(
        "{:<30} {:<15} {:<12} {:<10} {:<12} {:<8}",
        "ARCHIVO", "ARQUITECTURA", "CUANTIZACIÓN", "DIM/CAPAS", "TAMAÑO", "GTOK"
    );
    println!(
        "{:-<30} {:-<15} {:-<12} {:-<10} {:-<12} {:-<8}",
        "", "", "", "", "", ""
    );

    for m in models {
        let dim_layers = if m.n_layers > 0 {
            format!("{}d/{}L", m.n_embd, m.n_layers)
        } else {
            "—".to_string()
        };
        let size_str = format!("{:.1} MB", m.size_mb);
        let gtok_badge = if m.has_gtok { "🟢 SÍ" } else { "⚪ NO" };

        println!(
            "{:<30} {:<15} {:<12} {:<10} {:<12} {:<8}",
            m.filename, m.arch_name, m.quant_format, dim_layers, size_str, gtok_badge
        );
    }

    println!("\nTotal de organismos registrados: {}\n", models.len());
}

pub fn inspect_model(file_path: &Path) -> Result<(), String> {
    let mut file =
        File::open(file_path).map_err(|e| format!("Error abriendo {:?}: {}", file_path, e))?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    let mut header_bytes = [0u8; FlatHeaderV2::SIZE];
    file.read_exact(&mut header_bytes)
        .map_err(|e| e.to_string())?;

    let header = FlatHeaderV2::from_bytes(&header_bytes)
        .map_err(|e| format!("Cabecera inválida: {:?}", e))?;

    println!("\n🔍 ========================================================");
    println!("🔬 Inspección Estructural: {:?}", file_path);
    println!("========================================================\n");

    println!("📄 Metadatos del Archivo:");
    println!(
        "   • Tamaño en Disco:     {:.2} MB ({} bytes)",
        meta.len() as f64 / (1024.0 * 1024.0),
        meta.len()
    );
    println!(
        "   • Magic Bytes:         {:?}",
        std::str::from_utf8(&header.magic).unwrap_or("????")
    );
    println!("   • Versión de Formato:  v{}", header.version);
    println!("   • Número de Tensores:  {}", header.num_tensors);

    println!("\n🧬 Configuración de Arquitectura:");
    if let Some(desc) = header.architecture_descriptor() {
        println!("   • Familia de Modelo:   {:?}", desc.family);
        println!("   • Dimensión Oculta:    {} (n_embd)", desc.n_embd);
        println!("   • Cabezas de Atención: {} (n_head)", desc.n_head);
        println!("   • Cabezas KV:          {} (n_head_kv)", desc.n_head_kv);
        println!("   • Capas de Bloques:    {} (n_blocks)", desc.n_blocks);
        println!("   • Base RoPE:           {}", desc.rope_base);
        println!("   • Activación FFN:      {}", desc.ffn_act);
        println!("   • Plantilla de Chat:   {}", desc.chat_template);
    } else {
        println!("   • Sin descriptor de arquitectura incrustado (v1 legacy)");
    }

    println!("\n🎛️ Esquema de Cuantización:");
    println!("   • Formato:             {:?}", header.quantization_type());
    println!(
        "   • Tamaño de Grupo:     {} elementos",
        header.effective_group_size()
    );
    println!("   • Offset de Pesos:     {} bytes", header.weights_offset);
    println!("   • Longitud de Pesos:   {} bytes", header.weights_len);

    println!("\n📚 Tokenizador GTOK Incrustado:");
    if header.gtok_len > 0 {
        println!("   • Estado:              🟢 Incrustado");
        println!("   • Offset GTOK:         {} bytes", header.gtok_offset);
        println!("   • Longitud GTOK:       {} bytes", header.gtok_len);
    } else {
        println!("   • Estado:              ⚪ No incrustado (Requiere tokenizador externo)");
    }

    println!("========================================================\n");
    Ok(())
}

pub fn verify_model(file_path: &Path) -> Result<(), String> {
    println!(
        "🔍 Verificando integridad estructural de {:?}...",
        file_path
    );
    let mut file =
        File::open(file_path).map_err(|e| format!("Error abriendo {:?}: {}", file_path, e))?;
    let meta = file.metadata().map_err(|e| e.to_string())?;

    if meta.len() < FlatHeaderV2::SIZE as u64 {
        return Err(format!(
            "El archivo es demasiado pequeño (< {} bytes)",
            FlatHeaderV2::SIZE
        ));
    }

    let mut header_bytes = [0u8; FlatHeaderV2::SIZE];
    file.read_exact(&mut header_bytes)
        .map_err(|e| e.to_string())?;
    let header = FlatHeaderV2::from_bytes(&header_bytes)
        .map_err(|e| format!("Error en cabecera: {:?}", e))?;

    if header.weights_offset + header.weights_len > meta.len() {
        return Err(format!(
            "Archivo truncado: fin de pesos ({} bytes) excede el tamaño del archivo ({} bytes)",
            header.weights_offset + header.weights_len,
            meta.len()
        ));
    }

    println!("✅ Magic Bytes: OK");
    println!("✅ Offset y límites de tensores: OK");
    println!(
        "✅ Header V2: OK (Arquitectura: {:?}, Cuantización: {:?})",
        header.arch_family,
        header.quantization_type()
    );
    println!(
        "🏆 VEREDICTO: El modelo {:?} es 100% íntegro y compatible.",
        file_path
    );
    Ok(())
}

/// Incrusta un tokenizador binario GTOK en la cabecera de un modelo .flat existente
pub fn inject_gtok(flat_path: &Path, tokenizer_path_opt: Option<&Path>) -> Result<(), String> {
    use std::io::{Seek, SeekFrom, Write};

    if !flat_path.exists() {
        return Err(format!("El modelo no existe: {:?}", flat_path));
    }

    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(flat_path)
        .map_err(|e| format!("Error abriendo {:?}: {}", flat_path, e))?;

    let mut header_bytes = [0u8; FlatHeaderV2::SIZE];
    file.read_exact(&mut header_bytes)
        .map_err(|e| e.to_string())?;
    let mut header = FlatHeaderV2::from_bytes(&header_bytes)
        .map_err(|e| format!("Error en cabecera: {:?}", e))?;

    let tok_path: PathBuf = if let Some(p) = tokenizer_path_opt {
        p.to_path_buf()
    } else {
        let candidate = match header.arch_family {
            3 | 4 | 6 => PathBuf::from("models/core/tokenizers/qwen2_5_tokenizer.gtok"),
            2 => PathBuf::from("models/core/tokenizers/smollm2_tokenizer.gtok"),
            _ => PathBuf::from("models/core/tokenizer.gtok"),
        };
        if candidate.exists() {
            candidate
        } else {
            let default_gtok = PathBuf::from("models/core/tokenizer.gtok");
            if default_gtok.exists() {
                default_gtok
            } else {
                return Err(
                    "No se especificó tokenizador y no se pudo encontrar models/core/tokenizer.gtok".to_string(),
                );
            }
        }
    };

    if !tok_path.exists() {
        return Err(format!("El tokenizador origen no existe: {:?}", tok_path));
    }

    let gtok_bytes = std::fs::read(&tok_path)
        .map_err(|e| format!("Error leyendo tokenizador {:?}: {}", tok_path, e))?;

    let meta = file.metadata().map_err(|e| e.to_string())?;
    let gtok_offset = meta.len();
    let gtok_len = gtok_bytes.len() as u64;

    file.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    file.write_all(&gtok_bytes).map_err(|e| e.to_string())?;

    header.gtok_offset = gtok_offset;
    header.gtok_len = gtok_len;

    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let updated_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            &header as *const FlatHeaderV2 as *const u8,
            FlatHeaderV2::SIZE,
        )
    };
    file.write_all(updated_bytes).map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())?;

    println!(
        "🎉 GTOK incrustado con éxito en {:?} desde {:?} ({:.2} MB en offset {})",
        flat_path,
        tok_path,
        gtok_len as f64 / (1024.0 * 1024.0),
        gtok_offset
    );
    Ok(())
}

/// Escanea e inyecta automáticamente el tokenizador adecuado en todos los modelos que carezcan de GTOK
pub fn inject_all_gtok(search_dir: &Path) -> Result<(), String> {
    println!("\n🧬 ===========================================================================================");
    println!("⚡ GAJE HELIX — Auto-Inyección de GTOK en Modelos Locales");
    println!("===========================================================================================\n");

    let models = list_models(search_dir)?;
    let mut modified = 0;

    for m in &models {
        if !m.has_gtok {
            println!(
                "📦 Inyectando GTOK en: {} (Arquitectura: {})...",
                m.filename, m.arch_name
            );
            match inject_gtok(&m.path, None) {
                Ok(_) => modified += 1,
                Err(e) => eprintln!("   ❌ Error: {}", e),
            }
        }
    }

    if modified == 0 {
        println!(
            "✨ Todos los modelos en {:?} ya cuentan con GTOK incrustado.",
            search_dir
        );
    } else {
        println!(
            "\n🏆 {} modelo(s) actualizados con GTOK nativo con éxito.\n",
            modified
        );
    }
    Ok(())
}

/// Verifica vía HTTP HEAD la disponibilidad del catálogo remoto en Hugging Face.
pub fn verify_catalog_remote(
    include_experimental: bool,
    fail_on_missing: bool,
) -> Result<(), String> {
    println!("\n🧬 ====================================================================================================");
    println!("🌐 GAJE HELIX — Verificación del Catálogo Remoto Oficial (HTTP HEAD)");
    println!("====================================================================================================\n");

    let results = crate::io::downloader::verify_catalog(include_experimental, 15);

    println!(
        "{:<10} {:<24} {:<18} {:<13} {:<6} {:<12} {:<12}",
        "ALIAS", "ARCHIVO", "PERFIL", "ESTADO", "HTTP", "TAMAÑO", "RESULTADO"
    );
    println!(
        "{:-<10} {:-<24} {:-<18} {:-<13} {:-<6} {:-<12} {:-<12}",
        "", "", "", "", "", "", ""
    );

    let mut prod_total = 0usize;
    let mut prod_ok = 0usize;
    let mut all_ok = 0usize;

    for r in &results {
        if r.entry.status == "production" {
            prod_total += 1;
            if r.available {
                prod_ok += 1;
            }
        }
        if r.available {
            all_ok += 1;
        }
        let http_str = if r.status_code > 0 {
            r.status_code.to_string()
        } else {
            "ERR".to_string()
        };
        let size_str = if r.size_bytes > 0 {
            format!("{:.1} MB", r.size_bytes as f64 / (1024.0 * 1024.0))
        } else {
            "—".to_string()
        };
        let res_str = if r.available {
            "✅ OK".to_string()
        } else {
            format!("❌ {}", r.error.as_deref().unwrap_or("NO DISP."))
        };
        println!(
            "{:<10} {:<24} {:<18} {:<13} {:<6} {:<12} {}",
            r.entry.alias,
            r.entry.filename,
            r.entry.quant_profile,
            r.entry.status,
            http_str,
            size_str,
            res_str
        );
    }

    println!(
        "\n📊 Resumen: {}/{} entradas disponibles ({}/{} de producción).",
        all_ok,
        results.len(),
        prod_ok,
        prod_total
    );

    if fail_on_missing && prod_ok < prod_total {
        return Err(format!(
            "Catálogo de producción incompleto: {}/{} entradas disponibles en Hugging Face.",
            prod_ok, prod_total
        ));
    }

    Ok(())
}
