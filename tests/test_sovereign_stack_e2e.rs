//! Certificación E2E real del diferenciador soberano de GAJE:
//! 1. Paridad ternaria BitNet `I2_S` / `TQ2_0` (decodificación GGUF -> `I2SBlock` -> `GenomicLinear::forward_core`).
//! 2. Stack completo sin mocks: `gaje-cli serve` (`.gaje`) + persistencia `.gmem` + `gaje-cli mcp` JSON-RPC 2.0.

use _impl::compute::quantize::{dequantize_i2_s_core, dequantize_tq2_0_core, quantize_to_i2_s};
use _impl::io::header::I2SBlock;
use _impl::nn::linear::storage::{WeightBuffer, WeightStorage};
use _impl::nn::GenomicLinear;
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct CleanupGuard {
    child: Option<Child>,
    temp_dir: PathBuf,
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        if let Some(ref mut c) = self.child {
            let _ = c.kill();
            let _ = c.wait();
        }
        let _ = std::fs::remove_dir_all(&self.temp_dir);
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

#[test]
fn test_bitnet_i2_s_ternary_gguf_roundtrip_and_forward_parity() {
    let rows = 4usize;
    let cols = 256usize;
    let scale = 0.75f32;

    // Generar trits deterministas {-1, 0, +1} en filas x 256
    let mut trits = vec![0i8; rows * cols];
    for (idx, slot) in trits.iter_mut().enumerate() {
        *slot = match idx % 3 {
            0 => 1,
            1 => -1,
            _ => 0,
        };
    }

    // 1. Codificar exactamente como TQ2_0 (66 bytes por cada 256 trits: qs[64] + f16 d)
    let mut tq2_bytes = Vec::with_capacity(rows * 66);
    for r in 0..rows {
        let mut qs = [0u8; 64];
        let row_trits = &trits[r * cols..(r + 1) * cols];
        for j in 0..4 {
            for s_idx in 0..4 {
                let shift = (s_idx * 2) as u8;
                let src_base = j * 64 + s_idx * 16;
                for l in 0..16 {
                    let q = (row_trits[src_base + l] + 1) as u8; // -1->0, 0->1, +1->2
                    qs[j * 16 + l] |= (q & 0b11) << shift;
                }
            }
        }
        tq2_bytes.extend_from_slice(&qs);
        tq2_bytes.extend_from_slice(&half::f16::from_f32(scale).to_le_bytes());
    }
    let decoded_tq2 = dequantize_tq2_0_core(&tq2_bytes, rows, cols);

    // 2. Codificar exactamente como bitnet.cpp I2_S (intercalado cada 128 trits + f32 scale al final)
    let n_elements = rows * cols;
    let mut i2s_bytes = vec![0u8; n_elements / 4 + 32];
    for g in 0..(n_elements / 128) {
        let base_b = g * 32;
        let base_w = g * 128;
        for k in 0..32 {
            let q0 = (trits[base_w + k] + 1) as u8;
            let q1 = (trits[base_w + k + 32] + 1) as u8;
            let q2 = (trits[base_w + k + 64] + 1) as u8;
            let q3 = (trits[base_w + k + 96] + 1) as u8;
            i2s_bytes[base_b + k] = (q0 << 6) | (q1 << 4) | (q2 << 2) | q3;
        }
    }
    i2s_bytes[n_elements / 4..n_elements / 4 + 4].copy_from_slice(&scale.to_le_bytes());
    let decoded_i2s = dequantize_i2_s_core(&i2s_bytes, rows, cols);

    // Verificar reconstrucción exacta contra pesos FP32
    let fp32_ref: Vec<f32> = trits.iter().map(|&t| (t as f32) * scale).collect();
    for i in 0..fp32_ref.len() {
        assert!((decoded_tq2[i] - fp32_ref[i]).abs() < 1e-3);
        assert!((decoded_i2s[i] - fp32_ref[i]).abs() < 1e-6);
    }

    // 3. Empaquetar a I2SBlock la matriz mixta {-1, 0, +1} (absmean escala por densidad no-cero)
    let blocks_mixed = quantize_to_i2_s(&decoded_i2s);
    assert_eq!(blocks_mixed.len(), (rows * cols) / 32);
    let storage_mixed = WeightStorage::BitNetI2S(WeightBuffer::from(blocks_mixed));
    let linear_mixed = GenomicLinear::from_weight_storage(
        storage_mixed,
        &[],
        WeightBuffer::from(Vec::new()),
        rows,
        cols,
        32,
        Vec::new(),
        1,
    );

    let input: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let expected_mixed: Vec<f32> = (0..rows)
        .map(|r| {
            fp32_ref[r * cols..(r + 1) * cols]
                .iter()
                .zip(input.iter())
                .map(|(w, x)| w * x)
                .sum()
        })
        .collect();

    let got_mixed = linear_mixed
        .forward_core(input.clone(), None, false)
        .expect("forward_core BitNet I2_S mixed");
    let cos_mixed = cosine_similarity(&got_mixed, &expected_mixed);
    assert!(
        cos_mixed > 0.999,
        "Paridad direccional BitNet I2_S mixto insuficiente: cos={}",
        cos_mixed
    );

    // 4. Matriz {-1, +1} donde absmean == scale exacto: debe cumplir cos > 0.9999 y error < 1e-2
    let dense_ref: Vec<f32> = (0..rows * cols)
        .map(|i| {
            if (i + i / cols) % 2 == 0 {
                scale
            } else {
                -scale
            }
        })
        .collect();
    let blocks_dense = quantize_to_i2_s(&dense_ref);
    let linear_dense = GenomicLinear::from_weight_storage(
        WeightStorage::BitNetI2S(WeightBuffer::from(blocks_dense)),
        &[],
        WeightBuffer::from(Vec::new()),
        rows,
        cols,
        32,
        Vec::new(),
        1,
    );
    let expected_dense: Vec<f32> = (0..rows)
        .map(|r| {
            dense_ref[r * cols..(r + 1) * cols]
                .iter()
                .zip(input.iter())
                .map(|(w, x)| w * x)
                .sum()
        })
        .collect();
    let got_dense = linear_dense
        .forward_core(input, None, false)
        .expect("forward_core BitNet I2_S dense");
    let cos_dense = cosine_similarity(&got_dense, &expected_dense);
    assert!(
        cos_dense > 0.9999,
        "Paridad ternaria BitNet I2_S insuficiente: cos={}",
        cos_dense
    );

    for (r, (&g, &e)) in got_dense.iter().zip(expected_dense.iter()).enumerate() {
        assert!(
            (g - e).abs() < 1e-2,
            "Error absoluto excesivo en fila {}: got={} expected={} (sizeof I2SBlock={})",
            r,
            g,
            e,
            std::mem::size_of::<I2SBlock>()
        );
    }
}

fn wait_for_server_model_ready(port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let req = format!(
                "GET /api/info HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                port
            );
            if stream.write_all(req.as_bytes()).is_ok() {
                let mut resp = String::new();
                if stream.read_to_string(&mut resp).is_ok() {
                    if let Some(body_idx) = resp.find("\r\n\r\n") {
                        let body = &resp[body_idx + 4..];
                        if let Ok(val) = serde_json::from_str::<Value>(body) {
                            if val["active_model"]
                                .as_str()
                                .map(|s| !s.is_empty() && s != "Ninguno")
                                .unwrap_or(false)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        thread::sleep(Duration::from_millis(100));
    }
    false
}

#[test]
fn test_sovereign_stack_serve_gaje_gmem_mcp_e2e() {
    let source_model = Path::new("models/production/smollm2_135m.gaje");
    if !source_model.exists() {
        eprintln!(
            "Saltando test_sovereign_stack_serve_gaje_gmem_mcp_e2e: falta {:?}",
            source_model
        );
        return;
    }

    let unique_suffix = format!(
        "gaje_sovereign_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let temp_dir = std::env::temp_dir().join(unique_suffix);
    std::fs::create_dir_all(&temp_dir).expect("No se pudo crear directorio temporal E2E");

    let mut guard = CleanupGuard {
        child: None,
        temp_dir: temp_dir.clone(),
    };

    let isolated_model = temp_dir.join("sovereign_test.gaje");
    #[cfg(unix)]
    {
        if std::os::unix::fs::symlink(
            source_model.canonicalize().expect("canonicalize model"),
            &isolated_model,
        )
        .is_err()
        {
            std::fs::copy(source_model, &isolated_model).expect("copiar modelo temporal");
        }
    }
    #[cfg(not(unix))]
    {
        std::fs::copy(source_model, &isolated_model).expect("copiar modelo temporal");
    }

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let bin_path = env!("CARGO_BIN_EXE_gaje-cli");
    let child = Command::new(bin_path)
        .arg("--threads")
        .arg("2")
        .arg("serve")
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--chat-only")
        .arg("--models-dir")
        .arg(&temp_dir)
        .arg("--model")
        .arg(&isolated_model)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("No se pudo iniciar gaje-cli serve");
    guard.child = Some(child);

    assert!(
        wait_for_server_model_ready(port, Duration::from_secs(15)),
        "gaje-cli serve no cargó el modelo dentro de 15s en puerto {}",
        port
    );

    let server_url = format!("http://127.0.0.1:{}", port);
    let mut mcp_child = Command::new(bin_path)
        .arg("mcp")
        .arg("--server-url")
        .arg(&server_url)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("No se pudo iniciar gaje-cli mcp");

    let payload = concat!(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"e2e-cert","version":"1.0"}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"gmem_store","arguments":{"text":"El protocolo GAJE almacena memoria asociativa en archivos gmem alineados.","niche":"documental"}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"gmem_query","arguments":{"text":"memoria asociativa archivos gmem protocolo GAJE","niche":"documental","top_k":3}}}"#,
        "\n"
    );

    {
        let stdin = mcp_child.stdin.as_mut().expect("stdin mcp");
        stdin.write_all(payload.as_bytes()).expect("escribir MCP");
    }

    let output = mcp_child.wait_with_output().expect("esperar MCP");
    assert!(
        output.status.success(),
        "gaje-cli mcp falló: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let responses: Vec<Value> = stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).expect("JSON-RPC válido en stdout"))
        .collect();
    assert_eq!(responses.len(), 4, "Se esperaban 4 respuestas JSON-RPC");

    assert_eq!(responses[0]["id"], 1);
    assert_eq!(responses[0]["result"]["serverInfo"]["name"], "gaje-mcp");

    assert_eq!(responses[1]["id"], 2);
    let tool_names: Vec<&str> = responses[1]["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(tool_names.contains(&"gmem_store"));
    assert!(tool_names.contains(&"gmem_query"));

    assert_eq!(responses[2]["id"], 3);
    assert_eq!(responses[2]["result"]["isError"], false);
    let store_text = responses[2]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        store_text.contains("Hecho almacenado"),
        "Respuesta store: {}",
        store_text
    );

    assert_eq!(responses[3]["id"], 4);
    assert_eq!(responses[3]["result"]["isError"], false);
    let query_text = responses[3]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        query_text.contains("memoria asociativa"),
        "gmem_query no recuperó el hecho almacenado: {}",
        query_text
    );

    let gmem_file = temp_dir
        .join("sovereign_test_memory")
        .join("documental.gmem");
    let meta = std::fs::metadata(&gmem_file)
        .unwrap_or_else(|e| panic!("Falta archivo .gmem persistido {:?}: {}", gmem_file, e));
    assert!(
        meta.len() > 64,
        "Archivo .gmem demasiado pequeño: {} bytes",
        meta.len()
    );
}
