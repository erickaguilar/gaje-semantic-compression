//! Servidor MCP (Model Context Protocol) nativo para GAJE Helix.
//!
//! Implementa la especificación MCP sobre stdio usando JSON-RPC 2.0 con:
//! - 6 herramientas: `gmem_query`, `gmem_store`, `gmem_list`, `gmem_delete`, `gmem_consolidate`, `gmem_stats`
//! - Recursos MCP: `gmem://status` y `gmem://niches/{niche}`
//! - Modo puente HTTP (`--server-url`) y modo autónomo embebido zero-copy (`--model <ruta.gaje>`)

use crate::compute::island::{configure_model_memory, IslandNiche, IslandOrchestrator};
use crate::nn::repl::load_model_and_tokenizer;
use crate::server::LoadedModel;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    pub jsonrpc: String,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    pub jsonrpc: &'static str,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl JsonRpcResponse {
    fn success(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn error(id: Value, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

enum McpBackend {
    Http {
        agent: ureq::Agent,
        base_url: String,
    },
    Embedded {
        loaded: Box<LoadedModel>,
        last_query_ms: f64,
    },
}

/// Ejecuta el servidor MCP sobre stdio en modo puente HTTP hacia `server_url`.
pub fn run_mcp_server(server_url: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    run_mcp_server_with_options(server_url, None)
}

/// Ejecuta el servidor MCP sobre stdio en modo puente HTTP o embebido autónomo (`model_path`).
pub fn run_mcp_server_with_options(
    server_url: &str,
    model_path: Option<&str>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut backend = if let Some(m_path) = model_path {
        eprintln!("🧬 [GAJE MCP] Iniciando en modo autónomo embebido (zero-copy)...");
        eprintln!("📦 [GAJE MCP] Cargando organismo: {}", m_path);
        let (llm, tokenizer) = load_model_and_tokenizer(m_path).map_err(|e| {
            format!(
                "Error cargando modelo '{}' para MCP embebido: {}",
                m_path, e
            )
        })?;
        let path = PathBuf::from(m_path);
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let dim = llm.dim();
        let (memory_threshold, memory_uses_whitening, memory_mu, memory_whitening_missing) =
            configure_model_memory(&path, dim);
        let (memory, memory_dir) =
            IslandOrchestrator::load_paired_for_model(&path, dim as u32, memory_threshold);
        eprintln!(
            "✅ [GAJE MCP] Organismo '{}' y memoria .gmem ({:?}) montados en proceso.",
            name, memory_dir
        );
        McpBackend::Embedded {
            loaded: Box::new(LoadedModel {
                name,
                path,
                llm,
                tokenizer,
                memory,
                memory_threshold,
                memory_uses_whitening,
                memory_mu,
                memory_whitening_missing,
                memory_dir,
            }),
            last_query_ms: 0.0,
        }
    } else {
        let base_url = server_url.trim_end_matches('/').to_string();
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(10))
            .build();
        eprintln!("🧬 [GAJE MCP] Servidor iniciado sobre stdio.");
        eprintln!("🔗 [GAJE MCP] Puente HTTP hacia: {}", base_url);
        McpBackend::Http { agent, base_url }
    };

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("⚠️ [GAJE MCP] Error leyendo stdin: {}", e);
                break;
            }
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_resp =
                    JsonRpcResponse::error(Value::Null, -32700, format!("Parse error: {}", e));
                let out = serde_json::to_string(&err_resp)? + "\n";
                stdout.write_all(out.as_bytes())?;
                stdout.flush()?;
                continue;
            }
        };

        if req.jsonrpc != "2.0" {
            let err_resp = JsonRpcResponse::error(
                req.id.unwrap_or(Value::Null),
                -32600,
                "Invalid Request: 'jsonrpc' must be '2.0'",
            );
            let out = serde_json::to_string(&err_resp)? + "\n";
            stdout.write_all(out.as_bytes())?;
            stdout.flush()?;
            continue;
        }

        // Notificación sin id
        let req_id = match req.id {
            Some(id) => id,
            None => {
                if req.method == "notifications/initialized" {
                    eprintln!("✅ [GAJE MCP] Handshake completado por el cliente.");
                }
                continue;
            }
        };

        let response = match req.method.as_str() {
            "initialize" => handle_initialize(req_id, req.params),
            "ping" => JsonRpcResponse::success(req_id, json!({})),
            "tools/list" => handle_tools_list(req_id),
            "tools/call" => handle_tools_call(req_id, req.params, &mut backend),
            "resources/list" => handle_resources_list(req_id),
            "resources/templates/list" => handle_resource_templates_list(req_id),
            "resources/read" => handle_resources_read(req_id, req.params, &backend),
            other => JsonRpcResponse::error(req_id, -32601, format!("Method not found: {}", other)),
        };

        let out = serde_json::to_string(&response)? + "\n";
        stdout.write_all(out.as_bytes())?;
        stdout.flush()?;
    }

    eprintln!("🧬 [GAJE MCP] Servidor finalizado.");
    Ok(())
}

fn handle_initialize(id: Value, _params: Option<Value>) -> JsonRpcResponse {
    let result = json!({
        "protocolVersion": "2024-11-05",
        "capabilities": {
            "tools": {},
            "resources": {}
        },
        "serverInfo": {
            "name": "gaje-mcp",
            "version": "1.7.4"
        }
    });
    JsonRpcResponse::success(id, result)
}

fn handle_tools_list(id: Value) -> JsonRpcResponse {
    let tools = json!({
        "tools": [
            {
                "name": "gmem_query",
                "description": "Busca recuerdos y conocimientos semánticos en la memoria asociativa (.gmem) de GAJE Helix mediante embeddings neuronales, centrado de media (μ) + L2 y fusión híbrida.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Texto o consulta conceptual a buscar en la memoria asociativa"
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Número máximo de recuerdos más relevantes a recuperar (por defecto 5)",
                            "default": 5
                        },
                        "niche": {
                            "type": "string",
                            "enum": ["episodic", "documental", "conversational"],
                            "description": "Nicho ecológico de memoria donde buscar (opcional, busca en todos si se omite)"
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "gmem_store",
                "description": "Almacena de forma persistente y atómica un hecho, contexto o memoria semántica en la memoria asociativa (.gmem) de GAJE Helix.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Contenido textual del hecho o memoria a almacenar"
                        },
                        "niche": {
                            "type": "string",
                            "enum": ["episodic", "documental", "conversational"],
                            "description": "Nicho ecológico de memoria (por defecto 'episodic')",
                            "default": "episodic"
                        },
                        "tags": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Etiquetas o metadatos categóricos opcionales asociados a la memoria"
                        }
                    },
                    "required": ["text"]
                }
            },
            {
                "name": "gmem_list",
                "description": "Lista recuerdos almacenados en la memoria asociativa (.gmem), filtrables por nicho y paginados.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "niche": {
                            "type": "string",
                            "enum": ["episodic", "documental", "conversational"],
                            "description": "Nicho a listar (si se omite, lista todos los nichos)"
                        },
                        "offset": {
                            "type": "integer",
                            "description": "Desplazamiento inicial para paginación (por defecto 0)",
                            "default": 0
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Cantidad máxima de recuerdos a retornar (por defecto 50)",
                            "default": 50
                        }
                    }
                }
            },
            {
                "name": "gmem_delete",
                "description": "Elimina un recuerdo específico por ID y nicho opcional con persistencia atómica en disco.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "integer",
                            "description": "Identificador numérico del recuerdo a eliminar"
                        },
                        "niche": {
                            "type": "string",
                            "enum": ["episodic", "documental", "conversational"],
                            "description": "Nicho específico donde buscar el ID (opcional)"
                        }
                    },
                    "required": ["id"]
                }
            },
            {
                "name": "gmem_consolidate",
                "description": "Ejecuta deduplicación semántica y compactación de índices .gmem en disco.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "dedup_threshold": {
                            "type": "number",
                            "description": "Umbral de similitud coseno para deduplicar recuerdos (por defecto 0.92)",
                            "default": 0.92
                        }
                    }
                }
            },
            {
                "name": "gmem_stats",
                "description": "Devuelve estadísticas actuales de la estación de memoria (.gmem): conteo por nicho, modelo activo, calibración μ y latencia.",
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            }
        ]
    });
    JsonRpcResponse::success(id, tools)
}

fn handle_resources_list(id: Value) -> JsonRpcResponse {
    JsonRpcResponse::success(
        id,
        json!({
            "resources": [
                {
                    "uri": "gmem://status",
                    "name": "GAJE Memory Station Status",
                    "description": "Estado del servidor/proceso MCP, modelo activo, calibración whitening μ y estadísticas por nicho",
                    "mimeType": "application/json"
                },
                {
                    "uri": "gmem://niches/episodic",
                    "name": "Episodic Memory Niche",
                    "description": "Vista de solo lectura de los recuerdos persistidos en el nicho episodic",
                    "mimeType": "application/json"
                },
                {
                    "uri": "gmem://niches/documental",
                    "name": "Documental Memory Niche",
                    "description": "Vista de solo lectura de los recuerdos persistidos en el nicho documental",
                    "mimeType": "application/json"
                },
                {
                    "uri": "gmem://niches/conversational",
                    "name": "Conversational Memory Niche",
                    "description": "Vista de solo lectura de los recuerdos persistidos en el nicho conversational",
                    "mimeType": "application/json"
                }
            ]
        }),
    )
}

fn handle_resource_templates_list(id: Value) -> JsonRpcResponse {
    JsonRpcResponse::success(
        id,
        json!({
            "resourceTemplates": [
                {
                    "uriTemplate": "gmem://niches/{niche}",
                    "name": "GAJE Memory Niche Entries",
                    "description": "Hechos persistidos en un nicho específico (episodic, documental, conversational)",
                    "mimeType": "application/json"
                }
            ]
        }),
    )
}

fn handle_resources_read(
    id: Value,
    params: Option<Value>,
    backend: &McpBackend,
) -> JsonRpcResponse {
    let uri = match params
        .as_ref()
        .and_then(|p| p.get("uri"))
        .and_then(|u| u.as_str())
    {
        Some(u) => u,
        None => {
            return JsonRpcResponse::error(id, -32602, "Missing 'uri' in resources/read params")
        }
    };

    if uri == "gmem://status" {
        let payload = match build_stats_json(backend) {
            Ok(v) => v,
            Err(resp) => return resp,
        };
        return JsonRpcResponse::success(
            id,
            json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }]
            }),
        );
    }

    if let Some(niche_name) = uri.strip_prefix("gmem://niches/") {
        if IslandNiche::from_str(niche_name).is_none() {
            return JsonRpcResponse::error(
                id,
                -32602,
                format!(
                    "Unknown niche '{}'. Expected episodic, documental, or conversational.",
                    niche_name
                ),
            );
        }
        let payload = match build_niche_entries_json(backend, Some(niche_name), 0, 500) {
            Ok(v) => v,
            Err(resp) => return resp,
        };
        return JsonRpcResponse::success(
            id,
            json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }]
            }),
        );
    }

    JsonRpcResponse::error(id, -32602, format!("Resource not found: {}", uri))
}

fn handle_tools_call(
    id: Value,
    params: Option<Value>,
    backend: &mut McpBackend,
) -> JsonRpcResponse {
    let params_val = match params {
        Some(p) => p,
        None => return JsonRpcResponse::error(id, -32602, "Missing params"),
    };

    let tool_name = match params_val.get("name").and_then(|v| v.as_str()) {
        Some(name) => name,
        None => return JsonRpcResponse::error(id, -32602, "Missing 'name' in tools/call params"),
    };

    let arguments = params_val
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    match tool_name {
        "gmem_query" => call_gmem_query(id, arguments, backend),
        "gmem_store" => call_gmem_store(id, arguments, backend),
        "gmem_list" => call_gmem_list(id, arguments, backend),
        "gmem_delete" => call_gmem_delete(id, arguments, backend),
        "gmem_consolidate" => call_gmem_consolidate(id, arguments, backend),
        "gmem_stats" => call_gmem_stats(id, backend),
        other => JsonRpcResponse::success(
            id,
            json!({
                "content": [{
                    "type": "text",
                    "text": format!("Error: Herramienta desconocida '{}'", other)
                }],
                "isError": true
            }),
        ),
    }
}

fn embedded_embed(loaded: &LoadedModel, text: &str) -> Result<Vec<f32>, String> {
    let mut vec = loaded.llm.embed_text(text, &loaded.tokenizer)?;
    if loaded.memory_uses_whitening {
        if let Some(ref mu) = loaded.memory_mu {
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
    }
    Ok(vec)
}

fn persist_embedded(loaded: &mut LoadedModel) -> bool {
    let dir_str = loaded.memory_dir.to_string_lossy().to_string();
    let _ = std::fs::create_dir_all(Path::new(&dir_str));
    loaded.memory.save_all(&dir_str).is_ok()
}

fn http_get_json(
    agent: &ureq::Agent,
    base_url: &str,
    path: &str,
    id: &Value,
) -> Result<Value, JsonRpcResponse> {
    let url = format!("{}{}", base_url, path);
    match agent.get(&url).call() {
        Ok(resp) => {
            let s = resp.into_string().map_err(|e| {
                JsonRpcResponse::error(
                    id.clone(),
                    -32603,
                    format!("Error leyendo respuesta: {}", e),
                )
            })?;
            serde_json::from_str(&s).map_err(|e| {
                JsonRpcResponse::error(id.clone(), -32603, format!("JSON inválido de GAJE: {}", e))
            })
        }
        Err(ureq::Error::Status(code, resp)) => {
            let err_text = resp.into_string().unwrap_or_default();
            Err(JsonRpcResponse::success(
                id.clone(),
                json!({
                    "content": [{
                        "type": "text",
                        "text": format!("Error del servidor GAJE (HTTP {}): {}", code, err_text)
                    }],
                    "isError": true
                }),
            ))
        }
        Err(ureq::Error::Transport(err)) => Err(JsonRpcResponse::error(
            id.clone(),
            -32000,
            format!(
                "Servidor GAJE no disponible en {}: {}. Asegúrate de ejecutar 'gaje-cli serve'.",
                base_url, err
            ),
        )),
    }
}

fn build_stats_json(backend: &McpBackend) -> Result<Value, JsonRpcResponse> {
    match backend {
        McpBackend::Embedded {
            loaded,
            last_query_ms,
        } => {
            let epi = loaded.memory.episodic.entries.len();
            let doc = loaded.memory.documental.entries.len();
            let conv = loaded.memory.conversational.entries.len();
            Ok(json!({
                "mode": "embedded",
                "active_model": loaded.name,
                "model_path": loaded.path.to_string_lossy(),
                "memory_dir": loaded.memory_dir.to_string_lossy(),
                "whitening_active": loaded.memory_uses_whitening,
                "whitening_missing": loaded.memory_whitening_missing,
                "threshold": loaded.memory_threshold,
                "last_query_ms": last_query_ms,
                "counts": {
                    "episodic": epi,
                    "documental": doc,
                    "conversational": conv,
                    "total": epi + doc + conv
                }
            }))
        }
        McpBackend::Http { agent, base_url } => {
            let mem = http_get_json(agent, base_url, "/api/memory", &Value::Null)?;
            let info = http_get_json(agent, base_url, "/api/info", &Value::Null)
                .unwrap_or_else(|_| json!({}));
            Ok(json!({
                "mode": "http_bridge",
                "server_url": base_url,
                "active_model": info.get("active_model").cloned().unwrap_or(json!("unknown")),
                "memory": mem
            }))
        }
    }
}

fn build_niche_entries_json(
    backend: &McpBackend,
    niche_filter: Option<&str>,
    offset: usize,
    limit: usize,
) -> Result<Value, JsonRpcResponse> {
    match backend {
        McpBackend::Embedded { loaded, .. } => {
            let mut entries_out = Vec::new();
            let niches = [
                ("episodic", &loaded.memory.episodic),
                ("documental", &loaded.memory.documental),
                ("conversational", &loaded.memory.conversational),
            ];
            for (n_name, db) in niches {
                if let Some(f) = niche_filter {
                    if f != n_name {
                        continue;
                    }
                }
                for e in &db.entries {
                    entries_out.push(json!({
                        "id": e.id,
                        "niche": n_name,
                        "text": e.text,
                        "preview": e.text.chars().take(120).collect::<String>()
                    }));
                }
            }
            let total = entries_out.len();
            let page: Vec<Value> = entries_out.into_iter().skip(offset).take(limit).collect();
            Ok(json!({
                "niche": niche_filter.unwrap_or("all"),
                "total": total,
                "offset": offset,
                "limit": limit,
                "entries": page
            }))
        }
        McpBackend::Http { agent, base_url } => {
            let mem = http_get_json(agent, base_url, "/api/memory", &Value::Null)?;
            let mut entries_out = Vec::new();
            let niches_obj = mem.get("niches").unwrap_or(&mem);
            for n_name in ["episodic", "documental", "conversational"] {
                if let Some(f) = niche_filter {
                    if f != n_name {
                        continue;
                    }
                }
                if let Some(arr) = niches_obj
                    .get(n_name)
                    .and_then(|v| v.get("entries").or(Some(v)))
                    .and_then(|a| a.as_array())
                {
                    for item in arr {
                        let mut obj = item.clone();
                        if obj.get("niche").is_none() {
                            obj["niche"] = json!(n_name);
                        }
                        entries_out.push(obj);
                    }
                }
            }
            let total = entries_out.len();
            let page: Vec<Value> = entries_out.into_iter().skip(offset).take(limit).collect();
            Ok(json!({
                "niche": niche_filter.unwrap_or("all"),
                "total": total,
                "offset": offset,
                "limit": limit,
                "entries": page
            }))
        }
    }
}

fn call_gmem_query(id: Value, arguments: Value, backend: &mut McpBackend) -> JsonRpcResponse {
    let query_str = match arguments
        .get("query")
        .or_else(|| arguments.get("text"))
        .and_then(|q| q.as_str())
    {
        Some(q) if !q.trim().is_empty() => q,
        _ => {
            return JsonRpcResponse::error(
                id,
                -32602,
                "Missing required string argument 'query' or 'text'",
            )
        }
    };

    let top_k = arguments.get("top_k").and_then(|k| k.as_u64()).unwrap_or(5) as usize;
    let niche_str = arguments.get("niche").and_then(|n| n.as_str());

    match backend {
        McpBackend::Embedded {
            loaded,
            last_query_ms,
        } => {
            let t0 = Instant::now();
            let qvec = match embedded_embed(loaded, query_str) {
                Ok(v) => v,
                Err(e) => return JsonRpcResponse::error(id, -32603, e),
            };
            let filter_niche = niche_str.and_then(IslandNiche::from_str);
            let results =
                loaded
                    .memory
                    .retrieve_context_hybrid(query_str, &qvec, top_k.max(1), filter_niche);
            *last_query_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut formatted = format!(
                "Recuerdos recuperados: {} (Modo embebido, Centrado μ + L2: {}, {:.2} ms)\n\n",
                results.len(),
                if loaded.memory_uses_whitening {
                    "Activo"
                } else {
                    "Inactivo"
                },
                *last_query_ms
            );
            if results.is_empty() {
                formatted.push_str("No se encontraron recuerdos relevantes.");
            } else {
                for (i, item) in results.iter().enumerate() {
                    formatted.push_str(&format!(
                        "[{}] (ID: {}, Nicho: {}, Similitud: {:.4})\n{}\n\n",
                        i + 1,
                        item.id,
                        item.niche.as_str(),
                        item.similarity,
                        item.text
                    ));
                }
            }
            JsonRpcResponse::success(
                id,
                json!({
                    "content": [{ "type": "text", "text": formatted.trim_end() }],
                    "isError": false
                }),
            )
        }
        McpBackend::Http { agent, base_url } => {
            let mut body = json!({
                "query": query_str,
                "text": query_str,
                "top_k": top_k
            });
            if let Some(n) = niche_str {
                body["niche"] = json!(n);
            }

            let url = format!("{}/api/memory/query", base_url);
            let body_str = serde_json::to_string(&body).unwrap_or_default();
            let resp = match agent
                .post(&url)
                .set("Content-Type", "application/json")
                .send_string(&body_str)
            {
                Ok(r) => r,
                Err(ureq::Error::Status(code, resp)) => {
                    let err_text = resp.into_string().unwrap_or_default();
                    return JsonRpcResponse::success(
                        id,
                        json!({
                            "content": [{
                                "type": "text",
                                "text": format!("Error del servidor GAJE (HTTP {}): {}", code, err_text)
                            }],
                            "isError": true
                        }),
                    );
                }
                Err(ureq::Error::Transport(err)) => {
                    return JsonRpcResponse::error(
                        id,
                        -32000,
                        format!(
                            "Servidor GAJE no disponible en {}: {}. Asegúrate de ejecutar 'gaje-cli serve'.",
                            base_url, err
                        ),
                    );
                }
            };

            let resp_str = match resp.into_string() {
                Ok(s) => s,
                Err(e) => {
                    return JsonRpcResponse::error(
                        id,
                        -32603,
                        format!("Error leyendo cuerpo de respuesta de GAJE: {}", e),
                    )
                }
            };
            let data: Value = match serde_json::from_str(&resp_str) {
                Ok(d) => d,
                Err(e) => {
                    return JsonRpcResponse::error(
                        id,
                        -32603,
                        format!("Respuesta inválida del servidor GAJE: {}", e),
                    )
                }
            };

            let count = data.get("count").and_then(|c| c.as_u64()).unwrap_or(0);
            let whitened = data
                .get("whitened")
                .and_then(|w| w.as_bool())
                .unwrap_or(false);
            let mut formatted = format!(
                "Recuerdos recuperados: {} (Centrado de media μ + L2: {})\n\n",
                count,
                if whitened { "Activo" } else { "Inactivo" }
            );
            if let Some(results) = data
                .get("matches")
                .or_else(|| data.get("results"))
                .and_then(|r| r.as_array())
            {
                if results.is_empty() {
                    formatted.push_str("No se encontraron recuerdos relevantes.");
                } else {
                    for (i, item) in results.iter().enumerate() {
                        let mem_id = item.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
                        let niche_name = item
                            .get("niche")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown");
                        let sim = item
                            .get("similarity")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        let text = item.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        formatted.push_str(&format!(
                            "[{}] (ID: {}, Nicho: {}, Similitud: {:.4})\n{}\n\n",
                            i + 1,
                            mem_id,
                            niche_name,
                            sim,
                            text
                        ));
                    }
                }
            }

            JsonRpcResponse::success(
                id,
                json!({
                    "content": [{ "type": "text", "text": formatted.trim_end() }],
                    "isError": false
                }),
            )
        }
    }
}

fn call_gmem_store(id: Value, arguments: Value, backend: &mut McpBackend) -> JsonRpcResponse {
    let text = match arguments
        .get("text")
        .or_else(|| arguments.get("content"))
        .and_then(|t| t.as_str())
    {
        Some(t) if !t.trim().is_empty() => t,
        _ => return JsonRpcResponse::error(id, -32602, "Missing required string argument 'text'"),
    };

    let niche_str = arguments
        .get("niche")
        .and_then(|n| n.as_str())
        .unwrap_or("episodic");
    let tags = arguments.get("tags").cloned().unwrap_or_else(|| json!([]));

    match backend {
        McpBackend::Embedded { loaded, .. } => {
            let niche = IslandNiche::from_str(niche_str).unwrap_or(IslandNiche::Episodic);
            let vec = match embedded_embed(loaded, text) {
                Ok(v) => v,
                Err(e) => return JsonRpcResponse::error(id, -32603, e),
            };
            let mem_id = loaded.memory.generate_next_id();
            loaded
                .memory
                .add_memory(niche, mem_id, vec, text.to_string());
            let persisted = persist_embedded(loaded);
            let total = match niche {
                IslandNiche::Episodic => loaded.memory.episodic.entries.len(),
                IslandNiche::Documental => loaded.memory.documental.entries.len(),
                IslandNiche::Conversational => loaded.memory.conversational.entries.len(),
            };
            let formatted = format!(
                "✅ Hecho almacenado exitosamente en la memoria asociativa GAJE.\nID: {}\nNicho: {}\nTotal en nicho: {}\nPersistencia atómica en disco: {}",
                mem_id,
                niche.as_str(),
                total,
                if persisted { "Confirmada" } else { "Pendiente" }
            );
            JsonRpcResponse::success(
                id,
                json!({
                    "content": [{ "type": "text", "text": formatted }],
                    "isError": false
                }),
            )
        }
        McpBackend::Http { agent, base_url } => {
            let body = json!({
                "text": text,
                "niche": niche_str,
                "tags": tags
            });
            let url = format!("{}/api/memory/remember", base_url);
            let body_str = serde_json::to_string(&body).unwrap_or_default();
            let resp = match agent
                .post(&url)
                .set("Content-Type", "application/json")
                .send_string(&body_str)
            {
                Ok(r) => r,
                Err(ureq::Error::Status(code, resp)) => {
                    let err_text = resp.into_string().unwrap_or_default();
                    return JsonRpcResponse::success(
                        id,
                        json!({
                            "content": [{
                                "type": "text",
                                "text": format!("Error del servidor GAJE (HTTP {}): {}", code, err_text)
                            }],
                            "isError": true
                        }),
                    );
                }
                Err(ureq::Error::Transport(err)) => {
                    return JsonRpcResponse::error(
                        id,
                        -32000,
                        format!(
                            "Servidor GAJE no disponible en {}: {}. Asegúrate de ejecutar 'gaje-cli serve'.",
                            base_url, err
                        ),
                    );
                }
            };

            let resp_str = match resp.into_string() {
                Ok(s) => s,
                Err(e) => {
                    return JsonRpcResponse::error(
                        id,
                        -32603,
                        format!("Error leyendo cuerpo de respuesta de GAJE: {}", e),
                    )
                }
            };
            let data: Value = match serde_json::from_str(&resp_str) {
                Ok(d) => d,
                Err(e) => {
                    return JsonRpcResponse::error(
                        id,
                        -32603,
                        format!("Respuesta inválida del servidor GAJE: {}", e),
                    )
                }
            };

            let mem_id = data.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
            let n_name = data
                .get("niche")
                .and_then(|v| v.as_str())
                .unwrap_or(niche_str);
            let total = data
                .get("total_facts")
                .or_else(|| data.get("total_entries"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let persisted = data
                .get("persisted")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);

            let formatted = format!(
                "✅ Hecho almacenado exitosamente en la memoria asociativa GAJE.\nID: {}\nNicho: {}\nTotal en nicho: {}\nPersistencia atómica en disco: {}",
                mem_id,
                n_name,
                total,
                if persisted { "Confirmada" } else { "Pendiente" }
            );
            JsonRpcResponse::success(
                id,
                json!({
                    "content": [{ "type": "text", "text": formatted }],
                    "isError": false
                }),
            )
        }
    }
}

fn call_gmem_list(id: Value, arguments: Value, backend: &McpBackend) -> JsonRpcResponse {
    let niche_filter = arguments.get("niche").and_then(|n| n.as_str());
    let offset = arguments
        .get("offset")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let limit = arguments
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(50) as usize;

    let payload = match build_niche_entries_json(backend, niche_filter, offset, limit) {
        Ok(v) => v,
        Err(mut resp) => {
            resp.id = id;
            return resp;
        }
    };

    JsonRpcResponse::success(
        id,
        json!({
            "content": [{
                "type": "text",
                "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
            }],
            "isError": false
        }),
    )
}

fn call_gmem_delete(id: Value, arguments: Value, backend: &mut McpBackend) -> JsonRpcResponse {
    let target_id = match arguments.get("id").and_then(|v| v.as_u64()) {
        Some(v) => v,
        None => {
            return JsonRpcResponse::error(id, -32602, "Missing required integer argument 'id'")
        }
    };
    let niche_str = arguments.get("niche").and_then(|n| n.as_str());

    match backend {
        McpBackend::Embedded { loaded, .. } => {
            let niche = niche_str.and_then(IslandNiche::from_str);
            let removed = loaded.memory.remove_memory(niche, target_id);
            let persisted = if removed {
                persist_embedded(loaded)
            } else {
                false
            };
            let text = if removed {
                format!(
                    "✅ Recuerdo ID {} eliminado (persistencia atómica: {}).",
                    target_id,
                    if persisted { "Confirmada" } else { "Pendiente" }
                )
            } else {
                format!("⚠️ No se encontró ningún recuerdo con ID {}.", target_id)
            };
            JsonRpcResponse::success(
                id,
                json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": !removed
                }),
            )
        }
        McpBackend::Http { agent, base_url } => {
            let mut body = json!({ "id": target_id });
            if let Some(n) = niche_str {
                body["niche"] = json!(n);
            }
            let url = format!("{}/api/memory/entry", base_url);
            let body_str = serde_json::to_string(&body).unwrap_or_default();
            match agent
                .delete(&url)
                .set("Content-Type", "application/json")
                .send_string(&body_str)
            {
                Ok(resp) => {
                    let s = resp.into_string().unwrap_or_default();
                    JsonRpcResponse::success(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": s }],
                            "isError": false
                        }),
                    )
                }
                Err(ureq::Error::Status(code, resp)) => {
                    let err_text = resp.into_string().unwrap_or_default();
                    JsonRpcResponse::success(
                        id,
                        json!({
                            "content": [{
                                "type": "text",
                                "text": format!("Error del servidor GAJE (HTTP {}): {}", code, err_text)
                            }],
                            "isError": true
                        }),
                    )
                }
                Err(ureq::Error::Transport(err)) => JsonRpcResponse::error(
                    id,
                    -32000,
                    format!(
                        "Servidor GAJE no disponible en {}: {}. Asegúrate de ejecutar 'gaje-cli serve'.",
                        base_url, err
                    ),
                ),
            }
        }
    }
}

fn call_gmem_consolidate(id: Value, arguments: Value, backend: &mut McpBackend) -> JsonRpcResponse {
    let threshold = arguments
        .get("dedup_threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.92) as f32;

    match backend {
        McpBackend::Embedded { loaded, .. } => {
            let stats = loaded.memory.consolidate_memory(threshold);
            let persisted = persist_embedded(loaded);
            let payload = json!({
                "status": "consolidated",
                "threshold": threshold,
                "episodic_transferred": stats.episodic_transferred,
                "conversational_transferred": stats.conversational_transferred,
                "duplicates_pruned": stats.duplicates_pruned,
                "total_documental_entries": stats.total_documental_entries,
                "persisted": persisted
            });
            JsonRpcResponse::success(
                id,
                json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                    }],
                    "isError": false
                }),
            )
        }
        McpBackend::Http { agent, base_url } => {
            let url = format!("{}/api/memory/consolidate", base_url);
            let body_str = json!({ "dedup_threshold": threshold }).to_string();
            match agent
                .post(&url)
                .set("Content-Type", "application/json")
                .send_string(&body_str)
            {
                Ok(resp) => {
                    let s = resp.into_string().unwrap_or_default();
                    JsonRpcResponse::success(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": s }],
                            "isError": false
                        }),
                    )
                }
                Err(ureq::Error::Status(code, resp)) => {
                    let err_text = resp.into_string().unwrap_or_default();
                    JsonRpcResponse::success(
                        id,
                        json!({
                            "content": [{
                                "type": "text",
                                "text": format!("Error del servidor GAJE (HTTP {}): {}", code, err_text)
                            }],
                            "isError": true
                        }),
                    )
                }
                Err(ureq::Error::Transport(err)) => JsonRpcResponse::error(
                    id,
                    -32000,
                    format!(
                        "Servidor GAJE no disponible en {}: {}. Asegúrate de ejecutar 'gaje-cli serve'.",
                        base_url, err
                    ),
                ),
            }
        }
    }
}

fn call_gmem_stats(id: Value, backend: &McpBackend) -> JsonRpcResponse {
    let payload = match build_stats_json(backend) {
        Ok(v) => v,
        Err(mut resp) => {
            resp.id = id;
            return resp;
        }
    };
    JsonRpcResponse::success(
        id,
        json!({
            "content": [{
                "type": "text",
                "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
            }],
            "isError": false
        }),
    )
}
