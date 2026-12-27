//! Capa de Compatibilidad OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/embeddings`)
//!
//! Permite conectar clientes estándar (Open WebUI, Cursor, Continue, LiteLLM, SDKs Python/TS)
//! directamente al servidor nativo `gaje-cli serve` sin adaptadores externos.

use crate::cli::models as models_cmd;
use crate::compute::island::{
    detect_chat_template_from_tokenizer, prepare_prompt_with_memory, ChatMessage,
};
use crate::server::streaming::{clean_special_tokens, ChannelReader};
use crate::server::LoadedModel;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::Path;
use std::sync::mpsc::channel;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Request, Response, StatusCode};

#[derive(Deserialize, Debug)]
pub struct OpenAiMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
}

impl OpenAiMessage {
    pub fn text_content(&self) -> String {
        match &self.content {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| {
                    if p.get("type").and_then(|v| v.as_str()) == Some("text") {
                        p.get("text").and_then(|v| v.as_str())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    }
}

#[derive(Deserialize, Debug, Default)]
pub struct GajeMemoryExtension {
    #[serde(default)]
    pub enabled: bool,
    pub threshold: Option<f32>,
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSpec {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopSpec::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            StopSpec::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Deserialize, Debug)]
pub struct OpenAiChatRequest {
    pub model: Option<String>,
    pub messages: Vec<OpenAiMessage>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub stop: Option<StopSpec>,
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: bool,
    pub repetition_penalty: Option<f32>,
    pub gaje_memory: Option<GajeMemoryExtension>,
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum EmbeddingsInput {
    Single(String),
    Multiple(Vec<String>),
}

impl EmbeddingsInput {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            EmbeddingsInput::Single(s) => vec![s],
            EmbeddingsInput::Multiple(v) => v,
        }
    }
}

#[derive(Deserialize, Debug)]
pub struct OpenAiEmbeddingsRequest {
    pub model: Option<String>,
    pub input: EmbeddingsInput,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn json_response(
    status: u16,
    body: Value,
    extra_headers: &[(&str, &str)],
) -> Response<std::io::Cursor<Vec<u8>>> {
    let mut resp = Response::from_string(body.to_string()).with_status_code(StatusCode(status));
    resp.add_header(Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap());
    resp.add_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap());
    for (k, v) in extra_headers {
        if let Ok(h) = Header::from_bytes(k.as_bytes(), v.as_bytes()) {
            resp.add_header(h);
        }
    }
    resp
}

/// Verifica autorización Bearer opcional si el servidor se inició con `--api-key`.
pub fn check_bearer_auth(request: &Request, expected_key: Option<&str>) -> bool {
    let Some(expected) = expected_key else {
        return true;
    };
    if expected.is_empty() {
        return true;
    }
    for header in request.headers() {
        if header.field.equiv("Authorization") {
            let val = header.value.as_str().trim();
            if let Some(token) = val
                .strip_prefix("Bearer ")
                .or_else(|| val.strip_prefix("bearer "))
            {
                return token.trim() == expected;
            }
        }
    }
    false
}

/// Responde `401 Unauthorized` en formato estándar OpenAI.
pub fn respond_unauthorized(request: Request) {
    let body = json!({
        "error": {
            "message": "Invalid or missing API key. Provide 'Authorization: Bearer <token>'.",
            "type": "invalid_request_error",
            "code": "invalid_api_key"
        }
    });
    let _ = request.respond(json_response(401, body, &[]));
}

/// `GET /v1/models`
pub fn handle_list_models(request: Request, models_dir: &Path, active_name: Option<&str>) {
    let now = unix_now();
    let discovered = models_cmd::list_models(models_dir).unwrap_or_default();
    let mut seen = HashSet::new();
    let mut data = Vec::new();

    if let Some(active) = active_name {
        seen.insert(active.to_string());
        data.push(json!({
            "id": active,
            "object": "model",
            "created": now,
            "owned_by": "gaje",
            "active": true
        }));
    }

    for m in discovered {
        if seen.insert(m.filename.clone()) {
            data.push(json!({
                "id": m.filename,
                "object": "model",
                "created": now,
                "owned_by": "gaje",
                "active": false
            }));
        }
    }

    let body = json!({
        "object": "list",
        "data": data
    });
    let _ = request.respond(json_response(200, body, &[]));
}

fn find_stop_cut(text: &str, stops: &[String]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    for s in stops {
        if let Some(idx) = text.find(s.as_str()) {
            earliest = Some(match earliest {
                Some(prev) => prev.min(idx),
                None => idx,
            });
        }
    }
    earliest
}

/// `POST /v1/chat/completions` (streaming SSE y no-streaming)
pub fn handle_chat_completions(
    mut request: Request,
    loaded: &mut LoadedModel,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let header_use_memory = request.headers().iter().any(|h| {
        h.field.equiv("X-GAJE-Use-Memory")
            && matches!(
                h.value.as_str().trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
    });

    let mut body_str = String::new();
    request.as_reader().read_to_string(&mut body_str)?;

    let req: OpenAiChatRequest = match serde_json::from_str(&body_str) {
        Ok(r) => r,
        Err(e) => {
            let err = json!({
                "error": {
                    "message": format!("Invalid JSON body: {}", e),
                    "type": "invalid_request_error",
                    "code": "invalid_json"
                }
            });
            let _ = request.respond(json_response(400, err, &[]));
            return Ok(());
        }
    };

    if req.messages.is_empty() {
        let err = json!({
            "error": {
                "message": "'messages' must contain at least one message.",
                "type": "invalid_request_error",
                "code": "empty_messages"
            }
        });
        let _ = request.respond(json_response(400, err, &[]));
        return Ok(());
    }

    // Separar system prompt, historial previo y último mensaje de usuario
    let mut system_parts = Vec::new();
    let mut dialog_msgs: Vec<ChatMessage> = Vec::new();
    for m in &req.messages {
        let role_l = m.role.to_ascii_lowercase();
        let txt = m.text_content();
        if role_l == "system" || role_l == "developer" {
            if !txt.trim().is_empty() {
                system_parts.push(txt);
            }
        } else {
            dialog_msgs.push(ChatMessage::new(role_l, txt));
        }
    }

    let sys_prompt = if system_parts.is_empty() {
        "You are GAJE, a concise and accurate local AI assistant.".to_string()
    } else {
        system_parts.join("\n")
    };

    let (history_msgs, user_msg) = if let Some(last) = dialog_msgs.pop() {
        (dialog_msgs, last.text().to_string())
    } else {
        (Vec::new(), String::new())
    };

    let use_memory =
        header_use_memory || req.gaje_memory.as_ref().map(|m| m.enabled).unwrap_or(false);
    let mem_threshold = req.gaje_memory.as_ref().and_then(|m| m.threshold);

    // Resolución soberana de plantilla (Zero Heuristics)
    let template = detect_chat_template_from_tokenizer(&loaded.tokenizer);
    let mem_config = loaded.memory_config(use_memory, mem_threshold);
    let (full_prompt, telemetry) = prepare_prompt_with_memory(
        &user_msg,
        if history_msgs.is_empty() {
            None
        } else {
            Some(history_msgs.as_slice())
        },
        &sys_prompt,
        template,
        &loaded.llm,
        &loaded.tokenizer,
        Some(&loaded.memory),
        &mem_config,
    );

    let prompt_tokens: Vec<usize> = loaded
        .tokenizer
        .encode(&full_prompt, false)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|t| t as usize)
        .collect();

    if prompt_tokens.is_empty() {
        let err = json!({
            "error": {
                "message": "Tokenized prompt is empty.",
                "type": "invalid_request_error",
                "code": "empty_prompt"
            }
        });
        let _ = request.respond(json_response(400, err, &[]));
        return Ok(());
    }

    let max_tokens = req.max_tokens.unwrap_or(256).max(1);
    let temperature = req.temperature.unwrap_or(0.3);
    let _top_p = req.top_p.unwrap_or(0.9);
    let _seed = req.seed;
    let rep_penalty = req.repetition_penalty.unwrap_or(1.1);
    let stop_strings = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let model_id = req.model.unwrap_or_else(|| loaded.name.clone());
    let created = unix_now();
    let completion_id = format!("chatcmpl-gaje-{}", created);
    let mem_status_hdr = telemetry.state.as_str();

    let eos_ids: HashSet<usize> = {
        let mut stops = loaded.tokenizer.get_stop_tokens();
        if stops.is_empty() {
            stops = vec![0, 2, 151643, 151644, 151645];
        }
        stops.into_iter().map(|t| t as usize).collect()
    };

    let n_prompt = prompt_tokens.len();

    if req.stream {
        let (tx, rx) = channel::<Vec<u8>>();
        let reader = ChannelReader::new(rx);
        let response = Response::new(
            StatusCode(200),
            vec![
                Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..]).unwrap(),
                Header::from_bytes(&b"Cache-Control"[..], &b"no-cache"[..]).unwrap(),
                Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap(),
                Header::from_bytes(&b"X-GAJE-Memory-Status"[..], mem_status_hdr.as_bytes())
                    .unwrap(),
            ],
            reader,
            None,
            None,
        );
        let respond_handle = thread::spawn(move || {
            let _ = request.respond(response);
        });

        // Chunk inicial de rol
        let init_chunk = json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant", "content": "" },
                "finish_reason": Value::Null
            }]
        });
        let _ = tx.send(format!("data: {}\n\n", init_chunk).into_bytes());

        loaded.llm.clear_cache_core();
        for &tid in &prompt_tokens[..n_prompt - 1] {
            let _ = loaded.llm.forward_blocks_only(tid);
        }
        let mut last_logits = match loaded.llm.forward_core(prompt_tokens[n_prompt - 1], false) {
            Ok(l) => l,
            Err(_) => {
                let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                drop(tx);
                let _ = respond_handle.join();
                return Ok(());
            }
        };

        let mut generated_tokens = Vec::new();
        let mut emitted_text = String::new();
        let mut seen_tokens: HashSet<usize> = HashSet::new();
        let mut finish_reason = "length";

        for _ in 0..max_tokens {
            if last_logits.is_empty() {
                finish_reason = "stop";
                break;
            }
            let mut logits = last_logits.clone();
            if rep_penalty > 1.0 {
                for &t in &seen_tokens {
                    if t < logits.len() {
                        if logits[t] < 0.0 {
                            logits[t] *= rep_penalty;
                        } else {
                            logits[t] /= rep_penalty;
                        }
                    }
                }
            }

            let next_token = if temperature <= 0.01 {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            } else {
                crate::compute::sampling::sample_min_p(&logits, temperature, 0.05).unwrap_or(0)
            };

            if eos_ids.contains(&next_token) {
                finish_reason = "stop";
                break;
            }

            generated_tokens.push(next_token);
            seen_tokens.insert(next_token);

            let full_curr = loaded
                .tokenizer
                .decode(
                    &generated_tokens
                        .iter()
                        .map(|&t| t as u32)
                        .collect::<Vec<_>>(),
                    false,
                )
                .unwrap_or_default();
            let clean_full = clean_special_tokens(&full_curr);

            if let Some(cut_idx) = find_stop_cut(&clean_full, &stop_strings) {
                if cut_idx > emitted_text.len() {
                    let piece = &clean_full[emitted_text.len()..cut_idx];
                    let chunk = json!({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": piece },
                            "finish_reason": Value::Null
                        }]
                    });
                    let _ = tx.send(format!("data: {}\n\n", chunk).into_bytes());
                }
                finish_reason = "stop";
                break;
            }

            if clean_full.len() > emitted_text.len() {
                let piece = &clean_full[emitted_text.len()..];
                let chunk = json!({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": piece },
                        "finish_reason": Value::Null
                    }]
                });
                emitted_text = clean_full;
                if tx
                    .send(format!("data: {}\n\n", chunk).into_bytes())
                    .is_err()
                {
                    break;
                }
            }

            match loaded.llm.forward_core(next_token, false) {
                Ok(next_l) => last_logits = next_l,
                Err(_) => break,
            }
        }

        let mut final_chunk = json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": n_prompt,
                "completion_tokens": generated_tokens.len(),
                "total_tokens": n_prompt + generated_tokens.len()
            }
        });
        if use_memory {
            final_chunk["gaje_telemetry"] = json!(&telemetry);
        }
        let _ = tx.send(format!("data: {}\n\n", final_chunk).into_bytes());
        let _ = tx.send(b"data: [DONE]\n\n".to_vec());
        drop(tx);
        let _ = respond_handle.join();
        return Ok(());
    }

    // Modo No-Streaming
    loaded.llm.clear_cache_core();
    for &tid in &prompt_tokens[..n_prompt - 1] {
        let _ = loaded.llm.forward_blocks_only(tid);
    }
    let mut last_logits = loaded
        .llm
        .forward_core(prompt_tokens[n_prompt - 1], false)?;

    let mut generated_tokens = Vec::new();
    let mut seen_tokens: HashSet<usize> = HashSet::new();
    let mut finish_reason = "length";
    let mut final_text = String::new();

    for _ in 0..max_tokens {
        if last_logits.is_empty() {
            finish_reason = "stop";
            break;
        }
        let mut logits = last_logits.clone();
        if rep_penalty > 1.0 {
            for &t in &seen_tokens {
                if t < logits.len() {
                    if logits[t] < 0.0 {
                        logits[t] *= rep_penalty;
                    } else {
                        logits[t] /= rep_penalty;
                    }
                }
            }
        }
        let next_token = if temperature <= 0.01 {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(idx, _)| idx)
                .unwrap_or(0)
        } else {
            crate::compute::sampling::sample_min_p(&logits, temperature, 0.05).unwrap_or(0)
        };
        if eos_ids.contains(&next_token) {
            finish_reason = "stop";
            break;
        }
        generated_tokens.push(next_token);
        seen_tokens.insert(next_token);

        let full_curr = loaded
            .tokenizer
            .decode(
                &generated_tokens
                    .iter()
                    .map(|&t| t as u32)
                    .collect::<Vec<_>>(),
                true,
            )
            .unwrap_or_default();
        let clean_full = clean_special_tokens(&full_curr);
        if let Some(cut_idx) = find_stop_cut(&clean_full, &stop_strings) {
            final_text = clean_full[..cut_idx].trim().to_string();
            finish_reason = "stop";
            break;
        }
        final_text = clean_full.trim().to_string();

        match loaded.llm.forward_core(next_token, false) {
            Ok(next_l) => last_logits = next_l,
            Err(_) => break,
        }
    }

    let completion_tokens = generated_tokens.len();
    let mut resp_body = json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": final_text
            },
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": n_prompt,
            "completion_tokens": completion_tokens,
            "total_tokens": n_prompt + completion_tokens
        }
    });
    if use_memory {
        resp_body["gaje_telemetry"] = json!(&telemetry);
    }

    let _ = request.respond(json_response(
        200,
        resp_body,
        &[("X-GAJE-Memory-Status", mem_status_hdr)],
    ));
    Ok(())
}

/// `POST /v1/embeddings`
pub fn handle_embeddings(
    mut request: Request,
    loaded: &LoadedModel,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut body_str = String::new();
    request.as_reader().read_to_string(&mut body_str)?;

    let req: OpenAiEmbeddingsRequest = match serde_json::from_str(&body_str) {
        Ok(r) => r,
        Err(e) => {
            let err = json!({
                "error": {
                    "message": format!("Invalid JSON body: {}", e),
                    "type": "invalid_request_error",
                    "code": "invalid_json"
                }
            });
            let _ = request.respond(json_response(400, err, &[]));
            return Ok(());
        }
    };

    let model_id = req.model.unwrap_or_else(|| loaded.name.clone());
    let inputs = req.input.into_vec();
    let mut data = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;

    for (idx, text) in inputs.iter().enumerate() {
        let toks = loaded.tokenizer.encode(text, false).unwrap_or_default();
        total_tokens += toks.len();

        let mut vec = loaded
            .llm
            .embed_text(text, &loaded.tokenizer)
            .map_err(|e| format!("Error extrayendo embedding: {}", e))?;

        // Aplicar centrado satélite μ + re-normalización L2 si está calibrado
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

        data.push(json!({
            "object": "embedding",
            "index": idx,
            "embedding": vec
        }));
    }

    let body = json!({
        "object": "list",
        "data": data,
        "model": model_id,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens
        }
    });
    let _ = request.respond(json_response(200, body, &[]));
    Ok(())
}
