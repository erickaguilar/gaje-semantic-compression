//! Suite de Integración de Compatibilidad OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/embeddings`)
//! y autenticación opcional `--api-key` (Prioridad 2).

use serde_json::{json, Value};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct ServerGuard {
    child: Child,
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_local_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind puerto libre");
    listener.local_addr().unwrap().port()
}

fn wait_for_server(base_url: &str, api_key: Option<&str>) {
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(2))
        .build();
    let deadline = Instant::now() + Duration::from_secs(25);
    let url = format!("{}/v1/models", base_url);
    while Instant::now() < deadline {
        let mut req = agent.get(&url);
        if let Some(k) = api_key {
            req = req.set("Authorization", &format!("Bearer {}", k));
        }
        if let Ok(resp) = req.call() {
            if resp.status() == 200 {
                return;
            }
        }
        thread::sleep(Duration::from_millis(150));
    }
    panic!(
        "El servidor gaje-cli serve no respondió a tiempo en {}",
        url
    );
}

#[test]
fn test_openai_endpoints_and_bearer_auth() {
    let model_path = "models/production/smollm2_135m_from_q4.gaje";
    if !Path::new(model_path).exists() {
        eprintln!(
            "SKIP test_openai_endpoints_and_bearer_auth: falta {}",
            model_path
        );
        return;
    }

    let port = free_local_port();
    let base_url = format!("http://127.0.0.1:{}", port);
    let secret = "gaje-test-secret-key-2026";

    let child = Command::new(env!("CARGO_BIN_EXE_gaje-cli"))
        .args([
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--model",
            model_path,
            "--api-key",
            secret,
            "--chat-only",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("No se pudo iniciar gaje-cli serve");
    let _guard = ServerGuard { child };

    wait_for_server(&base_url, Some(secret));

    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(30))
        .build();

    // 1. Verificar rechazo 401 sin Bearer token
    let unauth = agent.get(&format!("{}/v1/models", base_url)).call();
    match unauth {
        Err(ureq::Error::Status(401, _)) => {}
        other => panic!("Se esperaba HTTP 401 sin api-key, obtenido: {:?}", other),
    }

    // 2. GET /v1/models con Bearer válido
    let models_resp = agent
        .get(&format!("{}/v1/models", base_url))
        .set("Authorization", &format!("Bearer {}", secret))
        .call()
        .expect("GET /v1/models debe responder 200");
    assert_eq!(models_resp.status(), 200);
    let models_json: Value = serde_json::from_str(&models_resp.into_string().unwrap()).unwrap();
    assert_eq!(models_json["object"], "list");
    let data = models_json["data"].as_array().unwrap();
    assert!(
        data.iter()
            .any(|m| m["id"] == "smollm2_135m_from_q4.gaje" && m["owned_by"] == "gaje"),
        "Modelo activo ausente en /v1/models: {:?}",
        models_json
    );

    // 3. POST /v1/embeddings (single & batch)
    let emb_body = json!({
        "model": "smollm2_135m_from_q4.gaje",
        "input": ["GAJE semantic compression", "water boils at 100 degrees Celsius"]
    });
    let emb_resp = agent
        .post(&format!("{}/v1/embeddings", base_url))
        .set("Authorization", &format!("Bearer {}", secret))
        .set("Content-Type", "application/json")
        .send_string(&emb_body.to_string())
        .expect("POST /v1/embeddings debe responder 200");
    assert_eq!(emb_resp.status(), 200);
    let emb_json: Value = serde_json::from_str(&emb_resp.into_string().unwrap()).unwrap();
    assert_eq!(emb_json["object"], "list");
    let emb_data = emb_json["data"].as_array().unwrap();
    assert_eq!(emb_data.len(), 2);
    let v0: Vec<f64> = emb_data[0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    assert!(!v0.is_empty());
    let norm: f64 = v0.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-3,
        "Embedding debe estar normalizado L2: norm={}",
        norm
    );

    // 4. POST /v1/chat/completions (non-streaming + stop string + usage)
    let chat_body = json!({
        "model": "smollm2_135m_from_q4.gaje",
        "messages": [
            { "role": "system", "content": "Answer concisely." },
            { "role": "user", "content": "What is the capital of France?" }
        ],
        "temperature": 0.0,
        "max_tokens": 24,
        "stop": ["."],
        "stream": false
    });
    let chat_resp = agent
        .post(&format!("{}/v1/chat/completions", base_url))
        .set("Authorization", &format!("Bearer {}", secret))
        .set("Content-Type", "application/json")
        .send_string(&chat_body.to_string())
        .expect("POST /v1/chat/completions debe responder 200");
    assert_eq!(chat_resp.status(), 200);
    assert!(chat_resp.header("X-GAJE-Memory-Status").is_some());
    let chat_json: Value = serde_json::from_str(&chat_resp.into_string().unwrap()).unwrap();
    assert_eq!(chat_json["object"], "chat.completion");
    let content = chat_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(
        content.to_lowercase().contains("paris"),
        "Respuesta inesperada en /v1/chat/completions: {:?}",
        content
    );
    assert!(chat_json["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
    assert!(
        chat_json["usage"]["completion_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    // 5. POST /v1/chat/completions (streaming SSE + [DONE])
    let stream_body = json!({
        "model": "smollm2_135m_from_q4.gaje",
        "messages": [
            { "role": "user", "content": "Say hello." }
        ],
        "temperature": 0.0,
        "max_tokens": 12,
        "stream": true
    });
    let stream_resp = agent
        .post(&format!("{}/v1/chat/completions", base_url))
        .set("Authorization", &format!("Bearer {}", secret))
        .set("Content-Type", "application/json")
        .send_string(&stream_body.to_string())
        .expect("POST /v1/chat/completions stream=true debe responder 200");
    assert_eq!(stream_resp.status(), 200);
    assert!(stream_resp
        .header("Content-Type")
        .unwrap_or("")
        .contains("text/event-stream"));
    let sse_text = stream_resp.into_string().unwrap();
    assert!(sse_text.contains("chat.completion.chunk"));
    assert!(sse_text.contains("data: [DONE]"));
}
