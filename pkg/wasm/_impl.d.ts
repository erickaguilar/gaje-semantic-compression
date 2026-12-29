/* tslint:disable */
/* eslint-disable */

export class GajeWasmEngine {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Emite decisiones motoras estructuradas (Tool Calling / Actuadores).
     */
    actuate(prompt: string, tools_schema_json: string): string;
    /**
     * Ejecuta el ciclo autonómico de consolidación de memoria (sueño biológico en background).
     */
    autonomic_sleep_cycle(dedup_threshold: number): string;
    /**
     * Chat end-to-end: recibe texto del usuario y retorna la respuesta generada.
     */
    chat(prompt: string, max_tokens: number, temperature: number, repetition_penalty: number): string;
    /**
     * Chat end-to-end con inyección automática de memoria asociativa e ingesta de turno.
     */
    chat_with_memory(prompt: string, max_tokens: number, temperature: number, repetition_penalty: number, inject_rag: boolean): string;
    /**
     * Decodifica una secuencia de IDs de tokens a string.
     */
    decode(ids: Uint32Array | number[]): string;
    /**
     * Tokeniza un texto a un arreglo de IDs de tokens en JS.
     */
    encode(text: string): Uint32Array;
    /**
     * Exporta la memoria de un nicho a formato binario .gmem v2 para persistencia en IndexedDB/OPFS.
     */
    export_gmem_island(niche: string): Uint8Array;
    /**
     * Formatea un prompt con los delimitadores canónicos según la plantilla del organismo.
     */
    format_prompt(prompt: string, system_prompt: string): string;
    /**
     * Generación completa autorregresiva en Rust nativo sobre WASM.
     */
    generate(prompt_ids: Uint32Array | number[], max_tokens: number, temperature: number, repetition_penalty: number, stop_ids: Uint32Array | number[]): Uint32Array;
    /**
     * Retorna el identificador canónico de la plantilla de chat detectada desde la cabecera/GTOK.
     */
    get_chat_template(): string;
    /**
     * Retorna los últimos fragmentos de contexto RAG inyectados en formato JSON.
     */
    get_last_rag_injected(): string;
    /**
     * Retorna estadísticas en tiempo real del estrato de memoria Island.
     */
    get_memory_stats(): string;
    /**
     * Retorna información arquitectónica y de linaje genómico del modelo como objeto JSON.
     */
    get_model_info(): string;
    /**
     * Retorna los IDs numéricos de los tokens de parada configurados para este organismo.
     */
    get_stop_tokens(): Uint32Array;
    /**
     * Importa la memoria de un nicho desde bytes binarios .gmem v2 recuperados de IndexedDB/OPFS.
     */
    import_gmem_island(niche: string, bytes: Uint8Array | number[]): void;
    /**
     * Ingesta sensorial: registra un nuevo recuerdo en el nicho de memoria Island especificado.
     */
    ingest_sensory(text: string, vector: Float32Array | number[], niche: string, custom_id?: bigint | null): bigint;
    /**
     * Inicializa las tablas de cómputo matemático globales para WASM.
     */
    static init_engine(): void;
    /**
     * Carga el organismo genómico .flat directamente desde un ArrayBuffer / Uint8Array en JS.
     */
    static load_from_bytes(bytes: Uint8Array | number[]): GajeWasmEngine;
    /**
     * Limpia el estado interno de KV Cache para reiniciar la conversación.
     */
    reset_cache(): void;
    /**
     * Recupera los contextos más resonantes en la memoria Island como objeto JSON.
     */
    retrieve_context(query_text: string, query_vector: Float32Array | number[], top_k: number): string;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_gajewasmengine_free: (a: number, b: number) => void;
    readonly gajewasmengine_actuate: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly gajewasmengine_autonomic_sleep_cycle: (a: number, b: number, c: number) => void;
    readonly gajewasmengine_chat: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly gajewasmengine_chat_with_memory: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly gajewasmengine_decode: (a: number, b: number, c: number, d: number) => void;
    readonly gajewasmengine_encode: (a: number, b: number, c: number, d: number) => void;
    readonly gajewasmengine_export_gmem_island: (a: number, b: number, c: number, d: number) => void;
    readonly gajewasmengine_format_prompt: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly gajewasmengine_generate: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => void;
    readonly gajewasmengine_get_chat_template: (a: number, b: number) => void;
    readonly gajewasmengine_get_last_rag_injected: (a: number, b: number) => void;
    readonly gajewasmengine_get_memory_stats: (a: number, b: number) => void;
    readonly gajewasmengine_get_model_info: (a: number, b: number) => void;
    readonly gajewasmengine_get_stop_tokens: (a: number, b: number) => void;
    readonly gajewasmengine_import_gmem_island: (a: number, b: number, c: number, d: number, e: number, f: number) => void;
    readonly gajewasmengine_ingest_sensory: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: bigint) => void;
    readonly gajewasmengine_init_engine: () => void;
    readonly gajewasmengine_load_from_bytes: (a: number, b: number, c: number) => void;
    readonly gajewasmengine_reset_cache: (a: number) => void;
    readonly gajewasmengine_retrieve_context: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly __wbindgen_export: (a: number) => void;
    readonly __wbindgen_export2: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_export3: (a: number, b: number, c: number) => void;
    readonly __wbindgen_export4: (a: number, b: number) => number;
    readonly __wbindgen_export5: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export6: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
