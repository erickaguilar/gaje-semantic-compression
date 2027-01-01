#!/usr/bin/env python3
"""GAJE Helix — True Iterative Byte-Level BPE Tokenizer Builder (GTOK v1.0).

Entrena fusiones BPE iterativas reales sobre bytes UTF-8 (compatible 1:1 con
`GtokNativeTokenizer::encode` en Rust y `GtokTokenizer.encode` en Python),
garantizando que el 100% de los tokens del vocabulario sean alcanzables por la
cadena de merges y eliminando el colapso a byte-fallback de ~1.6 chars/token.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from gaje.processing.gtok import (
    FLAG_BPE,
    FLAG_BYTE_FALLBACK,
    GtokTokenizer,
    _BYTE_ENCODER,
)

SPECIAL_TOKENS_LIST = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<s>",
    "</s>",
    "<unk>",
    "<pad>",
    "<think>",
    "</think>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]

SPECIAL_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS_LIST) + ")"
)
PRETOKEN_RE = re.compile(
    r" ?[A-Za-zÁÉÍÓÚáéíóúÑñÜü]+| ?[0-9]+| ?[^\sA-Za-zÁÉÍÓÚáéíóúÑñÜü0-9]+|\s+"
)


def load_corpus_texts(paths: List[str]) -> List[str]:
    texts: List[str] = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            if path.endswith(".jsonl"):
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        t = obj.get("text", "")
                        if t:
                            texts.append(t)
                    except Exception:
                        texts.append(line)
            else:
                texts.append(f.read())
    return texts


def train_byte_bpe(
    texts: List[str], target_vocab_size: int = 8192, min_freq: int = 2
) -> Tuple[List[str], List[Tuple[int, int, int]], Dict[str, int], List[int]]:
    vocab: List[str] = []
    token_to_id: Dict[str, int] = {}

    def add_tok(t: str) -> int:
        if t in token_to_id:
            return token_to_id[t]
        tid = len(vocab)
        token_to_id[t] = tid
        vocab.append(t)
        return tid

    # 1. Tokens especiales
    for st in SPECIAL_TOKENS_LIST:
        add_tok(st)

    special_tokens_dict = {
        "bos": token_to_id["<s>"],
        "eos": token_to_id["<|im_end|>"],
        "unk": token_to_id["<unk>"],
        "pad": token_to_id["<pad>"],
    }
    additional_stop_ids = [
        token_to_id["<|im_end|>"],
        token_to_id["<|endoftext|>"],
        token_to_id["</s>"],
    ]

    # 2. Alfabeto base de 256 bytes UTF-8
    byte_to_tid = [add_tok(_BYTE_ENCODER[b]) for b in range(256)]

    # 3. Pretokenización por frecuencias (acelera BPE ~100x y evita merges entre palabras no deseadas)
    word_freqs: Counter[Tuple[int, ...]] = Counter()
    for text in texts:
        for chunk in SPECIAL_SPLIT_RE.split(text):
            if not chunk or chunk in token_to_id:
                continue
            for piece in PRETOKEN_RE.findall(chunk):
                ids = tuple(byte_to_tid[b] for b in piece.encode("utf-8"))
                if len(ids) >= 2:
                    word_freqs[ids] += 1

    # Convertir a estructuras mutables para actualización incremental de pares
    words: List[List[int]] = [list(w) for w in word_freqs.keys()]
    freqs: List[int] = list(word_freqs.values())

    pair_counts: Counter[Tuple[int, int]] = Counter()
    pair_to_words: Dict[Tuple[int, int], set[int]] = {}
    for w_idx, w in enumerate(words):
        f = freqs[w_idx]
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_counts[p] += f
            pair_to_words.setdefault(p, set()).add(w_idx)

    merges: List[Tuple[int, int, int]] = []
    num_merges = (
        (target_vocab_size - len(vocab))
        if target_vocab_size > 0
        else 16384
    )

    for _ in range(num_merges):
        if not pair_counts:
            break
        best_pair, best_freq = pair_counts.most_common(1)[0]
        if best_freq < min_freq:
            break

        a, b = best_pair
        new_tok_str = vocab[a] + vocab[b]
        new_id = add_tok(new_tok_str)
        merges.append((a, b, new_id))

        affected = list(pair_to_words.pop(best_pair, ()))
        pair_counts.pop(best_pair, None)

        for w_idx in affected:
            w = words[w_idx]
            f = freqs[w_idx]
            if len(w) < 2:
                continue

            # Restar pares viejos de esta palabra
            for i in range(len(w) - 1):
                old_p = (w[i], w[i + 1])
                if old_p != best_pair:
                    pair_counts[old_p] -= f
                    if pair_counts[old_p] <= 0:
                        pair_counts.pop(old_p, None)
                        pair_to_words.pop(old_p, None)

            # Aplicar merge en la palabra
            new_w: List[int] = []
            i = 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    new_w.append(new_id)
                    i += 2
                else:
                    new_w.append(w[i])
                    i += 1
            words[w_idx] = new_w

            # Sumar pares nuevos de esta palabra
            for i in range(len(new_w) - 1):
                np = (new_w[i], new_w[i + 1])
                pair_counts[np] += f
                pair_to_words.setdefault(np, set()).add(w_idx)

    # Rellenar o recortar a múltiplo de 32 sin tokens muertos si target_vocab_size == 0 (auto)
    if target_vocab_size == 0:
        aligned_size = (len(vocab) // 32) * 32
        if aligned_size < len(vocab):
            vocab = vocab[:aligned_size]
            merges = [m for m in merges if m[2] < aligned_size]
    else:
        pad_i = 0
        while len(vocab) < target_vocab_size:
            add_tok(f"<reserved_{pad_i}>")
            pad_i += 1

    return vocab, merges, special_tokens_dict, additional_stop_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="GAJE True Byte-Level BPE GTOK Builder")
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=5504,
        help="Tamaño objetivo de vocabulario (0 = auto múltiplo de 32 sin tokens <reserved_N>)",
    )
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--output", default="data/gtok_spanish_5504_v2.bin")
    parser.add_argument(
        "--corpus",
        nargs="+",
        default=[
            "data/gaje_spanish_curriculum_v1.jsonl",
            "data/gaje_genesis_expanded.jsonl",
            "data/datasets/dataset_es_ext.txt",
            "data/datasets/coherence_es.txt",
            "data/datasets/expert_rust.txt",
            "data/datasets/dataset_born_2000.txt",
        ],
    )
    args = parser.parse_args()

    texts = load_corpus_texts(args.corpus)
    print(f"[*] Corpus cargado: {len(texts)} documentos para BPE iterativo (V={args.vocab_size})...")
    vocab, merges, special_tokens, stop_ids = train_byte_bpe(
        texts, target_vocab_size=args.vocab_size, min_freq=args.min_freq
    )

    gtok = GtokTokenizer(
        vocab=vocab,
        merges=merges,
        special_tokens=special_tokens,
        additional_stop_ids=stop_ids,
        flags=FLAG_BPE | FLAG_BYTE_FALLBACK,
    )
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    gtok.save(args.output)

    # Verificar paridad y eficiencia en español
    sample = (
        "<|im_start|>system\nEres GAJE AI, un asistente genómico soberano, conciso y útil.<|im_end|>\n"
        "<|im_start|>user\n¿Cuál es la capital de España y qué es la memoria asociativa?<|im_end|>\n"
        "<|im_start|>assistant\nLa capital de España es Madrid. La memoria asociativa recupera hechos por significado.<|im_end|>"
    )
    ids = gtok.encode(sample)
    decoded = gtok.decode(ids)
    assert decoded == sample, f"Mismatch:\n{decoded!r}\nvs\n{sample!r}"

    # Medir cobertura completa sobre el currículo train
    train_texts = load_corpus_texts(["data/gaje_spanish_curriculum_v1.jsonl"])
    tot_chars = sum(len(t) for t in train_texts)
    tot_toks = sum(len(gtok.encode(t)) for t in train_texts)
    size_kb = os.path.getsize(args.output) / 1024.0

    reserved_cnt = sum(1 for t in vocab if t.startswith("<reserved_"))
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  • Guardado en      : {args.output} ({size_kb:.1f} KB)")
    print(f"  • Vocabulario      : {len(vocab)} tokens ({len(merges)} merges BPE reales | {reserved_cnt} reserved)")
    print(f"  • Paridad roundtrip: ✅ EXACTA (sample {len(sample)} chars -> {len(ids)} tokens)")
    print(f"  • Eficiencia train : {tot_toks:,} tokens totales | {tot_chars / max(tot_toks, 1):.2f} chars/token (avg {tot_toks / max(len(train_texts), 1):.1f} tok/seq)")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")


if __name__ == "__main__":
    main()
