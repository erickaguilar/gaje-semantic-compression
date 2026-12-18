#!/usr/bin/env python3
"""
Reproducible Head-to-Head Q4_0 Benchmark: GAJE Engine vs. llama.cpp

Uses only Python 3 stdlib so it runs identically on Termux (aarch64-android),
Linux, and macOS without external dependencies.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import pty
import re
import resource
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]


def detect_default_gaje_model() -> str:
    candidates = [
        ROOT_DIR / "models/production/smollm2_135m_from_q4.gaje",
        ROOT_DIR / "models/production/smollm2_135m.gaje",
    ]
    for path in candidates:
        if path.exists():
            return str(path.relative_to(ROOT_DIR))
    return "models/production/smollm2_135m_from_q4.gaje"


def read_cpu_topology() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "logical_cores": os.cpu_count() or 1,
        "cpus_allowed_list": None,
        "freq_clusters_khz": {},
    }

    status_path = Path("/proc/self/status")
    if status_path.exists():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("Cpus_allowed_list:"):
                    info["cpus_allowed_list"] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass

    clusters: dict[int, list[int]] = {}
    for freq_file in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq")):
        try:
            cpu_name = Path(freq_file).parts[-3]
            cpu_id = int(cpu_name.replace("cpu", ""))
            freq_khz = int(Path(freq_file).read_text(encoding="utf-8").strip())
            clusters.setdefault(freq_khz, []).append(cpu_id)
        except (OSError, ValueError):
            continue

    info["freq_clusters_khz"] = {
        str(k): sorted(v) for k, v in sorted(clusters.items())
    }
    return info


def get_binary_version(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return " | ".join(lines[:2]) if lines else "unknown"
    except Exception as exc:
        return f"unavailable ({exc})"


def maxrss_to_mib(ru_maxrss: int) -> float:
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


def run_measured_process(
    cmd: list[str],
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryFile(mode="w+b") as out_f, tempfile.TemporaryFile(mode="w+b") as err_f:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_f,
            stderr=err_f,
        )
        if hasattr(os, "wait4"):
            _, status, rusage = os.wait4(proc.pid, 0)
            returncode = os.waitstatus_to_exitcode(status)
            peak_rss_mib = maxrss_to_mib(rusage.ru_maxrss)
        else:
            returncode = proc.wait()
            peak_rss_mib = None
        wall_s = time.perf_counter() - t0

        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")

    return {
        "returncode": returncode,
        "wall_s": wall_s,
        "peak_rss_mib": peak_rss_mib,
        "stdout": stdout,
        "stderr": stderr,
    }


def run_measured_pty(
    cmd: list[str],
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run a CLI that writes interactive output to /dev/tty using a PTY + wait4."""
    master_fd, slave_fd = pty.openpty()
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        env=env,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        preexec_fn=os.setsid,
    )
    os.close(slave_fd)

    chunks: list[bytes] = []
    try:
        while True:
            rlist, _, _ = select.select([master_fd], [], [], 0.5)
            if rlist:
                try:
                    data = os.read(master_fd, 4096)
                    if not data:
                        break
                    chunks.append(data)
                except OSError:
                    break
            elif proc.poll() is not None:
                break
    finally:
        os.close(master_fd)

    if hasattr(os, "wait4"):
        _, status, rusage = os.wait4(proc.pid, 0)
        returncode = os.waitstatus_to_exitcode(status)
        peak_rss_mib = maxrss_to_mib(rusage.ru_maxrss)
    else:
        returncode = proc.wait()
        peak_rss_mib = None
    wall_s = time.perf_counter() - t0

    raw = b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")
    ansi_clean = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw)
    return {
        "returncode": returncode,
        "wall_s": wall_s,
        "peak_rss_mib": peak_rss_mib,
        "stdout": ansi_clean,
        "stderr": "",
    }


def parse_gaje_output(stdout: str, stderr: str) -> dict[str, Any]:
    combined = f"{stdout}\n{stderr}"
    load_match = re.search(r"Modelo listo en ([0-9.]+)\s*ms", combined)
    perf_match = re.search(
        r"\[([0-9.]+)\s+tok/s\s*·\s*(\d+)\s+tokens\s*·\s*([0-9.]+)s\]",
        combined,
    )

    body_lines: list[str] = []
    after_ready = False
    for line in stdout.splitlines():
        s = line.strip()
        if "Modelo listo en" in s:
            after_ready = True
            continue
        if after_ready:
            if s.startswith("[") and "tok/s" in s:
                continue
            if s:
                body_lines.append(s)

    sample = " ".join(body_lines).strip()
    return {
        "load_ms": float(load_match.group(1)) if load_match else None,
        "decode_tps": float(perf_match.group(1)) if perf_match else None,
        "prefill_tps": None,
        "tokens": int(perf_match.group(2)) if perf_match else None,
        "gen_s": float(perf_match.group(3)) if perf_match else None,
        "sample": sample[:140],
    }


def parse_llama_cli_output(stdout: str, stderr: str, prompt: str) -> dict[str, Any]:
    combined = f"{stdout}\n{stderr}"

    load_match = re.search(r"load time\s*=\s*([0-9.]+)\s*ms", combined)
    # Termux / modern llama-cli format: [ Prompt: 786.4 t/s | Generation: 168.0 t/s ]
    modern_match = re.search(
        r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]",
        combined,
    )
    # Classic llama.cpp perf print format
    classic_prompt = re.search(
        r"prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*\d+\s*tokens.*?\(\s*([0-9.]+)\s*tokens per second\)",
        combined,
    )
    classic_eval = re.search(
        r"(?<!prompt )eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*([0-9.]+)\s*tokens per second\)",
        combined,
    )

    prefill_tps = None
    decode_tps = None
    tokens = None
    if modern_match:
        prefill_tps = float(modern_match.group(1))
        decode_tps = float(modern_match.group(2))
    else:
        if classic_prompt:
            prefill_tps = float(classic_prompt.group(1))
        if classic_eval:
            tokens = int(classic_eval.group(1))
            decode_tps = float(classic_eval.group(2))

    # Extract generated answer lines after "> <prompt>"
    sample_lines: list[str] = []
    capturing = False
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("> ") and prompt[:20] in s:
            capturing = True
            continue
        if capturing:
            if s.startswith("[ Prompt:") or s == "Exiting...":
                break
            if s:
                sample_lines.append(s)

    sample = " ".join(sample_lines).strip()
    if not sample:
        # Fallback if banner format differs
        clean = [
            ln.strip()
            for ln in stdout.splitlines()
            if ln.strip() and not ln.strip().startswith("[")
        ]
        sample = " ".join(clean[-3:])

    return {
        "load_ms": float(load_match.group(1)) if load_match else None,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "tokens": tokens,
        "gen_s": None,
        "sample": sample[:140],
    }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def med(key: str) -> float | None:
        vals = [r[key] for r in runs if r.get(key) is not None]
        return statistics.median(vals) if vals else None

    def min_max(key: str) -> tuple[float, float] | None:
        vals = [r[key] for r in runs if r.get(key) is not None]
        return (min(vals), max(vals)) if vals else None

    return {
        "runs": len(runs),
        "decode_tps_median": med("decode_tps"),
        "decode_tps_range": min_max("decode_tps"),
        "prefill_tps_median": med("prefill_tps"),
        "load_ms_median": med("load_ms"),
        "wall_s_median": med("wall_s"),
        "peak_rss_mib_median": med("peak_rss_mib"),
        "tokens_median": med("tokens"),
        "sample": runs[-1].get("sample", "") if runs else "",
    }


def run_llama_bench(
    llama_bench_bin: str,
    gguf_model: str,
    thread_counts: list[int],
    tokens: int,
    runs: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for t in thread_counts:
        cmd = [
            llama_bench_bin,
            "-m",
            gguf_model,
            "-t",
            str(t),
            "-p",
            "16",
            "-n",
            str(tokens),
            "-r",
            str(runs),
            "-ngl",
            "0",
            "-o",
            "json",
        ]
        res = run_measured_process(cmd)
        if res["returncode"] != 0:
            raise RuntimeError(
                f"llama-bench failed (t={t}, code={res['returncode']}):\n{res['stderr']}"
            )
        rows = json.loads(res["stdout"])
        pp16 = next((r for r in rows if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0), None)
        tg = next((r for r in rows if r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0), None)
        results.append(
            {
                "threads": t,
                "pp16_avg_ts": pp16.get("avg_ts") if pp16 else None,
                "pp16_stddev_ts": pp16.get("stddev_ts") if pp16 else None,
                "tg_avg_ts": tg.get("avg_ts") if tg else None,
                "tg_stddev_ts": tg.get("stddev_ts") if tg else None,
                "repack": rows[0].get("repack") if rows else None,
                "model_size_mib": (rows[0].get("model_size", 0) / (1024.0 * 1024.0)) if rows else None,
                "peak_rss_mib": res["peak_rss_mib"],
            }
        )
    return results


def fmt_num(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def build_markdown_report(data: dict[str, Any]) -> str:
    meta = data["metadata"]
    topo = meta["topology"]
    e2e = data["e2e_results"]
    bench = data["llama_bench_results"]

    lines: list[str] = [
        "# Benchmark Reproducible Q4_0: GAJE Engine vs. `llama.cpp`",
        "",
        f"- **Fecha (UTC):** {meta['timestamp_utc']}",
        f"- **Dispositivo / SO:** `{topo['os']}` (`{topo['arch']}`, núcleos lógicos: `{topo['logical_cores']}`, `Cpus_allowed_list`: `{topo.get('cpus_allowed_list') or 'N/A'}`)",
        f"- **Clusters CPU (`cpufreq` kHz):** `{json.dumps(topo['freq_clusters_khz'])}`",
        f"- **Binario GAJE:** `{meta['gaje_bin']}` (`{meta['gaje_version']}`)",
        f"- **Binario `llama.cpp`:** `{meta['llama_cli_bin']}` (`{meta['llama_cli_version']}`)",
        f"- **Modelo GAJE:** `{meta['gaje_model']}` (**{meta['gaje_size_mib']:.2f} MiB**, `Q4_0` body + `Q8_0` tied embeddings)",
        f"- **Modelo GGUF:** `{meta['gguf_model']}` (**{meta['gguf_size_mib']:.2f} MiB**, `Q4_0`)",
        f"- **Prompt (`--tokens {meta['tokens']}`, `--temp {meta['temp']}`, `--runs {meta['runs']}`):** `\"{meta['prompt']}\"`",
        "",
        "## Comando de Reproducción",
        "",
        "```bash",
        meta["repro_command"],
        "```",
        "",
        "## 1. Comparativa E2E (`gaje-cli chat` vs. `llama-cli -st -ngl 0`)",
        "",
        "> **Nota metodológica:** Se reporta la **mediana de "
        f"{meta['runs']} ejecuciones** por configuración. En GAJE se limpió `RAYON_NUM_THREADS` del entorno para medir tanto la política automática (`auto`: 2 hilos + afinidad a núcleos de rendimiento en Android) como hilos fijos (`--threads`). `llama-cli` se ejecutó en modo no interactivo (`-st -ngl 0`) con su warmup por defecto habilitado y no imprime un campo separado de `load time` en este build (se refleja en `Wall E2E`).",
        "",
        "| Motor | Hilos | Decode Motor (`tok/s`) | Rango (`tok/s`) | Prefill (`tok/s`) | Carga Mmap (`ms`) | Wall E2E (`s`) | Peak RSS (`MiB`) | Respuesta (extracto) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in e2e:
        s = row["summary"]
        rng = (
            f"{s['decode_tps_range'][0]:.1f}–{s['decode_tps_range'][1]:.1f}"
            if s["decode_tps_range"]
            else "—"
        )
        sample = s["sample"].replace("|", "\\|")
        if len(sample) > 72:
            sample = sample[:69] + "..."
        lines.append(
            f"| {row['engine']} | `{row['threads_label']}` | **{fmt_num(s['decode_tps_median'], 1)}** | "
            f"{rng} | {fmt_num(s['prefill_tps_median'], 1)} | {fmt_num(s['load_ms_median'], 2)} | "
            f"{fmt_num(s['wall_s_median'], 2)} | {fmt_num(s['peak_rss_mib_median'], 1)} | {sample} |"
        )

    if bench:
        lines.extend(
            [
                "",
                f"## 2. Referencia Microbenchmark C++ (`llama-bench -p 16 -n {meta['tokens']} -r {meta['runs']} -ngl 0`)",
                "",
                "Medición pura de kernels C++/GGML (`repack=true`) sin sobrecarga de carga CLI ni generación interactiva:",
                "",
                "| Hilos (`-t`) | Prefill `pp16` (`tok/s`) | Decode `tg"
                + str(meta["tokens"])
                + "` (`tok/s`) | Peak RSS (`MiB`) |",
                "|---:|---:|---:|---:|",
            ]
        )
        for b in bench:
            lines.append(
                f"| `{b['threads']}` | {fmt_num(b['pp16_avg_ts'], 2)} | "
                f"**{fmt_num(b['tg_avg_ts'], 2)}** | {fmt_num(b['peak_rss_mib'], 1)} |"
            )

    lines.extend(
        [
            "",
            "## 3. Lectura Honesta de Resultados",
            "",
            "- **Ventaja de `llama.cpp` en throughput bruto de tokens:** Gracias a su *weight repacking* optimizado para caché (`Q4_0_4_8` / `i8mm` / `dotprod`), `llama.cpp` lidera claramente en velocidad pura de decodificación multi-hilo en CPU ARM64.",
            "- **Efecto del default inteligente de GAJE en Android (`big.LITTLE`):** En esta sesión (`Cpus_allowed_list` reportado arriba), la política automática de GAJE (`auto`, 2 hilos fijados a núcleos de rendimiento) evita la degradación severa observada al saturar hilos o caer en núcleos `Little`.",
            "- **Dónde compite GAJE:** Arranque en frío sub-40 ms por `mmap` directo, memoria RSS muy contenida, binario único autónomo en Rust (`gaje-cli`) sin runtime Python e integración nativa de memoria asociativa `.gmem` + servidor HTTP/SSE + MCP.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible Q4_0 benchmark comparing GAJE Engine against llama.cpp."
    )
    parser.add_argument("--gaje-bin", default="target/release/gaje-cli")
    parser.add_argument("--gaje-model", default=detect_default_gaje_model())
    parser.add_argument("--gguf-model", default="models/source/SmolLM2-135M-Instruct-Q4_0.gguf")
    parser.add_argument("--llama-cli", default=shutil.which("llama-cli") or "")
    parser.add_argument("--llama-bench", default=shutil.which("llama-bench") or "")
    parser.add_argument("--threads", default="1,2,4")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--temp", type=float, default=0.2)
    parser.add_argument(
        "--prompt",
        default="At what temperature in Celsius does water boil?",
    )
    parser.add_argument("--output-md", default="")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    gaje_bin_path = (ROOT_DIR / args.gaje_bin) if not Path(args.gaje_bin).is_absolute() else Path(args.gaje_bin)
    gaje_model_path = (ROOT_DIR / args.gaje_model) if not Path(args.gaje_model).is_absolute() else Path(args.gaje_model)
    gguf_model_path = (ROOT_DIR / args.gguf_model) if not Path(args.gguf_model).is_absolute() else Path(args.gguf_model)

    if not gaje_bin_path.exists():
        print(f"ERROR: gaje binary not found: {gaje_bin_path}", file=sys.stderr)
        return 1
    if not gaje_model_path.exists():
        print(f"ERROR: GAJE model not found: {gaje_model_path}", file=sys.stderr)
        return 1
    if not gguf_model_path.exists():
        print(f"ERROR: GGUF model not found: {gguf_model_path}", file=sys.stderr)
        return 1
    if not args.llama_cli:
        print("ERROR: llama-cli not found in PATH and --llama-cli not provided", file=sys.stderr)
        return 1

    thread_counts = [int(t.strip()) for t in args.threads.split(",") if t.strip()]
    topo = read_cpu_topology()

    clean_env = dict(os.environ)
    clean_env.pop("RAYON_NUM_THREADS", None)

    e2e_results: list[dict[str, Any]] = []

    # 1. GAJE automatic smart default + explicit thread counts
    gaje_configs: list[tuple[str, int | None]] = [("auto", None)] + [
        (str(t), t) for t in thread_counts
    ]
    for label, t_val in gaje_configs:
        runs_data: list[dict[str, Any]] = []
        for _ in range(args.runs):
            cmd = [str(gaje_bin_path)]
            if t_val is not None:
                cmd.extend(["--threads", str(t_val)])
            cmd.extend(
                [
                    "chat",
                    "--model",
                    str(gaje_model_path),
                    "--prompt",
                    args.prompt,
                    "--max-tokens",
                    str(args.tokens),
                    "--temperature",
                    str(args.temp),
                ]
            )
            proc_res = run_measured_process(cmd, env=clean_env)
            if proc_res["returncode"] != 0:
                raise RuntimeError(
                    f"gaje-cli failed ({label}, code={proc_res['returncode']}):\n{proc_res['stderr']}"
                )
            parsed = parse_gaje_output(proc_res["stdout"], proc_res["stderr"])
            parsed["wall_s"] = proc_res["wall_s"]
            parsed["peak_rss_mib"] = proc_res["peak_rss_mib"]
            runs_data.append(parsed)

        e2e_results.append(
            {
                "engine": "**GAJE Engine** (`.gaje`)",
                "threads_label": label,
                "runs": runs_data,
                "summary": summarize_runs(runs_data),
            }
        )

    # 2. llama-cli matched thread counts
    for t_val in thread_counts:
        runs_data = []
        for _ in range(args.runs):
            cmd = [
                args.llama_cli,
                "-m",
                str(gguf_model_path),
                "-p",
                args.prompt,
                "-n",
                str(args.tokens),
                "-t",
                str(t_val),
                "--temp",
                str(args.temp),
                "-st",
                "-ngl",
                "0",
                "--color",
                "off",
            ]
            proc_res = run_measured_pty(cmd)
            if proc_res["returncode"] != 0:
                raise RuntimeError(
                    f"llama-cli failed (t={t_val}, code={proc_res['returncode']}):\n{proc_res['stderr']}"
                )
            parsed = parse_llama_cli_output(proc_res["stdout"], proc_res["stderr"], args.prompt)
            parsed["wall_s"] = proc_res["wall_s"]
            parsed["peak_rss_mib"] = proc_res["peak_rss_mib"]
            runs_data.append(parsed)

        e2e_results.append(
            {
                "engine": "`llama.cpp` (`llama-cli`)",
                "threads_label": str(t_val),
                "runs": runs_data,
                "summary": summarize_runs(runs_data),
            }
        )

    # 3. Optional llama-bench reference
    bench_results: list[dict[str, Any]] = []
    if args.llama_bench:
        bench_results = run_llama_bench(
            args.llama_bench,
            str(gguf_model_path),
            thread_counts,
            args.tokens,
            args.runs,
        )

    repro_cmd = (
        f"python3 benchmarks/performance/bench_q4_vs_llamacpp.py "
        f"--gaje-model {args.gaje_model} --gguf-model {args.gguf_model} "
        f"--threads {args.threads} --tokens {args.tokens} --runs {args.runs} --temp {args.temp}"
    )

    payload = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "topology": topo,
            "gaje_bin": args.gaje_bin,
            "gaje_version": get_binary_version([str(gaje_bin_path), "--version"]),
            "llama_cli_bin": args.llama_cli,
            "llama_cli_version": get_binary_version([args.llama_cli, "--version"]),
            "gaje_model": args.gaje_model,
            "gaje_size_mib": gaje_model_path.stat().st_size / (1024.0 * 1024.0),
            "gguf_model": args.gguf_model,
            "gguf_size_mib": gguf_model_path.stat().st_size / (1024.0 * 1024.0),
            "threads": thread_counts,
            "tokens": args.tokens,
            "runs": args.runs,
            "temp": args.temp,
            "prompt": args.prompt,
            "repro_command": repro_cmd,
        },
        "e2e_results": e2e_results,
        "llama_bench_results": bench_results,
    }

    md_text = build_markdown_report(payload)

    if args.output_md:
        out_md = (ROOT_DIR / args.output_md) if not Path(args.output_md).is_absolute() else Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    if args.output_json:
        out_json = (ROOT_DIR / args.output_json) if not Path(args.output_json).is_absolute() else Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
