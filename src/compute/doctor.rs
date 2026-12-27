//! 🩺 Módulo de Diagnóstico de Hardware y Entorno (gaje-cli doctor)

use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DoctorReport {
    pub cpu_cores: usize,
    pub rayon_threads: usize,
    pub recommended_threads: usize,
    pub cpu_topology: String,
    pub simd_avx2: bool,
    pub simd_avx512f: bool,
    pub simd_avx512vnni: bool,
    pub simd_fma: bool,
    pub simd_sse41: bool,
    pub simd_neon: bool,
    pub simd_dotprod: bool,
    pub simd_i8mm: bool,
    pub thermal: Option<crate::compute::power::ThermalStatus>,
    pub gpu_backend: String,
    pub mmap_speed_gb_s: f64,
    pub os_info: String,
    pub is_optimal: bool,
}

pub fn run_doctor() -> DoctorReport {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let rayon_threads = rayon::current_num_threads();
    let pm = crate::compute::power::PowerManager::detect();
    let cpu_topology = pm.topology_label();
    let recommended_threads = pm
        .resolve_thread_config(
            None,
            None,
            cpu_cores,
            cfg!(target_os = "android"),
            cfg!(target_arch = "aarch64"),
        )
        .num_threads;

    #[cfg(target_arch = "x86_64")]
    let (
        simd_avx2,
        simd_avx512f,
        simd_avx512vnni,
        simd_fma,
        simd_sse41,
        simd_neon,
        simd_dotprod,
        simd_i8mm,
    ) = (
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("avx512f"),
        is_x86_feature_detected!("avx512vnni"),
        is_x86_feature_detected!("fma"),
        is_x86_feature_detected!("sse4.1"),
        false,
        false,
        false,
    );

    #[cfg(target_arch = "aarch64")]
    let (
        simd_avx2,
        simd_avx512f,
        simd_avx512vnni,
        simd_fma,
        simd_sse41,
        simd_neon,
        simd_dotprod,
        simd_i8mm,
    ) = (
        false,
        false,
        false,
        false,
        false,
        true, // NEON siempre activo en aarch64
        std::arch::is_aarch64_feature_detected!("dotprod"),
        std::arch::is_aarch64_feature_detected!("i8mm"),
    );

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (
        simd_avx2,
        simd_avx512f,
        simd_avx512vnni,
        simd_fma,
        simd_sse41,
        simd_neon,
        simd_dotprod,
        simd_i8mm,
    ) = (false, false, false, false, false, false, false, false);

    let thermal = crate::compute::power::PowerManager::read_thermal_status();

    // Detección de GPU
    let gpu_backend = {
        #[cfg(feature = "gpu")]
        {
            if let Some(ref ctx) = *crate::compute::gpu::context::GLOBAL_GPU_CONTEXT {
                format!("{} ({})", ctx.info.device_name, ctx.info.backend)
            } else {
                "WGPU / Vulkan (Sin adaptador detectado)".to_string()
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            "Modo CPU Soberano (SIMD AVX2/NEON)".to_string()
        }
    };

    // Benchmark sintético de ancho de banda de memoria
    let mmap_speed_gb_s = {
        let size_bytes = 64 * 1024 * 1024; // 64 MB
        let buffer = vec![0x5Au8; size_bytes];
        let t0 = Instant::now();
        let mut sum: u64 = 0;
        for chunk in buffer.chunks_exact(8) {
            sum = sum.wrapping_add(u64::from_ne_bytes(chunk.try_into().unwrap()));
        }
        std::hint::black_box(sum);
        let elapsed = t0.elapsed().as_secs_f64();
        if elapsed > 0.0 {
            (size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / elapsed
        } else {
            0.0
        }
    };

    let os_info = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let is_optimal = (simd_avx2 && simd_fma) || simd_neon || simd_avx512f;

    DoctorReport {
        cpu_cores,
        rayon_threads,
        recommended_threads,
        cpu_topology,
        simd_avx2,
        simd_avx512f,
        simd_avx512vnni,
        simd_fma,
        simd_sse41,
        simd_neon,
        simd_dotprod,
        simd_i8mm,
        thermal,
        gpu_backend,
        mmap_speed_gb_s,
        os_info,
        is_optimal,
    }
}

pub fn print_doctor_report(report: &DoctorReport) {
    println!("\n🧬 ========================================================");
    println!("🩺 GAJE HELIX — Diagnóstico de Entorno y Hardware (Doctor)");
    println!("========================================================\n");

    println!("💻 Sistema Operativo: {}", report.os_info);
    println!(
        "⚙️  Núcleos de CPU Disponibles: {} hilos lógicos",
        report.cpu_cores
    );
    println!("🧩 Topología CPU:             {}", report.cpu_topology);
    println!(
        "🧵 Hilos de Inferencia:       {} activos (Rayon) / {} recomendados\n",
        report.rayon_threads, report.recommended_threads
    );

    println!("⚡ Conjunto de Instrucciones SIMD:");
    println!(
        "   • AVX2 (256-bit):       {}",
        if report.simd_avx2 {
            "🟢 Soportado (Óptimo)"
        } else {
            "🔴 No detectado"
        }
    );
    println!(
        "   • FMA (Fused Multiply): {}",
        if report.simd_fma {
            "🟢 Soportado (Aceleración gemv)"
        } else {
            "🔴 No detectado"
        }
    );
    println!(
        "   • AVX-512F (512-bit):   {}",
        if report.simd_avx512f {
            "🟢 Soportado (Ultra)"
        } else {
            "⚪ No disponible (No requerido)"
        }
    );
    println!(
        "   • SSE 4.1:              {}",
        if report.simd_sse41 {
            "🟢 Soportado"
        } else {
            "🔴 No detectado"
        }
    );
    println!(
        "   • ARM NEON:             {}",
        if report.simd_neon {
            "🟢 Soportado"
        } else {
            "⚪ N/A (x86_64)"
        }
    );
    println!(
        "   • ARM dotprod (SDOT):   {}",
        if report.simd_dotprod {
            "🟢 Soportado (Multi-fila Q4_0/Q8_0/I2_S)"
        } else {
            "⚪ No disponible"
        }
    );
    println!(
        "   • ARM i8mm (SMMLA):     {}",
        if report.simd_i8mm {
            "🟢 Soportado (ARMv8.6-A Matrix Multiply)"
        } else {
            "⚪ No disponible"
        }
    );
    println!(
        "   • AVX-512 VNNI:         {}",
        if report.simd_avx512vnni {
            "🟢 Soportado"
        } else {
            "⚪ No disponible"
        }
    );

    if let Some(ref th) = report.thermal {
        println!("\n🌡️  Telemetría Térmica:");
        println!(
            "   • Máxima Detectada:     {:.1} °C ({}, {} zonas) — {}",
            th.max_temp_c,
            th.hottest_zone,
            th.zones_read,
            if th.throttling_risk {
                "🟡 Riesgo de thermal throttling"
            } else {
                "🟢 Normal"
            }
        );
    }

    println!("\n🎮 Aceleración por Hardware:");
    println!("   • Backend GPU:          {}", report.gpu_backend);

    println!("\n🧠 Ancho de Banda de Memoria Zero-Copy:");
    println!(
        "   • Rendimiento Medido:   {:.2} GB/s",
        report.mmap_speed_gb_s
    );

    println!("\n--------------------------------------------------------");
    if report.is_optimal {
        println!("🏆 ESTADO: 🟢 ÓPTIMO — El sistema está certificado para inferencia genómica de alta velocidad.");
    } else {
        println!("⚠️ ESTADO: 🟡 COMPATIBLE — Inferencia funcional en modo escalar estándar.");
    }
    println!("========================================================\n");
}
