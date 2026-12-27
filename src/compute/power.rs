use std::collections::BTreeMap;
use std::fs;

/// Representa los tipos de núcleos en una arquitectura ARM big.LITTLE / Cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CpuCluster {
    Little, // Núcleos de eficiencia (Baja frecuencia, bajo consumo)
    Medium, // Núcleos de rendimiento balanceado
    Big,    // Núcleos de máximo rendimiento (Prime cores)
}

/// Configuración resuelta para el pool global de Rayon y afinidad de núcleos.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadPoolConfig {
    pub num_threads: usize,
    pub affinity_cores: Vec<usize>,
    pub reason: &'static str,
}

/// Gestor de Energía y Afinidad de Núcleos.
pub struct PowerManager {
    clusters: BTreeMap<CpuCluster, Vec<usize>>,
}

impl PowerManager {
    /// Construye un `PowerManager` clasificando los núcleos a partir de sus frecuencias máximas `(core_id, freq_khz)`.
    pub fn from_frequencies(freqs_by_core: &[(usize, u64)]) -> Self {
        let mut freqs: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for &(core_id, freq) in freqs_by_core {
            freqs.entry(freq).or_default().push(core_id);
        }

        let mut clusters = BTreeMap::new();
        let unique_freqs: Vec<u64> = freqs.keys().copied().collect();

        match unique_freqs.len() {
            0 => {}
            1 => {
                // Arquitectura uniforme
                if let Some(cores) = freqs.get(&unique_freqs[0]) {
                    clusters.insert(CpuCluster::Big, cores.clone());
                }
            }
            2 => {
                // big.LITTLE clásico (4+4 o similar)
                clusters.insert(
                    CpuCluster::Little,
                    freqs.get(&unique_freqs[0]).unwrap().clone(),
                );
                clusters.insert(
                    CpuCluster::Big,
                    freqs.get(&unique_freqs[1]).unwrap().clone(),
                );
            }
            n => {
                // Tri-cluster o multi-cluster: menor frecuencia = Little, mayor = Big, intermedias = Medium
                clusters.insert(
                    CpuCluster::Little,
                    freqs.get(&unique_freqs[0]).unwrap().clone(),
                );
                let mut medium = Vec::new();
                for &freq in &unique_freqs[1..n - 1] {
                    if let Some(cores) = freqs.get(&freq) {
                        medium.extend(cores.iter().copied());
                    }
                }
                if !medium.is_empty() {
                    clusters.insert(CpuCluster::Medium, medium);
                }
                clusters.insert(
                    CpuCluster::Big,
                    freqs.get(&unique_freqs[n - 1]).unwrap().clone(),
                );
            }
        }

        Self { clusters }
    }

    /// Detecta la arquitectura de núcleos leyendo las frecuencias máximas del sistema.
    pub fn detect() -> Self {
        let max_probe = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(32, 256);

        let mut pairs = Vec::new();
        for i in 0..max_probe {
            let path = format!("/sys/devices/system/cpu/cpu{}/cpufreq/cpuinfo_max_freq", i);
            if let Ok(content) = fs::read_to_string(path) {
                if let Ok(freq) = content.trim().parse::<u64>() {
                    pairs.push((i, freq));
                }
            }
        }

        Self::from_frequencies(&pairs)
    }

    /// Indica si la topología detectada es heterogénea (`big.LITTLE` / tri-cluster).
    pub fn is_heterogeneous(&self) -> bool {
        self.clusters.contains_key(&CpuCluster::Little)
    }

    /// Retorna los núcleos de alto rendimiento (`Big` primero, luego `Medium`), excluyendo `Little`.
    pub fn performance_cores(&self) -> Vec<usize> {
        let mut cores = Vec::new();
        if let Some(big) = self.clusters.get(&CpuCluster::Big) {
            cores.extend(big.iter().copied());
        }
        if let Some(medium) = self.clusters.get(&CpuCluster::Medium) {
            cores.extend(medium.iter().copied());
        }
        cores
    }

    /// Fija la afinidad del hilo actual a un conjunto explícito de núcleos lógicos.
    pub fn set_thread_affinity_cores(cores: &[usize]) -> Result<(), String> {
        #[cfg(all(any(target_os = "android", target_os = "linux"), feature = "native"))]
        {
            if cores.is_empty() {
                return Ok(());
            }
            unsafe {
                let mut cpuset: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut cpuset);
                let mut added = 0usize;
                #[allow(clippy::unnecessary_cast)]
                let cpu_set_size = libc::CPU_SETSIZE as usize;
                for &core in cores {
                    if core < cpu_set_size {
                        libc::CPU_SET(core, &mut cpuset);
                        added += 1;
                    }
                }
                if added == 0 {
                    return Ok(());
                }

                let result =
                    libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &cpuset);
                if result == 0 {
                    Ok(())
                } else {
                    Err(format!(
                        "Error en sched_setaffinity: {}",
                        std::io::Error::last_os_error()
                    ))
                }
            }
        }
        #[cfg(not(all(any(target_os = "android", target_os = "linux"), feature = "native")))]
        {
            let _ = cores;
            Ok(()) // No-op en sistemas no compatibles (macOS, Windows, wasm32, etc.)
        }
    }

    /// Asigna el hilo actual a un cluster específico.
    pub fn set_thread_affinity(&self, cluster: CpuCluster) -> Result<(), String> {
        if let Some(cores) = self.clusters.get(&cluster) {
            Self::set_thread_affinity_cores(cores)
        } else {
            Err("Cluster no disponible".to_string())
        }
    }

    /// Resuelve la política óptima de hilos y afinidad según overrides de CLI/entorno y topología.
    pub fn resolve_thread_config(
        &self,
        cli_threads: Option<usize>,
        env_rayon_threads: Option<usize>,
        logical_cores: usize,
        is_android: bool,
        is_aarch64: bool,
    ) -> ThreadPoolConfig {
        let perf = self.performance_cores();

        if let Some(n) = cli_threads.filter(|&n| n > 0) {
            let affinity_cores =
                if (is_android || is_aarch64) && self.is_heterogeneous() && n <= perf.len() {
                    perf
                } else {
                    Vec::new()
                };
            return ThreadPoolConfig {
                num_threads: n,
                affinity_cores,
                reason: "cli (--threads)",
            };
        }

        if let Some(n) = env_rayon_threads.filter(|&n| n > 0) {
            return ThreadPoolConfig {
                num_threads: n,
                affinity_cores: Vec::new(),
                reason: "env (RAYON_NUM_THREADS)",
            };
        }

        if is_android {
            let num_threads = if !perf.is_empty() {
                perf.len().clamp(1, 2)
            } else {
                logical_cores.clamp(1, 2)
            };
            let affinity_cores = if self.is_heterogeneous() && num_threads <= perf.len() {
                perf
            } else {
                Vec::new()
            };
            let reason = if self.is_heterogeneous() {
                "auto (android big.LITTLE)"
            } else {
                "auto (android fallback)"
            };
            return ThreadPoolConfig {
                num_threads,
                affinity_cores,
                reason,
            };
        }

        if is_aarch64 && self.is_heterogeneous() {
            let num_threads = perf.len().clamp(1, 4);
            let affinity_cores = if num_threads <= perf.len() {
                perf
            } else {
                Vec::new()
            };
            return ThreadPoolConfig {
                num_threads,
                affinity_cores,
                reason: "auto (aarch64 heterogeneous)",
            };
        }

        ThreadPoolConfig {
            num_threads: logical_cores.max(1),
            affinity_cores: Vec::new(),
            reason: "auto (logical cores)",
        }
    }

    /// Retorna una descripción concisa en una línea de la topología detectada.
    pub fn topology_label(&self) -> String {
        if self.clusters.is_empty() {
            return "No disponible".to_string();
        }
        if !self.is_heterogeneous() {
            return "Uniforme".to_string();
        }

        let mut parts = Vec::new();
        for cluster in [CpuCluster::Big, CpuCluster::Medium, CpuCluster::Little] {
            if let Some(cores) = self.clusters.get(&cluster) {
                parts.push(format!("{:?}: {:?}", cluster, cores));
            }
        }
        format!("Heterogénea ({})", parts.join(", "))
    }

    /// Retorna un resumen de los clusters detectados.
    pub fn summary(&self) -> String {
        let mut s = String::from("Clusters detectados:\n");
        for (cluster, cores) in &self.clusters {
            s.push_str(&format!("  {:?}: Cores {:?}\n", cluster, cores));
        }
        s
    }

    /// Lectura best-effort de zonas térmicas del kernel (`/sys/class/thermal/thermal_zone*/temp`)
    /// para detectar riesgo de *thermal throttling* en dispositivos Android/Linux.
    pub fn read_thermal_status() -> Option<ThermalStatus> {
        let mut max_temp_c = f32::NEG_INFINITY;
        let mut hottest_zone = String::new();
        let mut zones_read = 0usize;

        for idx in 0..64 {
            let temp_path = format!("/sys/class/thermal/thermal_zone{}/temp", idx);
            let Ok(raw) = fs::read_to_string(&temp_path) else {
                continue;
            };
            let Ok(val) = raw.trim().parse::<f32>() else {
                continue;
            };
            let temp_c = if val.abs() > 200.0 { val / 1000.0 } else { val };
            if !(5.0..=130.0).contains(&temp_c) {
                continue;
            }
            zones_read += 1;
            if temp_c > max_temp_c {
                max_temp_c = temp_c;
                let type_path = format!("/sys/class/thermal/thermal_zone{}/type", idx);
                hottest_zone = fs::read_to_string(&type_path)
                    .map(|s| s.trim().to_string())
                    .unwrap_or_else(|_| format!("thermal_zone{}", idx));
            }
        }

        if zones_read == 0 {
            return None;
        }
        Some(ThermalStatus {
            max_temp_c,
            hottest_zone,
            zones_read,
            throttling_risk: max_temp_c >= 75.0,
        })
    }
}

/// Telemetría térmica best-effort para dispositivos móviles y edge.
#[derive(Debug, Clone)]
pub struct ThermalStatus {
    pub max_temp_c: f32,
    pub hottest_zone: String,
    pub zones_read: usize,
    pub throttling_risk: bool,
}

/// Abstracción de ranura de sesión KV para futura paginación / multi-sesión en `gaje-cli serve`.
#[derive(Debug, Clone)]
pub struct InferenceSlot {
    pub slot_id: usize,
    pub session_key: String,
    pub cached_tokens: Vec<usize>,
    pub active: bool,
}

impl InferenceSlot {
    pub fn new(slot_id: usize, session_key: impl Into<String>) -> Self {
        Self {
            slot_id,
            session_key: session_key.into(),
            cached_tokens: Vec::new(),
            active: false,
        }
    }

    pub fn longest_common_prefix(&self, tokens: &[usize]) -> usize {
        self.cached_tokens
            .iter()
            .zip(tokens.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }
}

/// Configura el pool global de Rayon de forma silenciosa usando la política inteligente de hilos.
pub fn configure_rayon_pool(cli_threads: Option<usize>) -> ThreadPoolConfig {
    let pm = PowerManager::detect();
    let env_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let cfg = pm.resolve_thread_config(
        cli_threads,
        env_threads,
        logical_cores,
        cfg!(target_os = "android"),
        cfg!(target_arch = "aarch64"),
    );

    if !cfg.affinity_cores.is_empty() {
        let _ = PowerManager::set_thread_affinity_cores(&cfg.affinity_cores);
    }

    let mut builder = rayon::ThreadPoolBuilder::new().num_threads(cfg.num_threads);
    if !cfg.affinity_cores.is_empty() {
        let worker_cores = cfg.affinity_cores.clone();
        builder = builder.start_handler(move |_| {
            let _ = PowerManager::set_thread_affinity_cores(&worker_cores);
        });
    }
    let _ = builder.build_global();

    cfg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_frequencies_no_panic_and_android_fallback() {
        let pm = PowerManager::from_frequencies(&[]);
        assert!(!pm.is_heterogeneous());
        assert!(pm.performance_cores().is_empty());
        assert_eq!(pm.topology_label(), "No disponible");

        let cfg = pm.resolve_thread_config(None, None, 8, true, true);
        assert_eq!(cfg.num_threads, 2);
        assert!(cfg.affinity_cores.is_empty());
        assert_eq!(cfg.reason, "auto (android fallback)");
    }

    #[test]
    fn test_pixel9_tricluster_android_default() {
        let freqs = [
            (0, 1_950_000),
            (1, 1_950_000),
            (2, 1_950_000),
            (3, 1_950_000),
            (4, 2_600_000),
            (5, 2_600_000),
            (6, 2_600_000),
            (7, 3_105_000),
        ];
        let pm = PowerManager::from_frequencies(&freqs);
        assert!(pm.is_heterogeneous());
        assert_eq!(pm.performance_cores(), vec![7, 4, 5, 6]);
        assert_eq!(
            pm.topology_label(),
            "Heterogénea (Big: [7], Medium: [4, 5, 6], Little: [0, 1, 2, 3])"
        );

        let cfg = pm.resolve_thread_config(None, None, 8, true, true);
        assert_eq!(cfg.num_threads, 2);
        assert_eq!(cfg.affinity_cores, vec![7, 4, 5, 6]);
        assert_eq!(cfg.reason, "auto (android big.LITTLE)");
    }

    #[test]
    fn test_aarch64_non_android_big_little() {
        let freqs = [
            (0, 1_800_000),
            (1, 1_800_000),
            (2, 1_800_000),
            (3, 1_800_000),
            (4, 2_400_000),
            (5, 2_400_000),
            (6, 2_400_000),
            (7, 2_400_000),
        ];
        let pm = PowerManager::from_frequencies(&freqs);
        let cfg = pm.resolve_thread_config(None, None, 8, false, true);
        assert_eq!(cfg.num_threads, 4);
        assert_eq!(cfg.affinity_cores, vec![4, 5, 6, 7]);
        assert_eq!(cfg.reason, "auto (aarch64 heterogeneous)");
    }

    #[test]
    fn test_homogeneous_x86_64() {
        let freqs: Vec<(usize, u64)> = (0..16).map(|i| (i, 4_500_000)).collect();
        let pm = PowerManager::from_frequencies(&freqs);
        assert!(!pm.is_heterogeneous());
        assert_eq!(pm.topology_label(), "Uniforme");

        let cfg = pm.resolve_thread_config(None, None, 16, false, false);
        assert_eq!(cfg.num_threads, 16);
        assert!(cfg.affinity_cores.is_empty());
        assert_eq!(cfg.reason, "auto (logical cores)");
    }

    #[test]
    fn test_precedence_cli_and_env_and_zero_ignored() {
        let freqs = [
            (0, 1_950_000),
            (1, 1_950_000),
            (2, 1_950_000),
            (3, 1_950_000),
            (4, 2_600_000),
            (5, 2_600_000),
            (6, 2_600_000),
            (7, 3_105_000),
        ];
        let pm = PowerManager::from_frequencies(&freqs);

        // CLI overrides env and auto
        let cfg_cli = pm.resolve_thread_config(Some(3), Some(6), 8, true, true);
        assert_eq!(cfg_cli.num_threads, 3);
        assert_eq!(cfg_cli.affinity_cores, vec![7, 4, 5, 6]);
        assert_eq!(cfg_cli.reason, "cli (--threads)");

        // Env overrides auto without forcing affinity
        let cfg_env = pm.resolve_thread_config(None, Some(4), 8, true, true);
        assert_eq!(cfg_env.num_threads, 4);
        assert!(cfg_env.affinity_cores.is_empty());
        assert_eq!(cfg_env.reason, "env (RAYON_NUM_THREADS)");

        // Zero in CLI is ignored and falls back to auto
        let cfg_zero = pm.resolve_thread_config(Some(0), None, 8, true, true);
        assert_eq!(cfg_zero.num_threads, 2);
        assert_eq!(cfg_zero.reason, "auto (android big.LITTLE)");
    }
}
