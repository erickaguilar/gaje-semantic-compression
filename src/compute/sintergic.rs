#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::compute::lagrangian::LagrangianEngine;
use rand::Rng;
use std::cmp::Ordering;

/// Experimental temperature-scaled log-logit filter and sampler (`--features experimental`).
///
/// Transforms input logits into shifted non-negative scores `potential = (max_logit - logit) / T`,
/// maps each score through `LagrangianEngine::calculate_timing_delay` (`1.5 * ln(1 + potential)`),
/// retains candidates within `min_delay + sintergy_threshold * k_wta_factor`, and samples from the
/// surviving candidates proportionally to `exp(-potential)`.
#[cfg_attr(feature = "python", pyclass)]
#[derive(Clone)]
pub struct SintergicSampler {
    pub engine: LagrangianEngine,
    pub sintergy_threshold: f32, // Cutoff bandwidth in transformed log-score units
    pub last_phase: f32,
    pub last_velocity: f32,
}

impl SintergicSampler {
    pub fn new_core(mass: f32, sintergy_threshold: f32) -> Self {
        Self {
            engine: LagrangianEngine::new(mass),
            sintergy_threshold,
            last_phase: 0.0,
            last_velocity: 1.0,
        }
    }

    /// Filters candidate tokens using a logarithmic margin threshold around the maximum logit
    /// and performs softmax-weighted sampling over the retained subset.
    pub fn sample_sintergic_core(
        &mut self,
        logits: Vec<f32>,
        temperature: f32,
        k_wta_factor: f32,
    ) -> Result<usize, String> {
        if logits.is_empty() {
            return Ok(0);
        }

        let n_tokens = logits.len();

        // 1. Compute temperature-scaled logit gaps and logarithmic penalty scores.
        let mut temporal_arrivals = Vec::with_capacity(n_tokens);
        let max_logit = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

        for (i, &energy) in logits.iter().enumerate() {
            // Non-negative scaled gap from the peak logit: (max_logit - logit_i) / T
            let potential = (max_logit - energy) / temperature.max(1e-6);

            // Monotonic log-penalty score: 1.5 * ln(1 + potential)
            let latency = self.engine.calculate_timing_delay(potential);

            // Unnormalized softmax weight: exp(-potential)
            let resonance = (-potential).exp();

            temporal_arrivals.push((i, latency, resonance));
        }

        // 2. Sort ascending by penalty score (highest logits first) and apply threshold pruning.
        temporal_arrivals.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

        let min_latency = temporal_arrivals[0].1;
        let survival_threshold = min_latency + (self.sintergy_threshold * k_wta_factor);

        let mut survivors = Vec::new();
        for &candidate in &temporal_arrivals {
            if candidate.1 <= survival_threshold {
                survivors.push(candidate);
            } else {
                break;
            }
        }

        // 3. Categorical draw over surviving candidates weighted by exp(-potential).
        if survivors.is_empty() {
            return Ok(temporal_arrivals[0].0);
        }

        let mut rng = rand::thread_rng();
        let sum_resonance: f32 = survivors.iter().map(|(_, _, r)| r).sum();
        let r_val: f32 = rng.gen::<f32>() * sum_resonance;

        let mut current_sum = 0.0;
        for &(id, latency, resonance) in &survivors {
            current_sum += resonance;
            if r_val <= current_sum {
                self.last_velocity = 1.0 - latency;
                self.last_phase = (id % 16) as f32;
                return Ok(id);
            }
        }

        Ok(survivors[0].0)
    }

    pub fn reset(&mut self) {
        self.last_phase = 0.0;
        self.last_velocity = 1.0;
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl SintergicSampler {
    #[new]
    #[pyo3(signature = (mass=1.0, sintergy_threshold=0.1))]
    pub fn py_new(mass: f32, sintergy_threshold: f32) -> Self {
        Self::new_core(mass, sintergy_threshold)
    }

    pub fn sample(
        &mut self,
        logits: Vec<f32>,
        temperature: f32,
        k_wta_factor: f32,
    ) -> PyResult<usize> {
        self.sample_sintergic_core(logits, temperature, k_wta_factor)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    pub fn reset_py(&mut self) {
        self.reset();
    }
}

/// Compatibility wrapper around [`SintergicSampler`] mapping `top_p` to `k_wta_factor = (1 - top_p) * 2`.
#[cfg_attr(feature = "python", pyclass)]
#[derive(Clone)]
pub struct ToroidalSampler {
    pub sintergic: SintergicSampler,
    pub curvature: f32,
}

impl ToroidalSampler {
    pub fn new_core(mass: f32, curvature: f32) -> Self {
        Self {
            sintergic: SintergicSampler::new_core(mass, 0.1),
            curvature,
        }
    }

    pub fn sample_core(
        &mut self,
        logits: Vec<f32>,
        temperature: f32,
        top_p: f32,
    ) -> Result<usize, String> {
        // Mapeamos top_p a k_wta_factor de forma heurística para el puente transductor
        let k_wta_factor = (1.0 - top_p) * 2.0;
        self.sintergic
            .sample_sintergic_core(logits, temperature, k_wta_factor)
    }

    pub fn reset(&mut self) {
        self.sintergic.reset();
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl ToroidalSampler {
    #[new]
    #[pyo3(signature = (mass=1.0, curvature=0.1))]
    pub fn py_new(mass: f32, curvature: f32) -> Self {
        Self::new_core(mass, curvature)
    }

    pub fn sample(&mut self, logits: Vec<f32>, temperature: f32, top_p: f32) -> PyResult<usize> {
        self.sample_core(logits, temperature, top_p)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    pub fn reset_py(&mut self) {
        self.reset();
    }
}

pub use crate::compute::sampling::sample_min_p;
