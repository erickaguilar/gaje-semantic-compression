//! # Scalar Diagonal Preconditioner & Penalty Helpers (`experimental`)
//!
//! Provides lightweight scalar helper functions used by experimental training and sampling
//! prototypes (`--features experimental`):
//! * Diagonal preconditioned gradient scaling (`lr / ((fisher + 1e-6) * scale) * grad`).
//! * Quadratic-minus-linear scalar objective (`0.5 * m * v^2 - r`).
//! * Monotonic logarithmic score shaping (`1.5 * ln(1 + x)`).
//!
//! Note: Struct and function names (`LagrangianEngine`, `geodesic_acceleration`,
//! `christoffel_connection`) are preserved for API compatibility with existing experimental tests.

#[derive(Clone, Debug)]
pub struct LagrangianEngine {
    /// Base scaling denominator for standard quantized parameters.
    pub mass_base: f32,
    /// Additional damping multiplier applied when `is_anchor == true` (default `8.0`).
    pub gamma: f32,
}

impl LagrangianEngine {
    pub fn new(mass_base: f32) -> Self {
        Self {
            mass_base,
            gamma: 8.0,
        }
    }

    pub fn with_gamma(mut self, gamma: f32) -> Self {
        self.gamma = gamma;
        self
    }

    /// Evaluates the scalar quadratic-minus-linear score `0.5 * m * velocity^2 - resistance`,
    /// where `m = mass_base * gamma` if `is_anchor` else `mass_base`.
    pub fn calculate_lagrangian(&self, velocity: f32, resistance: f32, is_anchor: bool) -> f32 {
        let m = if is_anchor {
            self.mass_base * self.gamma
        } else {
            self.mass_base
        };
        let kinetic = 0.5 * m * velocity.powi(2);
        let potential = resistance;
        kinetic - potential
    }

    /// Computes a diagonally preconditioned scalar update step:
    /// `step = (lr / ((fisher_val + 1e-6) * scale)) * grad`, where `scale = gamma` for anchor
    /// parameters and `1.0` otherwise.
    pub fn calculate_step(&self, grad: f32, fisher_val: f32, is_anchor: bool, lr: f32) -> f32 {
        let m_conformal = if is_anchor { self.gamma } else { 1.0 };
        let metric = (fisher_val + 1e-6) * m_conformal;
        (lr / metric) * grad
    }

    /// Scales a scalar update/force by `1 / m`, where `m = mass_base * gamma` for anchors
    /// and `mass_base` otherwise.
    pub fn geodesic_acceleration(&self, force: f32, is_anchor: bool) -> f32 {
        let m = if is_anchor {
            self.mass_base * self.gamma
        } else {
            self.mass_base
        };
        force / m
    }

    /// Monotonic logarithmic penalty transform: returns `0.0` for `x <= 1e-6`, otherwise
    /// `1.5 * ln(1 + x)`. Used by [`crate::compute::sintergic::SintergicSampler`] to shape
    /// temperature-scaled logit gaps.
    pub fn calculate_timing_delay(&self, potential_energy: f32) -> f32 {
        if potential_energy <= 1e-6 {
            0.0
        } else {
            potential_energy.ln_1p() * 1.5
        }
    }
}

/// Evaluates the scalar sinusoidal modulation `phase.sin() * curvature`.
pub fn christoffel_connection(phase: f32, curvature: f32) -> f32 {
    phase.sin() * curvature
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_png_update_step() {
        let engine = LagrangianEngine::new(1.0);
        let grad = 0.5;
        let fisher_val = 0.1;
        let lr = 0.01;

        // Genomic (2-bit) step
        let step_genomic = engine.calculate_step(grad, fisher_val, false, lr);

        // Anchor (F16) step (should be 8x smaller due to gamma=8.0)
        let step_anchor = engine.calculate_step(grad, fisher_val, true, lr);

        assert!(step_genomic > step_anchor);
        assert!((step_genomic / step_anchor - 8.0).abs() < 1e-5);
    }

    #[test]
    fn test_geodesic_acceleration() {
        let engine = LagrangianEngine::new(2.0).with_gamma(10.0);
        let force = 10.0;

        // Genomic: a = F / m = 10 / 2 = 5
        let accel_genomic = engine.geodesic_acceleration(force, false);
        assert_eq!(accel_genomic, 5.0);

        // Anchor: a = F / (m * gamma) = 10 / (2 * 10) = 0.5
        let accel_anchor = engine.geodesic_acceleration(force, true);
        assert_eq!(accel_anchor, 0.5);
    }
}
