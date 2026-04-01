//! Riemannian Langevin dynamics for memory lifecycle evolution.
//!
//! Python source: math/langevin.py
//!
//! LangevinDynamics struct -> class LangevinDynamics (math/langevin.py)
//!
//! Evolves memory positions in a Poincare ball via access-aware potential.
//! Zone classification determines lifecycle state:
//!   ACTIVE (r < 0.3) -> WARM (r < 0.6) -> COLD (r < 0.85) -> ARCHIVED
//!
//! Key methods:
//!   step()             -> step() - one Langevin step with noise
//!   potential_gradient() -> potential_gradient() - access-driven potential
//!   project_to_ball()  -> project_to_ball() - ensure position stays in unit ball
//!   classify_zone()    -> classify_zone() - map radius to lifecycle state
//!   lifecycle_weight() -> lifecycle_weight() - conformal factor for importance
//!
//! Constants RADIUS_ACTIVE/WARM/COLD match Python's zone boundaries.
//! ALPHA/BETA/GAMMA/DELTA are potential gradient coefficients.

use crate::models::MemoryLifecycle;
use rand_distr::{Distribution, StandardNormal};

// ---------------------------------------------------------------------------
// Lifecycle zone boundaries (radius thresholds on the unit ball)
// ---------------------------------------------------------------------------

const RADIUS_ACTIVE: f64 = 0.3;  // [0, 0.3)    -> ACTIVE
const RADIUS_WARM: f64 = 0.55;   // [0.3, 0.55) -> WARM
const RADIUS_COLD: f64 = 0.8;    // [0.55, 0.8) -> COLD
                                   // [0.8, 1.0)  -> ARCHIVED

// Potential coefficients (defaults)
const ALPHA: f64 = 3.0;   // Base confinement
const BETA: f64 = 0.8;    // Access STRENGTHENS confinement
const GAMMA: f64 = 0.005; // Age WEAKENS confinement
const DELTA: f64 = 0.5;   // Importance STRENGTHENS confinement

// Safety
const MAX_NORM: f64 = 0.99; // Clamp radius < 1 (open ball)
const EPS: f64 = 1e-8;

/// Number of burn-in steps for backfill (Strategy C).
/// Python source: core/maintenance.py -> _BACKFILL_BURN_IN_STEPS
pub const BACKFILL_BURN_IN_STEPS: usize = 50;

/// Default Langevin dimension.
/// Python source: core/maintenance.py -> _LANGEVIN_DIM
pub const LANGEVIN_DIM: usize = 8;

// ---------------------------------------------------------------------------
// LangevinDynamics
// ---------------------------------------------------------------------------

/// Riemannian Langevin dynamics with persistence for memory lifecycle.
///
/// Positions live on the open unit ball B^d. The potential function
/// encodes access frequency, age, and importance as competing forces.
/// The lifecycle state (ACTIVE / WARM / COLD / ARCHIVED) is determined
/// purely by radial position.
pub struct LangevinDynamics {
    pub dt: f64,
    pub temperature: f64,
    pub dim: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
}

impl LangevinDynamics {
    /// Create a new Langevin dynamics integrator.
    pub fn new(dt: f64, temperature: f64, dim: usize) -> Self {
        assert!(dt > 0.0, "dt must be positive");
        assert!(temperature > 0.0, "temperature must be positive");

        Self {
            dt,
            temperature,
            dim,
            alpha: ALPHA,
            beta: BETA,
            gamma: GAMMA,
            delta: DELTA,
        }
    }

    /// Create with default parameters (dt=0.01, temperature=1.0, dim=8).
    pub fn default_params() -> Self {
        Self::new(0.01, 1.0, 8)
    }

    /// One Euler-Maruyama step of the Langevin SDE on the Poincare ball.
    ///
    /// Computes the gradient of the potential at the current position,
    /// applies drift + stochastic diffusion, and updates position in-place.
    /// The caller is responsible for persisting the returned position.
    pub fn step(
        &self,
        position: &mut [f64],
        access_count: i32,
        age_days: f64,
        importance: f64,
    ) {
        // Resize if needed (pad with zeros or truncate)
        // In practice, caller should provide correct dim. We handle gracefully.
        assert_eq!(position.len(), self.dim, "position dimension mismatch");

        // Gradient of potential
        let grad = self.potential_gradient(position, access_count, age_days, importance);

        // Conformal factor on Poincare ball: lambda = 2 / (1 - ||x||^2)
        let norm_sq = dot(position, position).min(MAX_NORM * MAX_NORM);
        let lam = 2.0 / (1.0 - norm_sq + EPS);
        let lam_inv = 1.0 / lam;

        // Drift: -lambda^{-2} * grad_U * dt
        let lam_inv_sq = lam_inv * lam_inv;

        // Curvature correction: 0.5 * T * (d-2) * lambda^{-1} * xi * dt
        let correction_scale = 0.5 * self.temperature * (self.dim as f64 - 2.0) * lam_inv * self.dt;

        // Diffusion: sqrt(2T * dt) * lambda^{-1} * noise
        let diffusion_scale = (2.0 * self.temperature * self.dt).sqrt() * lam_inv;
        let mut rng = rand::rng();

        for i in 0..self.dim {
            let drift = -lam_inv_sq * grad[i] * self.dt;
            let correction = correction_scale * position[i];
            let noise: f64 = StandardNormal.sample(&mut rng);
            let diffusion = diffusion_scale * noise;

            position[i] += drift + correction + diffusion;
        }

        // Project back into the open ball
        project_to_ball(position);
    }

    /// Classify lifecycle state by radius.
    ///
    /// [0, 0.3) = Active, [0.3, 0.55) = Warm, [0.55, 0.8) = Cold, [0.8, 1.0) = Archived
    pub fn classify_lifecycle(position: &[f64]) -> MemoryLifecycle {
        let radius = norm(position).min(MAX_NORM);

        if radius < RADIUS_ACTIVE {
            MemoryLifecycle::Active
        } else if radius < RADIUS_WARM {
            MemoryLifecycle::Warm
        } else if radius < RADIUS_COLD {
            MemoryLifecycle::Cold
        } else {
            MemoryLifecycle::Archived
        }
    }

    /// Lifecycle weight in [0.0, 1.0] based on radius.
    ///
    /// Weight decreases linearly from 1.0 at origin to 0.0 at boundary.
    pub fn lifecycle_weight(position: &[f64]) -> f64 {
        let radius = norm(position).min(MAX_NORM);
        // Linear: radius 0 -> weight 1.0, radius MAX_NORM -> weight 0.0
        let weight = 1.0 - radius / MAX_NORM;
        weight.clamp(0.0, 1.0)
    }

    /// Initialize a Langevin position near the origin for a new fact (Strategy A).
    ///
    /// Python source: core/store_pipeline.py -> _init_langevin_position()
    ///
    /// Small random perturbation ensures each fact gets a unique position
    /// while staying deep in the ACTIVE zone (radius < 0.3).
    pub fn init_langevin_position(dim: usize) -> Vec<f64> {
        const INIT_LANGEVIN_RADIUS: f64 = 0.05;
        let mut rng = rand::rng();
        let mut direction: Vec<f64> = (0..dim)
            .map(|_| StandardNormal.sample(&mut rng))
            .collect();
        let n = norm(&direction);
        if n < EPS {
            direction = vec![1.0; dim];
            let n2 = norm(&direction);
            for d in &mut direction {
                *d /= n2;
            }
        } else {
            for d in &mut direction {
                *d /= n;
            }
        }
        for d in &mut direction {
            *d *= INIT_LANGEVIN_RADIUS;
        }
        direction
    }

    /// Compute metadata-aware equilibrium radius (Strategy B).
    ///
    /// Python source: core/maintenance.py -> _compute_equilibrium_radius()
    ///
    /// Uses the Langevin potential coefficients to estimate where a fact
    /// would settle if it had been in the dynamics from the start.
    ///
    /// r_eq = sqrt(T * dim / (2 * effective_alpha))
    pub fn compute_equilibrium_radius(
        access_count: i32,
        age_days: f64,
        importance: f64,
        temperature: f64,
        dim: usize,
    ) -> f64 {
        let effective_alpha = ALPHA
            + BETA * ((access_count as f64) + 1.0).ln() / 10.0
            - GAMMA * age_days.min(365.0) / 365.0
            + DELTA * importance;
        let effective_alpha = effective_alpha.max(0.1);
        let r_eq = (temperature * dim as f64 / (2.0 * effective_alpha)).sqrt();
        r_eq.min(MAX_NORM * 0.95)
    }

    /// Create a metadata-aware initial position (Strategy B).
    ///
    /// Python source: core/maintenance.py -> _seed_langevin_position()
    ///
    /// Places the fact at the equilibrium radius with a random direction.
    pub fn seed_langevin_position(
        access_count: i32,
        age_days: f64,
        importance: f64,
        temperature: f64,
        dim: usize,
    ) -> Vec<f64> {
        let r_eq = Self::compute_equilibrium_radius(access_count, age_days, importance, temperature, dim);
        let mut rng = rand::rng();
        let mut direction: Vec<f64> = (0..dim)
            .map(|_| StandardNormal.sample(&mut rng))
            .collect();
        let n = norm(&direction);
        if n < EPS {
            direction = vec![1.0; dim];
            let n2 = norm(&direction);
            for d in &mut direction {
                *d /= n2;
            }
        } else {
            for d in &mut direction {
                *d /= n;
            }
        }
        for d in &mut direction {
            *d *= r_eq;
        }
        direction
    }

    /// Potential energy at a given position with metadata modulation.
    ///
    /// U(xi) = effective_alpha * ||xi||^2
    ///
    /// Where effective_alpha encodes access, age, and importance.
    pub fn potential(
        &self,
        position: &[f64],
        access_count: i32,
        age_days: f64,
        importance: f64,
    ) -> f64 {
        let effective_alpha = self.effective_alpha(access_count, age_days, importance);
        effective_alpha * dot(position, position)
    }

    /// Gradient of the potential function.
    ///
    /// grad U = 2 * effective_alpha * xi
    pub fn potential_gradient(
        &self,
        position: &[f64],
        access_count: i32,
        age_days: f64,
        importance: f64,
    ) -> Vec<f64> {
        let effective_alpha = self.effective_alpha(access_count, age_days, importance);
        let scale = 2.0 * effective_alpha;
        position.iter().map(|&x| scale * x).collect()
    }

    /// Compute the effective alpha (confinement strength) from metadata.
    ///
    /// effective_alpha = alpha
    ///     + beta * log(access+1)/10
    ///     - gamma * min(age, 365)/365
    ///     + delta * importance
    fn effective_alpha(&self, access_count: i32, age_days: f64, importance: f64) -> f64 {
        let ea = self.alpha
            + self.beta * ((access_count + 1) as f64).ln() / 10.0
            - self.gamma * age_days.min(365.0) / 365.0
            + self.delta * importance;
        ea.max(0.1)
    }
}

// ---------------------------------------------------------------------------
// Poincare ball helpers
// ---------------------------------------------------------------------------

/// Conformal factor on the Poincare ball: lambda = 2 / (1 - ||x||^2).
#[inline]
pub fn conformal_factor(position: &[f64]) -> f64 {
    let norm_sq = dot(position, position).min(MAX_NORM * MAX_NORM);
    2.0 / (1.0 - norm_sq + EPS)
}

/// Inverse of the conformal factor: 1/lambda.
#[inline]
pub fn inverse_conformal_factor(position: &[f64]) -> f64 {
    1.0 / conformal_factor(position)
}

/// Project a point back into the open unit ball.
///
/// If ||xi|| >= MAX_NORM, rescale to sit at MAX_NORM.
pub fn project_to_ball(position: &mut [f64]) {
    let n = norm(position);
    if n >= MAX_NORM {
        let scale = MAX_NORM / (n + EPS);
        for x in position.iter_mut() {
            *x *= scale;
        }
    }
}

// ---------------------------------------------------------------------------
// Vector helpers
// ---------------------------------------------------------------------------

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classify_lifecycle_zones() {
        assert_eq!(LangevinDynamics::classify_lifecycle(&[0.0; 8]), MemoryLifecycle::Active);
        assert_eq!(LangevinDynamics::classify_lifecycle(&[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), MemoryLifecycle::Active);

        // radius = 0.4 -> Warm
        let mut pos = [0.0; 8];
        pos[0] = 0.4;
        assert_eq!(LangevinDynamics::classify_lifecycle(&pos), MemoryLifecycle::Warm);

        // radius = 0.6 -> Cold
        pos[0] = 0.6;
        assert_eq!(LangevinDynamics::classify_lifecycle(&pos), MemoryLifecycle::Cold);

        // radius = 0.9 -> Archived
        pos[0] = 0.9;
        assert_eq!(LangevinDynamics::classify_lifecycle(&pos), MemoryLifecycle::Archived);
    }

    #[test]
    fn test_lifecycle_weight_bounds() {
        let w_origin = LangevinDynamics::lifecycle_weight(&[0.0; 8]);
        assert!((w_origin - 1.0).abs() < 1e-10, "origin should have weight 1.0");

        let mut boundary = [0.0; 8];
        boundary[0] = 0.99;
        let w_boundary = LangevinDynamics::lifecycle_weight(&boundary);
        assert!(w_boundary < 0.02, "boundary should have near-zero weight");
    }

    #[test]
    fn test_potential_gradient_direction() {
        let ld = LangevinDynamics::default_params();
        let pos = vec![0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let grad = ld.potential_gradient(&pos, 10, 30.0, 0.5);
        // Gradient should point in same direction as position (confinement)
        assert!(grad[0] > 0.0, "gradient should point outward (toward higher potential)");
    }

    #[test]
    fn test_project_to_ball() {
        let mut pos = vec![2.0, 0.0, 0.0];
        project_to_ball(&mut pos);
        let n = norm(&pos);
        assert!(n <= MAX_NORM + 1e-10, "should be projected into ball");
    }

    #[test]
    fn test_step_stays_in_ball() {
        let ld = LangevinDynamics::new(0.01, 1.0, 4);
        let mut pos = vec![0.5, 0.3, -0.1, 0.2];
        for _ in 0..100 {
            ld.step(&mut pos, 5, 10.0, 0.5);
        }
        let n = norm(&pos);
        assert!(n < 1.0, "position should stay inside unit ball after many steps");
    }

    #[test]
    fn test_conformal_factor_at_origin() {
        let cf = conformal_factor(&[0.0; 4]);
        // lambda = 2 / (1 - 0) = 2.0
        assert!((cf - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_init_langevin_position_in_active_zone() {
        let pos = LangevinDynamics::init_langevin_position(8);
        assert_eq!(pos.len(), 8);
        let r = norm(&pos);
        assert!(r < RADIUS_ACTIVE, "init position radius {} should be < {} (ACTIVE zone)", r, RADIUS_ACTIVE);
        assert!(r > 0.0, "init position should not be at origin");
    }

    #[test]
    fn test_seed_langevin_position_dimensions() {
        let pos = LangevinDynamics::seed_langevin_position(10, 30.0, 0.5, 0.3, 8);
        assert_eq!(pos.len(), 8);
        let r = norm(&pos);
        assert!(r < MAX_NORM, "seeded position should be inside unit ball");
    }

    #[test]
    fn test_equilibrium_radius_increases_with_age() {
        let r_new = LangevinDynamics::compute_equilibrium_radius(0, 0.0, 0.5, 0.3, 8);
        let r_old = LangevinDynamics::compute_equilibrium_radius(0, 300.0, 0.5, 0.3, 8);
        assert!(r_old > r_new, "older facts should have larger equilibrium radius (further from center)");
    }

    #[test]
    fn test_equilibrium_radius_decreases_with_access() {
        let r_low = LangevinDynamics::compute_equilibrium_radius(0, 30.0, 0.5, 0.3, 8);
        let r_high = LangevinDynamics::compute_equilibrium_radius(100, 30.0, 0.5, 0.3, 8);
        assert!(r_high < r_low, "frequently accessed facts should have smaller equilibrium radius (closer to center)");
    }

    #[test]
    fn test_backfill_burn_in_converges() {
        let mut pos = LangevinDynamics::seed_langevin_position(5, 60.0, 0.3, 0.3, 8);
        let ld = LangevinDynamics::new(0.01, 0.3, 8);
        for _ in 0..BACKFILL_BURN_IN_STEPS {
            ld.step(&mut pos, 5, 60.0, 0.3);
        }
        let r = norm(&pos);
        assert!(r < MAX_NORM, "position should remain in unit ball after burn-in");
    }
}
