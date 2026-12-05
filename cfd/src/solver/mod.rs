use crate::{BlockEllMatrix, Preconditioner, backend::Backend};

pub mod conjugate_gradient;
pub mod bicgstab;
pub mod pcg;
pub mod preconditioner;

pub trait LinearSolver<B: Backend, T, const TD: usize>
where
    Self: Sized,
{
    fn solve(
        &self,
        backend: &B,
        matrix: &BlockEllMatrix<B, TD>,
        x: &mut B::Storage<T>,
    ) -> anyhow::Result<SolveReport>;
}

pub trait PreconditionedLinearSolver<B: Backend, T, const TD: usize, P: Preconditioner<B, T, TD>>: LinearSolver<B, T, TD> {
    fn prepare_precon(&mut self, backend: &B, matrix: &BlockEllMatrix<B, TD>) -> anyhow::Result<()>;
}

pub struct SolverConfig {
    pub max_iterations: usize,
    pub relative_tolerance: f32,
    pub absolute_tolerance: f32,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        }
    }
}

pub struct SolveReport {
    pub iterations: usize,
    pub initial_residual: f32,
    pub final_residual: f32,
    pub converged: bool,
}

impl std::fmt::Display for SolveReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "\nSolve Report:")?;
        writeln!(f, " - Iterations: {}", self.iterations)?;
        writeln!(f, " - Initial residual: {}", self.initial_residual)?;
        writeln!(f, " - Final residual: {}", self.final_residual)?;
        writeln!(f, " - Converged: {}", self.converged)
    }
}