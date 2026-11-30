use crate::{Mesh, Preconditioner, backend::Backend, fv_implicit::FvMatrix};

pub mod conjugate_gradient;
pub mod pcg;
pub mod preconditioner;

pub trait LinearSolver<B: Backend, T>
where
    Self: Sized,
{
    fn solve<const D: usize>(
        &self,
        backend: &B,
        mesh: &Mesh<D>,
        matrix: &FvMatrix<B>,
        x: &mut B::Storage<T>,
    ) -> anyhow::Result<SolveReport>;
}

pub trait PreconditionedLinearSolver<B: Backend, T, P: Preconditioner<B, T>>: LinearSolver<B, T> {
    fn prepare_precon(&mut self, backend: &B, matrix: &FvMatrix<B>) -> anyhow::Result<()>;
}

pub struct SolverConfig {
    pub max_iterations: usize,
    pub relative_tolerance: f32,
    pub absolute_tolerance: f32,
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