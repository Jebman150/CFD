
mod mesh;
mod fields;
mod boundary_conditions;
mod fv_implicit;
mod solver;
mod backend;
mod simulation;

pub use mesh::Mesh;
pub use solver::{SolverConfig, LinearSolver, conjugate_gradient::ConjugateGradient, pcg::PCG, preconditioner::Preconditioner, preconditioner::jacobi::JacobiPreconditioner};
pub use simulation::Simulation;
pub use boundary_conditions::Condition;
pub use backend::cpu::CPUBackend;

pub use fields::CellLocation;
pub use fields::FaceLocation;

pub use fields::FieldInstance;


/// Macro for SMatrix::<f32, 1, 1>::new(val)
#[macro_export]
macro_rules! scalar {
    ($val:expr) => {
        SMatrix::<f32, 1, 1>::new($val)
    };
}