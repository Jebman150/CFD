
mod mesh;
mod fields;
mod fv_implicit;
mod solver;
mod backend;
mod simulation;
mod workflow;

pub use mesh::{
    Mesh,
    PackedMesh,
    INVALID_INDEX
};
pub use fv_implicit::{
    BlockEllMatrix,
    MATRIX_INVALID_IDX
};
pub use solver::{
    SolverConfig,
    LinearSolver,
    PreconditionedLinearSolver,
    SolveReport,
    conjugate_gradient::ConjugateGradient,
    bicgstab::BiCGSTAB,
    pcg::PCG,
    preconditioner::{
        Preconditioner,
        jacobi::JacobiPreconditioner
    }
};
pub use simulation::Simulation;
pub use fields::boundary::Condition;
pub use backend::{
    Backend,
    FieldOperations,
    SparseOperations,
    FvcOperations,
    FvmOperations,
    cpu::CPUBackend,
};

pub use fields::{
    Location,
    CellLocation,
    FaceLocation,
};

pub use workflow::SimulationWorkflow;
pub use workflow::compiled_simulation::CompiledSimulation;

pub use fields::FieldInstance;


/// Macro for SMatrix::<f32, 1, 1>::new(val)
#[macro_export]
macro_rules! scalar {
    ($val:expr) => {
        nalgebra::SMatrix::<f32, 1, 1>::new($val)
    };
}