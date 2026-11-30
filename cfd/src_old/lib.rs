

mod maths;
mod execution_plan;
mod math_planner;
mod discretization;
mod optimization;
mod finalization;

mod simulation_settings;
mod simulation_definition;
mod simulation_compiler;
mod simulation_program;

mod logging;


pub use simulation_compiler::SimulationCompiler;

pub use simulation_definition::SimulationDefinition;
pub use simulation_settings::*;

pub use maths::datatypes::field::ScalarField;
pub use maths::datatypes::field::VectorField;
pub use maths::datatypes::field::MatrixField;
pub use maths::boundary_conditions::Boundary;

#[macro_export]
macro_rules! global_id {
    ($name:ident) => {
        paste::paste! {
            static [<$name:upper>]: AtomicU64 = AtomicU64::new(1);

            #[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
            pub struct $name(pub usize);

            impl $name {
                pub fn new() -> Self {
                    Self([<$name:upper>].fetch_add(1, Ordering::Relaxed) as usize)
                }
            }
        }
    };
}