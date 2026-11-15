mod resources;

mod core;
pub mod kernel_definition;

pub use resources::GPUIndexable;
pub use resources::GPUResource;
pub use resources::GPUArray;
pub use resources::GPUScalar;

pub use resources::NamedParam;
pub use resources::NamedGlobalParam;
pub use resources::ParamValue;
pub use resources::ShaderArg;
pub use resources::KernelArguments;

pub use core::GPU;
pub use core::ComputeKernelID;
pub use core::execution_plan::plan::ExecutionPlan;
pub use core::execution_plan::planner::ExecutionPlanner;


#[macro_export]
macro_rules! params {
    ($($name:ident : $value:expr),* $(,)?) => {
        vec![
            $(
                NamedParam {
                    name: stringify!($name),
                    value: ParamValue::from($value),
                }
            ),*
        ]
    };
}

#[macro_export]
macro_rules! global_params {
    ($($name:ident : $gpu_scalar:expr),* $(,)?) => {
        vec![
            $(
                NamedGlobalParam {
                    name: stringify!($name),
                    indexable: Box::new($gpu_scalar.clone()),
                }
            ),*
        ]
    };
}

#[macro_export]
macro_rules! resources {
    ($($name:ident : $value:expr),* $(,)?) => {
        vec![
            $(
                ShaderArg {
                    name: stringify!($name),
                    resource: Box::new($value.clone()),
                }
            ),*
        ]
    };
}