use gpu::{GPU, kernel_definition::KernelDefinition};

mod multiply_test;
mod parameter_test;
mod reduction_test;
mod execution_plan_test;

pub use multiply_test::MultiplyTest;
pub use parameter_test::MultipleParameterTest;
pub use parameter_test::MultipleGlobalsTest;
pub use reduction_test::ReductionTest;
pub use execution_plan_test::ExecutionPlanTest;

pub trait GpuTest {
    type Environment;

    fn name(&self) -> &'static str;

    fn setup(
        &self,
        gpu: &mut GPU,
    ) -> anyhow::Result<Self::Environment>;

    fn shader(&self) -> KernelDefinition;

    fn execute(
        &self,
        gpu: &mut GPU,
        env: &mut Self::Environment,
    ) -> anyhow::Result<()>;

    fn validate(
        &self,
        gpu: &GPU,
        env: &Self::Environment,
    ) -> anyhow::Result<()>;
}