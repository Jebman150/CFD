use gpu::*;

use rstest::rstest;

use crate::gpu_test::GpuTest;
pub mod common;

pub mod cpu_validator;

pub mod gpu_test;
pub mod validation;

mod benchmark;

#[rstest]
#[case(1024, 12)]
#[case(4096, 34)]
#[case(4096*4, 56)]
#[case(100, 78)]
#[case(1, 910)]
fn test_multiply(
    #[case] count: usize,
    #[case] seed: u64
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("test_basic_multiply_({}, {})", count, seed), || {
        let mut gpu = GPU::new()?;

        let test = gpu_test::MultiplyTest::new(count, seed);
        
        let mut env = test.setup(&mut gpu)?;

        test.execute(&mut gpu, &mut env)?;

        test.validate(&gpu, &env)?;
        
        Ok(())
    })
}

#[rstest]
#[case(1024, 12)]
#[case(4096, 34)]
#[case(4096*4, 56)]
#[case(100, 78)]
#[case(1, 910)]
fn test_multiple_parameter(
    #[case] count: usize,
    #[case] seed: u64
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("test_multiple_parameter_({}, {})", count, seed), || {
        let mut gpu = GPU::new()?;

        let test = gpu_test::MultipleParameterTest::new(count, seed);
        
        let mut env = test.setup(&mut gpu)?;

        test.execute(&mut gpu, &mut env)?;

        test.validate(&gpu, &env)?;
        
        Ok(())
    })
}

#[rstest]
#[case(1024, 12)]
#[case(4096, 34)]
#[case(4096*4, 56)]
#[case(100, 78)]
#[case(1, 910)]
fn test_multiple_globals(
    #[case] count: usize,
    #[case] seed: u64
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("test_multiple_globals_({}, {})", count, seed), || {
        let mut gpu = GPU::new()?;

        let test = gpu_test::MultipleGlobalsTest::new(count, seed);
        
        let mut env = test.setup(&mut gpu)?;

        test.execute(&mut gpu, &mut env)?;

        test.validate(&gpu, &env)?;
        
        Ok(())
    })
}

#[rstest]
#[case(1024, 12)]
#[case(4096, 34)]
#[case(4096*4, 56)]
#[case(100, 78)]
#[case(1, 910)]
fn test_reduction(
    #[case] count: usize,
    #[case] seed: u64
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("test_multiple_globals_({}, {})", count, seed), || {
        let mut gpu = GPU::new()?;

        let test = gpu_test::ReductionTest::new(count, seed);
        
        let mut env = test.setup(&mut gpu)?;

        test.execute(&mut gpu, &mut env)?;

        test.validate(&gpu, &env)?;
        
        Ok(())
    })
}

#[rstest]
#[case(1024, 12)]
#[case(4096, 34)]
#[case(4096*4, 56)]
#[case(100, 78)]
#[case(1, 910)]
fn test_execution_plan_correctness(
    #[case] count: usize,
    #[case] seed: u64
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("test_execution_plan_({}, {})", count, seed), || {
        let mut gpu = GPU::new()?;

        let test = gpu_test::ExecutionPlanTest::new(count, seed);
        
        let mut env = test.setup(&mut gpu)?;

        test.execute(&mut gpu, &mut env)?;

        test.validate(&gpu, &env)?;
        
        Ok(())
    })
}