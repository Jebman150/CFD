use gpu::*;
use gpu_macros::compute_kernel;
use gpu::kernel_definition::*;

use crate::common::generate_random;
use crate::common::generate_random_vector;
use crate::cpu_validator;
use crate::validation::TestChecks;
use crate::validation::checks::ArrayCheck;
use crate::validation::comparator::ApproximateComparator;
use crate::validation::comparator::ExactComparator;

pub struct MultiplyEnvironment {
    pub a: GPUArray<f32>,
    pub b: GPUArray<f32>,

    pub checks: TestChecks,

    pub dispatch_size: (u32, u32, u32),
}

impl MultiplyEnvironment {
    pub fn new(gpu: &GPU, seed: u64, size: usize) -> Self {
        let a_values = generate_random_vector(size, seed);
        let b_value = generate_random(seed);

        let a = gpu.create_array_from_slice(&a_values);
        let b = gpu.create_array_mut(size, b_value);

        let mut b_values = vec![b_value; size];
        cpu_validator::multiply_cpu(&a_values, &mut b_values);

        let mut checks = TestChecks::new();
        checks.add(ArrayCheck {
            name: "Array a check",
            array: a.clone(),
            expected: a_values,
            comparator: ExactComparator{}
        });

        checks.add(ArrayCheck {
            name: "Array b check",
            array: b.clone(),
            expected: b_values,
            comparator: ApproximateComparator::<f32> {
                epsilon: 1e-5,
                rel_epsilon: 1e-4
            }
        });

        Self {
            a,
            b,

            checks,

            dispatch_size: (size as u32, 1, 1)
        }
    }

    pub fn kernel_args(&self) -> KernelArguments<'_> {
        KernelArguments {
            resources: resources!(
                a: &self.a,
                b: &self.b
            ),
            parameters: params!(),
            globals: global_params!()
        }
    }

    pub fn dispatch_size(&self) -> (u32, u32, u32) {
        self.dispatch_size
    }

    pub fn run_checks(&self, gpu: &GPU) -> anyhow::Result<()> {
        self.checks.run(gpu)
    }
}

pub struct MultiplyTest {
    size: usize,
    seed: u64,
}

impl MultiplyTest {
    pub fn new(size: usize, seed: u64) -> Self {
        Self {
            size,
            seed,
        }
    }
}

impl super::GpuTest for MultiplyTest {
    type Environment = MultiplyEnvironment;

    fn name(&self) -> &'static str {
        "Multiply test"
    }

    fn setup(
        &self,
        gpu: &mut gpu::GPU,
    ) -> anyhow::Result<Self::Environment> {
        Ok(MultiplyEnvironment::new(gpu, self.seed, self.size))
    }

    fn shader(&self) -> gpu::kernel_definition::KernelDefinition {
        multiply()
    }

    fn execute(
        &self,
        gpu: &mut gpu::GPU,
        env: &mut Self::Environment,
    ) -> anyhow::Result<()> {
        let kernel = gpu.compile_kernel(self.shader());

        gpu.execute_kernel(
            kernel,
            env.kernel_args(),
            env.dispatch_size(),
        );

        Ok(())
    }

    fn validate(
        &self,
        gpu: &gpu::GPU,
        env: &Self::Environment,
    ) -> anyhow::Result<()> {
        env.run_checks(gpu)
    }
}

#[compute_kernel(workgroup_size = (64, 1, 1))]
fn multiply(
    a: Array<f32>,
    mut b: Array<f32>,
    #[global_id] i: vec3<u32>,
) {
    b[i.x] *= a[i.x];
}