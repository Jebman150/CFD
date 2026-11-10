use gpu::*;
use gpu_macros::compute_kernel;
use gpu::kernel_definition::*;

use crate::common::generate_random;
use crate::common::generate_random_vector;
use crate::cpu_validator;
use crate::validation::TestChecks;
use crate::validation::checks::ArrayCheck;
use crate::validation::checks::ScalarCheck;
use crate::validation::comparator::ApproximateComparator;
use crate::validation::comparator::ExactComparator;

pub struct MultipleParameterEnvironment {
    pub a_arr: GPUArray<f32>,
    pub b_arr: GPUArray<f32>,

    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,

    pub checks: TestChecks,

    pub dispatch_size: (u32, u32, u32),
}

impl MultipleParameterEnvironment {
    pub fn new(gpu: &GPU, seed: u64, size: usize) -> Self {
        let a_values = generate_random_vector(size, seed);
        let b_arr_value = generate_random(seed);

        let a_arr = gpu.create_array_from_slice(&a_values);
        let b_arr = gpu.create_array_mut(size, b_arr_value);

        let a_value = generate_random(seed);
        let b_value = generate_random(seed);
        let c_value = generate_random(seed);
        let d_value = generate_random(seed);

        let mut b_values = vec![b_arr_value; size];
        cpu_validator::multiple_parameter_cpu(
            &a_values,
            &mut b_values,
            a_value, b_value, d_value, c_value
        );

        let mut checks = TestChecks::new();
        checks.add(ArrayCheck {
            name: "Array a check",
            array: a_arr.clone(),
            expected: a_values,
            comparator: ExactComparator{}
        });

        checks.add(ArrayCheck {
            name: "Array b check",
            array: b_arr.clone(),
            expected: b_values,
            comparator: ApproximateComparator::<f32> {
                epsilon: 1e-5,
                rel_epsilon: 1e-4
            }
        });

        Self {
            a_arr,
            b_arr,

            a: a_value,
            b: b_value,
            c: c_value,
            d: d_value,

            checks,

            dispatch_size: (size as u32, 1, 1)
        }
    }

    pub fn kernel_args(&self) -> KernelArguments<'_> {
        KernelArguments {
            resources: resources!(
                a_arr: &self.a_arr,
                b_arr: &self.b_arr
            ),
            parameters: params!(
                a: self.a,
                b: self.b,
                c: self.c,
                d: self.d,
            ),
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

pub struct MultipleParameterTest {
    size: usize,
    seed: u64,
}

impl MultipleParameterTest {
    pub fn new(size: usize, seed: u64) -> Self {
        Self {
            size,
            seed,
        }
    }
}

impl super::GpuTest for MultipleParameterTest {
    type Environment = MultipleParameterEnvironment;

    fn name(&self) -> &'static str {
        "Multiple parameters test"
    }

    fn setup(
        &self,
        gpu: &mut gpu::GPU,
    ) -> anyhow::Result<Self::Environment> {
        Ok(MultipleParameterEnvironment::new(gpu, self.seed, self.size))
    }

    fn shader(&self) -> gpu::kernel_definition::KernelDefinition {
        multiple_parameter_test()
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
fn multiple_parameter_test(
    a_arr: Array<f32>,
    mut b_arr: Array<f32>,
    a: f32,
    b: f32,
    d: f32,
    c: f32,
    #[global_id] i: vec3<u32>,
) {
    b_arr[i.x] *= (a_arr[i.x] * a * (b + c) * d);
}

pub struct MultipleGlobalsEnvironment {
    pub a_arr: GPUArray<f32>,
    pub b_arr: GPUArray<f32>,

    pub a: GPUScalar<f32>,
    pub b: GPUScalar<f32>,
    pub c: GPUScalar<f32>,
    pub d: GPUScalar<f32>,

    pub checks: TestChecks,

    pub dispatch_size: (u32, u32, u32),
}

impl MultipleGlobalsEnvironment {
    pub fn new(gpu: &mut GPU, seed: u64, size: usize) -> Self {
        let a_values = generate_random_vector(size, seed);
        let b_arr_value = generate_random(seed);

        let a_arr = gpu.create_array_from_slice(&a_values);
        let b_arr = gpu.create_array_mut(size, b_arr_value);

        let mut a_value = generate_random(seed);
        let mut b_value = generate_random(seed);
        let mut c_value = generate_random(seed);
        let mut d_value = generate_random(seed);

        let a = gpu.create_global_mut_scalar(a_value);
        let b = gpu.create_global_mut_scalar(b_value);
        let c = gpu.create_global_mut_scalar(c_value);
        let d = gpu.create_global_mut_scalar(d_value);

        let mut b_values = vec![b_arr_value; size];
        cpu_validator::multiple_globals_cpu(
            &a_values,
            &mut b_values,
            &mut a_value, &mut b_value, &mut d_value, &mut c_value
        );

        let mut checks = TestChecks::new();
        checks.add(ArrayCheck {
            name: "Array a check",
            array: a_arr.clone(),
            expected: a_values,
            comparator: ExactComparator{}
        });

        checks.add(ArrayCheck {
            name: "Array b check",
            array: b_arr.clone(),
            expected: b_values,
            comparator: ApproximateComparator::<f32> {
                epsilon: 1e-5,
                rel_epsilon: 1e-4
            }
        });

        checks.add(ScalarCheck {
            name: "Global a check",
            scalar: a.clone(),
            expected: a_value,
            comparator: ApproximateComparator::<f32> {
                epsilon: 1e-5,
                rel_epsilon: 1e-4
            }
        });

        checks.add(ScalarCheck {
            name: "Global b check",
            scalar: b.clone(),
            expected: b_value,
            comparator: ApproximateComparator::<f32> {
                epsilon: 1e-5,
                rel_epsilon: 1e-4
            }
        });

        checks.add(ScalarCheck {
            name: "Global c check",
            scalar: c.clone(),
            expected: c_value,
            comparator: ApproximateComparator::<f32> {
                epsilon: 1e-5,
                rel_epsilon: 1e-4
            }
        });

        checks.add(ScalarCheck {
            name: "Global d check",
            scalar: d.clone(),
            expected: d_value,
            comparator: ApproximateComparator::<f32> {
                epsilon: 1e-5,
                rel_epsilon: 1e-4
            }
        });

        Self {
            a_arr,
            b_arr,

            a,
            b,
            c,
            d,

            checks,

            dispatch_size: (size as u32, 1, 1)
        }
    }

    pub fn kernel_args(&self) -> KernelArguments<'_> {
        KernelArguments {
            resources: resources!(
                a_arr: &self.a_arr,
                b_arr: &self.b_arr
            ),
            parameters: params!(),
            globals: global_params!(
                a: &self.a,
                b: &self.b,
                c: &self.c,
                d: &self.d,
            )
        }
    }

    pub fn dispatch_size(&self) -> (u32, u32, u32) {
        self.dispatch_size
    }

    pub fn run_checks(&self, gpu: &GPU) -> anyhow::Result<()> {
        self.checks.run(gpu)
    }
}

pub struct MultipleGlobalsTest {
    size: usize,
    seed: u64,
}

impl MultipleGlobalsTest {
    pub fn new(size: usize, seed: u64) -> Self {
        Self {
            size,
            seed,
        }
    }
}

impl super::GpuTest for MultipleGlobalsTest {
    type Environment = MultipleGlobalsEnvironment;

    fn name(&self) -> &'static str {
        "Multiple globals test"
    }

    fn setup(
        &self,
        gpu: &mut gpu::GPU,
    ) -> anyhow::Result<Self::Environment> {
        Ok(MultipleGlobalsEnvironment::new(gpu, self.seed, self.size))
    }

    fn shader(&self) -> gpu::kernel_definition::KernelDefinition {
        multiple_globals_test()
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
fn multiple_globals_test(
    a_arr: Array<f32>,
    mut b_arr: Array<f32>,
    mut a: f32,
    mut b: f32,
    mut d: f32,
    mut c: f32,
    #[global_id] i: vec3<u32>,
) {
    b_arr[i.x] *= a_arr[i.x];
    if (i.x == 0) {
        a = b * c;
        b = a - d;
        d = c + d;
        c -= d;
    }
}