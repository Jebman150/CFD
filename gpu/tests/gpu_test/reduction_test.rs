use gpu::*;
use gpu_macros::compute_kernel;
use gpu::kernel_definition::*;

use crate::common::generate_random_vector;
use crate::validation::TestChecks;
use crate::validation::checks::ScalarCheck;
use crate::validation::comparator::ApproximateComparator;

pub struct ReductionEnvironment {
    pub a: GPUArray<f32>,
    pub b: GPUArray<f32>,

    pub n: GPUScalar<u32>,
    pub output: GPUScalar<f32>,

    pub checks: TestChecks,

    pub dispatch_size: (u32, u32, u32),
}

impl ReductionEnvironment {
    pub fn new(gpu: &mut GPU, seed: u64, size: usize) -> Self {
        let a_values = generate_random_vector(size, seed);
        let b_value = 0.0;

        let a = gpu.create_array_mut_from_slice(&a_values);
        let b = gpu.create_array_mut(size, b_value);

        let n = gpu.create_global_mut_scalar(size as u32);
        let output = gpu.create_global_mut_scalar(0.0);

        let result = a_values.iter().sum();

        let mut checks = TestChecks::new();
        checks.add(ScalarCheck {
            name: "Output check",
            scalar: output.clone(),
            expected: result,
            comparator: ApproximateComparator::<f32> {
                epsilon: 1e-5,
                rel_epsilon: 1e-4
            }
        });

        Self {
            a,
            b,

            n,
            output,

            checks,

            dispatch_size: (size as u32, 1, 1)
        }
    }

    pub fn get_resources(&self, forward: bool) -> Vec<ShaderArg<'_>> {
        if forward {
            resources!(
                a: &self.a,
                b: &self.b
            )
        } else {
            resources!(
                a: &self.b,
                b: &self.a
            )
        }
    }

    pub fn partial_args(&self, forward: bool) -> KernelArguments<'_> {
        KernelArguments {
            resources: self.get_resources(forward),
            parameters: params!(),
            globals: global_params!(
                n: &self.n
            )
        }
    }

    pub fn update_n_args(&self) -> KernelArguments<'_> {
        KernelArguments {
            resources: resources!(),
            parameters: params!(),
            globals: global_params!(
                n: &self.n)
        }
    }

    pub fn get_finish_resource(&self, forward: bool) -> Vec<ShaderArg<'_>> {
        if forward {
            resources!(
                a: &self.a,
            )
        } else {
            resources!(
                a: &self.b,
            )
        }
    }

    pub fn finish_args(&self, forward: bool) -> KernelArguments<'_> {
        KernelArguments {
            resources: self.get_finish_resource(forward),
            parameters: params!(),
            globals: global_params!(
                n: &self.n,
                out: &self.output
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

pub struct ReductionTest {
    size: usize,
    seed: u64,
}

impl ReductionTest {
    pub fn new(size: usize, seed: u64) -> Self {
        Self {
            size,
            seed,
        }
    }
}

impl super::GpuTest for ReductionTest {
    type Environment = ReductionEnvironment;

    fn name(&self) -> &'static str {
        "Reduction test"
    }

    fn setup(
        &self,
        gpu: &mut gpu::GPU,
    ) -> anyhow::Result<Self::Environment> {
        Ok(ReductionEnvironment::new(gpu, self.seed, self.size))
    }

    fn shader(&self) -> gpu::kernel_definition::KernelDefinition {
        reduce_partial()
    }

    fn execute(
        &self,
        gpu: &mut gpu::GPU,
        env: &mut Self::Environment,
    ) -> anyhow::Result<()> {
        let partial = gpu.compile_kernel(reduce_partial());
        let update_n = gpu.compile_kernel(update_n());
        let finish = gpu.compile_kernel(reduce_finish());

        let mut n = self.size;
        let mut forward = true;
        while n > 64 {
            gpu.execute_kernel(
                partial,
                env.partial_args(forward),
                (n as u32, 1, 1),
            );

            gpu.execute_kernel(
                update_n,
                env.update_n_args(),
                (1, 1, 1),
            );

            n = (n + 63) / 64;
            forward = !forward;
        }

        gpu.execute_kernel(
            finish,
            env.finish_args(forward),
            (n as u32, 1, 1),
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
fn reduce_partial(
    a: Array<f32>,
    mut b: Array<f32>,
    mut n: u32,
    #[cache] cache: Array<f32>,
    #[global_id] glob_i: vec3<u32>,
    #[local_id] i: vec3<u32>,
    #[workgroup_id] group_id: vec3<u32>,
) {
    cache[i.x] = 0.0;
    
    if(glob_i.x < n) {
        cache[i.x] = a[glob_i.x];
    }

    workgroupBarrier();

    let mut stride = 32u;
    loop {
        if (i.x < stride) {
            cache[i.x] += cache[i.x + stride];
        }
        workgroupBarrier();

        if (stride == 1u) {
            break;
        }
        stride /= 2u;
    }
    
    if (i.x == 0u) {
        b[group_id.x] = cache[0];
    }
}

#[compute_kernel(workgroup_size = (1, 1, 1))]
fn update_n(
    mut n: u32,
    #[global_id] i: vec3<u32>,
) {
    if (i.x != 0) {
        return;
    }

    n= (n + 63u) / 64u;
}

#[compute_kernel(workgroup_size = (64, 1, 1))]
fn reduce_finish(
    a: Array<f32>,
    mut n: u32,
    mut out: f32,
    #[cache] cache: Array<f32>,
    #[global_id] glob_i: vec3<u32>,
    #[local_id] i: vec3<u32>,
    #[workgroup_id] group_id: vec3<u32>,
) {
    cache[i.x] = 0.0;

    
    if(glob_i.x < n) {
        cache[i.x] = a[glob_i.x];
    }

    workgroupBarrier();

    let mut stride = 32u;
    loop {
        if (i.x < stride) {
            cache[i.x] += cache[i.x + stride];
        }
        workgroupBarrier();

        if (stride == 1u) {
            break;
        }
        stride /= 2u;
    }
    
    if (glob_i.x == 0u) {
        out = cache[0];
    }
}