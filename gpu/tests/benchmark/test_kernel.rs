use gpu::*;
use gpu::kernel_definition::*;
use gpu_macros::compute_kernel;

fn get_resources<'a>(forward: bool, a: &'a GPUArray<f32>, b: &'a GPUArray<f32>) -> Vec<ShaderArg<'a>> {
    if forward {
        resources!(
            a: a,
            b: b
        )
    } else {
        resources!(
            a: b,
            b: a
        )
    }
}

pub fn partial_args<'a>(forward: bool, a: &'a GPUArray<f32>, b: &'a GPUArray<f32>, n: u32) -> KernelArguments<'a> {
    KernelArguments {
        resources: get_resources(forward, a, b),
        parameters: params!(n: n),
        globals: global_params!()
    }
}

pub fn get_finish_resource<'a>(forward: bool, a: &'a GPUArray<f32>, b: &'a GPUArray<f32>) -> Vec<ShaderArg<'a>> {
    if forward {
        resources!(
            a: a,
        )
    } else {
        resources!(
            a: b,
        )
    }
}

pub fn finish_args<'a>(forward: bool, a: &'a GPUArray<f32>, b: &'a GPUArray<f32>, n: u32, out: &'a GPUScalar<f32>) -> KernelArguments<'a> {
    KernelArguments {
        resources: get_finish_resource(forward, a, b),
        parameters: params!(n: n),
        globals: global_params!(
            out: out
        )
    }
}

#[compute_kernel(workgroup_size = (64, 1, 1))]
fn reduce_partial(
    a: Array<f32>,
    mut b: Array<f32>,
    n: u32,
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

#[compute_kernel(workgroup_size = (64, 1, 1))]
fn reduce_finish(
    a: Array<f32>,
    n: u32,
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