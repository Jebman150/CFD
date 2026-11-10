@group(0) @binding(0)
var<storage, read> partial_input: array<f32>;

@group(0) @binding(1)
var<storage, read_write> partial_output: array<f32>;

@group(0) @binding(2)
var<storage, read_write> uparams: array<u32>;

const N_PARAM_IDX: u32 = 0;

var<workgroup> cache: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    let global_i = global_id.x;
    let local_i = local_id.x;
    let n = uparams[N_PARAM_IDX];

    cache[local_i] = 0.0;

    if(global_i < n) {
        cache[local_i] = partial_input[global_i];
    }

    workgroupBarrier();

    var stride = 32u;
    loop {
        if (local_i < stride) {
            cache[local_i] += cache[local_i + stride];
        }
        workgroupBarrier();

        if (stride == 1u) {
            break;
        }
        stride /= 2u;
    }

    // -----------------------------------
    // Write one partial sum per workgroup
    // -----------------------------------

    if (local_i == 0u) {
        partial_output[workgroup_id.x] = cache[0];
    }
}

@compute @workgroup_size(1)
fn nupdate(
    @builtin(global_invocation_id) global_id: vec3<u32>,
) {
    let i = global_id.x;

    if (i != 0) {
        return;
    }

    let next_n = (uparams[N_PARAM_IDX] + 63u) / 64u;
    uparams[N_PARAM_IDX] = next_n;
}