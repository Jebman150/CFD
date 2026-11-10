@group(0) @binding(0)
var<storage, read> divergence: array<f32>;

@group(0) @binding(1)
var<storage, read_write> rhs: array<f32>;

@group(0) @binding(2)
var<storage, read> uparams: array<u32>;

@group(0) @binding(3)
var<storage, read> fparams: array<f32>;

const GRID_SIZE_X_IDX: u32 = 0;
const GRID_SIZE_Y_IDX: u32 = 1;

const DELTA_T: u32 = 0;
const DENSITY: u32 = 1;

@compute @workgroup_size(64)
fn div_to_rhs(
    @builtin(global_invocation_id) id: vec3<u32>,
) {
    let nx = uparams[GRID_SIZE_X_IDX];
    let ny = uparams[GRID_SIZE_Y_IDX];
    let i = id.x;

    if i >= nx*ny {
        return;
    }

    rhs[i] = (fparams[DENSITY] / fparams[DELTA_T]) * divergence[i];
}