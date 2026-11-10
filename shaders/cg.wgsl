@group(0) @binding(0)
var<storage, read_write> pressure: array<f32>;

@group(0) @binding(1)
var<storage, read> uparams: array<u32>;

@group(0) @binding(2)
var<storage, read> fparams: array<f32>;

const GRID_SIZE_X_IDX: u32 = 0;
const GRID_SIZE_Y_IDX: u32 = 1;

const GRID_DX_IDX: u32 = 0;
const GRID_DY_IDX: u32 = 1;

const DELTA_T: u32 = 2;
const DENSITY: u32 = 3;

@group(0) @binding(3)
var<storage, read_write> local_fparams: array<f32>;

const RS: u32 = 0;

@group(0) @binding(4)
var<storage, read> is_solid_cell: array<f32>; // 0 => false, !0 => true

@group(0) @binding(5)
var<storage, read_write> ap: array<f32>;

@group(0) @binding(6)
var<storage, read_write> r: array<f32>;

@group(0) @binding(7)
var<storage, read> r_dot_r: array<f32>;

@group(0) @binding(8)
var<storage, read_write> local_uparams: array<u32>;

const REDUCTION_N: u32 = 0;

@group(0) @binding(9)
var<storage, read_write> pap: array<f32>;

@group(0) @binding(10)
var<storage, read_write> p: array<f32>;

@group(0) @binding(11)
var<storage, read_write> reduction_input: array<f32>;

@group(0) @binding(12)
var<storage, read> rhs: array<f32>;

@compute @workgroup_size(64)
fn apply(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let i = id.x;
    let loc_i = local_id.x;

    let dx = fparams[GRID_DX_IDX];
    let dy = fparams[GRID_DY_IDX];

    let n = arrayLength(&p);

    let dx_2_inv = 1.0 / (dx * dx);
    let dy_2_inv = 1.0 / (dy * dy);

    if(i >= n) {
        return;
    }

    let nx = uparams[GRID_SIZE_X_IDX];
    let ny = uparams[GRID_SIZE_Y_IDX];

    var result = 0.0;

    let x = i % nx;
    let y = i / nx;

    if(i == 0) {
        local_uparams[REDUCTION_N] = n;
    }

    if (x == 0u || x == nx - 1u || y == 0u || y == ny - 1u) {
        ap[i] = p[i];
        reduction_input[i] = p[i] * ap[i];
        return;
    }

    var x_neighbours = 0.0;
    if x > 0 && is_solid_cell[i - 1] == 0.0 {
        result -= dx_2_inv * p[i - 1];
        x_neighbours += 1.0;
    }
    if x < (nx - 1) && is_solid_cell[i + 1] == 0.0 {
        result -= dx_2_inv * p[i + 1];
        x_neighbours += 1.0;
    }

    var y_neighbours = 0.0;
    if y > 0 && is_solid_cell[i - nx] == 0.0 {
        result -= dy_2_inv * p[i - nx];
        y_neighbours += 1.0;
    }
    if y < (ny - 1) && is_solid_cell[i + nx] == 0.0 {
        result -= dy_2_inv * p[i + nx];
        y_neighbours += 1.0;
    }

    x_neighbours *= dx_2_inv;
    y_neighbours *= dy_2_inv;

    result += (x_neighbours + y_neighbours) * p[i];
    ap[i] = result;
    reduction_input[i] = p[i] * result;
}



@compute @workgroup_size(64)
fn update_p(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let rs_new = r_dot_r[0];
    var beta = 0.0;
    if(local_fparams[RS] != 0) {
        beta = rs_new / local_fparams[RS];
    }

    if(i >= arrayLength(&p)) {
        return;
    }
    
    p[i] = r[i] + beta * p[i];
}


@compute @workgroup_size(64)
fn update_xr(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    var alpha = 0.0;
    if(pap[0] != 0.0) {
        alpha = local_fparams[RS] / pap[0];
    }
    let n = arrayLength(&pressure);

    if(i >= arrayLength(&pressure)) {
        return;
    }
    
    pressure[i] += alpha * p[i];
    r[i] -= alpha * ap[i];
    reduction_input[i] = r[i] * r[i];
    if(i == 0) {
        local_uparams[REDUCTION_N] = n;
    }
}

@compute @workgroup_size(64)
fn mul(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;

    let n = arrayLength(&r);

    if i >= n {
        return;
    }

    reduction_input[i] = r[i] * r[i];
    if(i == 0) {
        local_uparams[REDUCTION_N] = n;
    }
}

@compute @workgroup_size(1)
fn update_rs(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;

    if (i == 0) {
        local_fparams[RS] = r_dot_r[0];
    }
}

@compute @workgroup_size(64)
fn initialize_residual(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;

    if (i >= arrayLength(&r)) {
        return;
    }

    r[i] = rhs[i] - ap[i];
    p[i] = r[i];
}