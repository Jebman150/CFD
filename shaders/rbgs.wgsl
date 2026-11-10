@group(0) @binding(0)
var<storage, read> rhs: array<f32>;

@group(0) @binding(1)
var<storage, read_write> pressure: array<f32>;

@group(0) @binding(2)
var<storage, read> uparams: array<u32>;

@group(0) @binding(3)
var<storage, read> fparams: array<f32>;

const GRID_SIZE_X_IDX: u32 = 0;
const GRID_SIZE_Y_IDX: u32 = 1;

const GRID_DX_IDX: u32 = 0;
const GRID_DY_IDX: u32 = 1;

fn gs_update(i: u32, nx: u32, ny: u32) {
    let x = i % nx;
    let y = i / nx;

    // Preserve boundary cells.
    if (x == 0u || x == nx - 1u ||
        y == 0u || y == ny - 1u) {
        return;
    }

    let dx = fparams[GRID_DX_IDX];
    let dy = fparams[GRID_DY_IDX];

    let dx2 = dx * dx;
    let dy2 = dy * dy;

    let left   = pressure[i - 1u];
    let right  = pressure[i + 1u];
    let top    = pressure[i - nx];
    let bottom = pressure[i + nx];

    let denominator = 2.0 / dx2 + 2.0 / dy2;

    let p_new = (
        (left + right) / dx2 +
        (top + bottom) / dy2 +
        rhs[i]
    ) / denominator;

    pressure[i] = p_new;
}


@compute @workgroup_size(64)
fn red_gs_iteration(
    @builtin(global_invocation_id) id: vec3<u32>,
) {
    let i = id.x;

    let nx = uparams[GRID_SIZE_X_IDX];
    let ny = uparams[GRID_SIZE_Y_IDX];

    if (i >= nx * ny) {
        return;
    }

    let x = i % nx;
    let y = i / nx;

    if ((x + y) % 2u == 0u) {
        gs_update(i, nx, ny);
    }
}


@compute @workgroup_size(64)
fn black_gs_iteration(
    @builtin(global_invocation_id) id: vec3<u32>,
) {
    let i = id.x;

    let nx = uparams[GRID_SIZE_X_IDX];
    let ny = uparams[GRID_SIZE_Y_IDX];

    if (i >= nx * ny) {
        return;
    }

    let x = i % nx;
    let y = i / nx;

    if ((x + y) % 2u == 1u) {
        gs_update(i, nx, ny);
    }
}