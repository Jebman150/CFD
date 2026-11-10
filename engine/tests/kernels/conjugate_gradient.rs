use std::sync::Arc;

use engine::{GPUContext, ConjugateGradientSolver, ParameterLayout, SIUnitDimensions};
use function_name::named;
use pollster::FutureExt;
use rstest::*;
use crate::{common::{self, manufactured_init, random_init}};


#[named]
#[rstest]
#[case([10, 10], 456)]
#[case([31, 17], 789)]
#[case([64, 64], 1337)]
#[case([128, 256], 9999)]
#[case([512, 512], 54321)]
fn test_engine_cg_random_cases(
    #[from(crate::gpu_context)] gpu_context: Arc<GPUContext>,
    #[case] grid_size: [usize; 2],
    #[case] seed: u64
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("{}{:?}", function_name!(), grid_size), || {
        use crate::common::assertions;

        let [nx, ny] = grid_size;
        tracing::info!("Testing conjugate gradient kernel for case [{}, {}], seed {}", nx, ny, seed);

        let mut engine = common::setup_default_engine(&gpu_context)?;

        let (mut state, pressure, _vel, grid_dim_x, grid_dim_y, dx, dy) =
            common::setup_minimal_grid(&gpu_context, grid_size)?;
        let divergence = state.add_scalar_field("Velocity", SIUnitDimensions::div(&SIUnitDimensions::VELOCITY), grid_size);
        let is_solid = state.add_scalar_field("IsSolid", SIUnitDimensions::NO_UNIT, grid_size);

        let dt = state.parameter_mut().register_f32(0.01, SIUnitDimensions::TIME);
        let density = state.parameter_mut().register_f32(1000.0, SIUnitDimensions::DENSITY);

        let dx_value = state.parameter_ref().get_param_f32(dx)?;
        let dy_value = state.parameter_ref().get_param_f32(dy)?;
        let dt_value = state.parameter_ref().get_param_f32(dt)?;
        let density_value = state.parameter_ref().get_param_f32(density)?;

        let mut exact = random_init::generate_random_scalar_field(grid_size, seed);
        apply_zero_dirichlet_bc(grid_size, &mut exact);
        let rhs = manufactured_init::manufactured_rhs(&exact, grid_size, dx_value, dy_value);
        let div: Vec<f32> = rhs.iter().map(|d| d * dt_value / density_value).collect();

        state.write_scalar_field(&gpu_context.queue, divergence, &div)?;
        state.write_scalar_field(&gpu_context.queue, pressure, &vec![0.0; grid_size[0] * grid_size[1]])?;
        state.write_scalar_field(&gpu_context.queue, is_solid, &vec![0.0; grid_size[0] * grid_size[1]])?;

        let div_kernel = engine.add_operation(
            ConjugateGradientSolver {
                divergence,
                pressure,
                is_solid,
                parameter_layout: ParameterLayout::new(
                    vec![dx, dy, dt, density],
                    vec![grid_dim_x, grid_dim_y],
                ),
            },
        );

        engine.validate(&state)?;
        engine.build_pipeline(&state)?;
        engine.execute_kernel(&state, div_kernel)?;

        let pressure_solution = state
            .get_scalar_field(pressure)?
            .read_buffer(&gpu_context.device, &gpu_context.queue)
            .block_on()?;

        assertions::assert_approximately_equal(
            &format!("cg_rand_sol_{:?}", grid_size),
            &pressure_solution,
            &exact,
            1e-1,
            1e-1,
        );

        /*assertions::assert_approximately_equal(
            &format!("cg_residual_{:?}", grid_size),
            &residual,
            &vec![0.0; grid_size[0] * grid_size[1]],
            1e-1,
            1e-1,
        );*/

        Ok(())
    })
}

#[named]
#[rstest]
#[case([10, 10])]
#[case([32, 32])]
#[case([100, 100])]
#[case([512, 512])]
fn test_engine_cg_sinoidal_cases(
    #[from(crate::gpu_context)] gpu_context: Arc<GPUContext>,
    #[case] grid_size: [usize; 2],
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("{}{:?}", function_name!(), grid_size), || {
        use crate::common::assertions;

        let [nx, ny] = grid_size;
        tracing::info!("Testing conjugate gradient kernel for case [{}, {}]", nx, ny);

        let mut engine = common::setup_default_engine(&gpu_context)?;

        let (mut state, pressure, _vel, grid_dim_x, grid_dim_y, dx, dy) =
            common::setup_minimal_grid(&gpu_context, grid_size)?;
        let divergence = state.add_scalar_field("Velocity", SIUnitDimensions::div(&SIUnitDimensions::VELOCITY), grid_size);
        let is_solid = state.add_scalar_field("IsSolid", SIUnitDimensions::NO_UNIT, grid_size);

        let dt = state.parameter_mut().register_f32(0.01, SIUnitDimensions::TIME);
        let density = state.parameter_mut().register_f32(1000.0, SIUnitDimensions::DENSITY);

        let dx_value = state.parameter_ref().get_param_f32(dx)?;
        let dy_value = state.parameter_ref().get_param_f32(dy)?;
        let dt_value = state.parameter_ref().get_param_f32(dt)?;
        let density_value = state.parameter_ref().get_param_f32(density)?;

        let exact = manufactured_init::generate_sin_pressure_field(grid_size, dx_value, dy_value);
        let rhs = manufactured_init::manufactured_rhs(&exact, grid_size, dx_value, dy_value);
        let div: Vec<f32> = rhs.iter().map(|d| d * dt_value / density_value).collect();

        state.write_scalar_field(&gpu_context.queue, divergence, &div)?;
        state.write_scalar_field(&gpu_context.queue, pressure, &vec![0.0; grid_size[0] * grid_size[1]])?;
        state.write_scalar_field(&gpu_context.queue, is_solid, &vec![0.0; grid_size[0] * grid_size[1]])?;

        let cg_operation =
            ConjugateGradientSolver {
                divergence: divergence,
                pressure: pressure,
                is_solid,
                parameter_layout: ParameterLayout::new(
                    vec![dx, dy, dt, density],
                    vec![grid_dim_x, grid_dim_y],
                ),
            };

        let cg_kernel = engine.add_operation(cg_operation);
        engine.validate(&state)?;
        engine.build_pipeline(&state)?;
        engine.execute_kernel(&state, cg_kernel)?;

        let actual = state
            .get_scalar_field(pressure)?
            .read_buffer(&gpu_context.device, &gpu_context.queue)
            .block_on()?;

        assertions::assert_approximately_equal(
            &format!("cg_sine_result_{:?}", grid_size),
            &actual,
            &exact,
            1e-1,
            1e-1,
        );

        Ok(())
    })
}

#[named]
#[rstest]
#[case([10, 10], 456)]
#[case([31, 17], 789)]
#[case([64, 64], 1337)]
#[case([128, 256], 9999)]
#[case([512, 512], 54321)]
fn benchmark_cg_random_cases(
    #[from(crate::gpu_context)] gpu_context: Arc<GPUContext>,
    #[case] grid_size: [usize; 2],
    #[case] seed: u64
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("{}{:?}", function_name!(), grid_size), || {
        use crate::common::assertions;

        let [nx, ny] = grid_size;
        tracing::info!("Benchmarking conjugate gradient kernel for case [{}, {}], seed {}", nx, ny, seed);

        let mut engine = common::setup_default_engine(&gpu_context)?;

        let (mut state, pressure, _vel, grid_dim_x, grid_dim_y, dx, dy) =
            common::setup_minimal_grid(&gpu_context, grid_size)?;
        let divergence = state.add_scalar_field("Velocity", SIUnitDimensions::div(&SIUnitDimensions::VELOCITY), grid_size);
        let is_solid = state.add_scalar_field("IsSolid", SIUnitDimensions::NO_UNIT, grid_size);

        let dt = state.parameter_mut().register_f32(0.01, SIUnitDimensions::TIME);
        let density = state.parameter_mut().register_f32(1000.0, SIUnitDimensions::DENSITY);

        let dx_value = state.parameter_ref().get_param_f32(dx)?;
        let dy_value = state.parameter_ref().get_param_f32(dy)?;
        let dt_value = state.parameter_ref().get_param_f32(dt)?;
        let density_value = state.parameter_ref().get_param_f32(density)?;

        let mut exact = random_init::generate_random_scalar_field(grid_size, seed);
        apply_zero_dirichlet_bc(grid_size, &mut exact);
        let rhs = manufactured_init::manufactured_rhs(&exact, grid_size, dx_value, dy_value);
        let div: Vec<f32> = rhs.iter().map(|d| d * dt_value / density_value).collect();

        state.write_scalar_field(&gpu_context.queue, divergence, &div)?;
        state.write_scalar_field(&gpu_context.queue, pressure, &vec![0.0; grid_size[0] * grid_size[1]])?;
        state.write_scalar_field(&gpu_context.queue, is_solid, &vec![0.0; grid_size[0] * grid_size[1]])?;

        let div_kernel = engine.add_operation(
            ConjugateGradientSolver {
                divergence,
                pressure,
                is_solid,
                parameter_layout: ParameterLayout::new(
                    vec![dx, dy, dt, density],
                    vec![grid_dim_x, grid_dim_y],
                ),
            },
        );

        engine.validate(&state)?;
        engine.build_pipeline(&state)?;

        let start = std::time::Instant::now();

        for _ in 0..100 {
            engine.execute_kernel(&state, div_kernel)?;
            gpu_context.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        }

        let elapsed = start.elapsed().as_millis();
        tracing::info!("Elapsed total of {} ms per iteration for case [{}, {}]", elapsed/100, nx, ny);
        tracing::info!("Gpu execution time {} ms per iteration for case [{}, {}]", engine.total_execution_time/100, nx, ny);

        let pressure_solution = state
            .get_scalar_field(pressure)?
            .read_buffer(&gpu_context.device, &gpu_context.queue)
            .block_on()?;

        assertions::assert_approximately_equal(
            &format!("cg_rand_sol_{:?}", grid_size),
            &pressure_solution,
            &exact,
            1e-1,
            1e-1,
        );

        Ok(())
    })
}

fn apply_zero_dirichlet_bc(grid_size: [usize; 2], data: &mut [f32]) {
    let nx = grid_size[0];
    let ny = grid_size[1];

    for x in 0..nx {
        data[x] = 0.0;
        data[(ny - 1) * nx + x] = 0.0;
    }

    for y in 0..ny {
        data[y * nx] = 0.0;
        data[(y + 1) * nx - 1] = 0.0;
    }
}