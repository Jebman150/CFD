use std::sync::Arc;

use engine::{GPUContext, GaussSeidelSolver, KernelOperation, ParameterLayout, SIUnitDimensions, ScalarFieldID};
use function_name::named;
use pollster::FutureExt;
use rstest::*;
use wgpu::CommandEncoderDescriptor;

use crate::{common::{self, manufactured_init, random_init}, cpu_validator};


#[named]
#[rstest]
#[ignore]
#[case([1, 1], 42)]
#[case([2, 2], 123)]
#[case([10, 10], 456)]
#[case([31, 17], 789)]
#[case([64, 64], 1337)]
#[case([128, 256], 9999)]
#[case([512, 512], 54321)]
fn test_engine_red_black_gauss_seidel_random_cases(
    #[from(crate::gpu_context)] gpu_context: Arc<GPUContext>,
    #[case] grid_size: [usize; 2],
    #[case] seed: u64
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("{}{:?}", function_name!(), grid_size), || {
        use crate::common::assertions;

        let [nx, ny] = grid_size;
        tracing::info!("Testing gauss seidel kernel for case [{}, {}], seed {}", nx, ny, seed);

        let mut engine = common::setup_default_engine(&gpu_context)?;

        let (mut state, pressure, _vel, grid_dim_x, grid_dim_y, dx, dy) =
            common::setup_minimal_grid(&gpu_context, grid_size)?;
        let divergence = state.add_scalar_field("Velocity", SIUnitDimensions::div(&SIUnitDimensions::VELOCITY), grid_size);


        let dt = state.parameter_mut().register_f32(0.01, SIUnitDimensions::TIME);
        let density = state.parameter_mut().register_f32(1000.0, SIUnitDimensions::DENSITY);


        let dx_value = state.parameter_ref().get_param_f32(dx)?;
        let dy_value = state.parameter_ref().get_param_f32(dy)?;
        let dt_value = state.parameter_ref().get_param_f32(dt)?;
        let density_value = state.parameter_ref().get_param_f32(density)?;

        let exact = random_init::generate_random_scalar_field(grid_size, seed);

        let rhs = manufactured_init::manufactured_rhs(&exact, grid_size, dx_value, dy_value);
        state.write_scalar_field(&gpu_context.queue, divergence, &rhs)?;

        let div_kernel = engine.add_operation(
            GaussSeidelSolver {
                divergence,
                pressure,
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

        let residual = cpu_validator::pressure_solver::compute_residual(
            &pressure_solution,
            &rhs,
            grid_size[0], grid_size[1],
            dx_value, dy_value,
            dt_value, density_value
        );

        assertions::assert_approximately_equal(
            &format!("rbgs_rand_sol_{:?}", grid_size),
            &pressure_solution,
            &exact,
            1e-1,
            1e-1,
        );

        assertions::assert_approximately_equal(
            &format!("rbgs_residual_{:?}", grid_size),
            &residual,
            &vec![0.0; grid_size[0] * grid_size[1]],
            1e-1,
            1e-1,
        );

        Ok(())
    })
}

#[named]
#[rstest]
#[ignore]
//#[case([10, 10])]
#[case([32, 32])]
//#[case([100, 100])]
//#[case([512, 512])]
fn test_engine_red_black_gauss_seidel_sinoidal_cases(
    #[from(crate::gpu_context)] gpu_context: Arc<GPUContext>,
    #[case] grid_size: [usize; 2],
) -> anyhow::Result<()> {
    common::with_test_tracing(&format!("{}{:?}", function_name!(), grid_size), || {
        use crate::common::assertions;

        let [nx, ny] = grid_size;
        tracing::info!("Testing gauss seidel kernel for case [{}, {}]", nx, ny);

        let mut _engine = common::setup_default_engine(&gpu_context)?;

        let (mut state, pressure, _vel, grid_dim_x, grid_dim_y, dx, dy) =
            common::setup_minimal_grid(&gpu_context, grid_size)?;
        let divergence = state.add_scalar_field("Velocity", SIUnitDimensions::div(&SIUnitDimensions::VELOCITY), grid_size);

        let dt = state.parameter_mut().register_f32(0.01, SIUnitDimensions::TIME);
        let density = state.parameter_mut().register_f32(1000.0, SIUnitDimensions::DENSITY);

        let dx_value = state.parameter_ref().get_param_f32(dx)?;
        let dy_value = state.parameter_ref().get_param_f32(dy)?;
        let _dt_value = state.parameter_ref().get_param_f32(dt)?;
        let _density_value = state.parameter_ref().get_param_f32(density)?;

        let exact = manufactured_init::generate_sin_pressure_field(grid_size, dx_value, dy_value);
        let div = manufactured_init::manufactured_rhs(&exact, grid_size, dx_value, dy_value);

        state.write_scalar_field(&gpu_context.queue, divergence, &div)?;
        state.write_scalar_field(&gpu_context.queue, pressure, &vec![0.0; grid_size[0]*grid_size[1]])?;

        let gs_operation =
            GaussSeidelSolver {
                divergence: divergence,
                pressure: pressure,
                parameter_layout: ParameterLayout::new(
                    vec![dx, dy, dt, density],
                    vec![grid_dim_x, grid_dim_y],
                ),
            };

        //engine.validate(&state)?;
        //engine.build_pipeline(&state)?;
        //engine.execute_kernel(&state, div_kernel)?;

            use std::io::Write;
        let pre = state
            .get_scalar_field(ScalarFieldID(0)).unwrap()
            .read_buffer(&gpu_context.device, &gpu_context.queue)
            .block_on().unwrap();

        let mut f = std::fs::File::options().append(true).create(true).open("gs_iterations.log").unwrap();
        for i in &pre{
            write!(f, "{} ", i).unwrap();
        }
        writeln!(f).unwrap();

        let dive = state
            .get_scalar_field(ScalarFieldID(1)).unwrap()
            .read_buffer(&gpu_context.device, &gpu_context.queue)
            .block_on().unwrap();

        let mut f = std::fs::File::options().append(true).create(true).open("gs_iterations_div.log").unwrap();
        for i in &dive{
            write!(f, "{} ", i).unwrap();
        }
        writeln!(f).unwrap();

        fn logger(gpu_context: &Arc<GPUContext>, state: &engine::SimulationState) {
            use std::io::Write;

            let pressure = state
                .get_scalar_field(ScalarFieldID(0)).unwrap()
                .read_buffer(&gpu_context.device, &gpu_context.queue)
                .block_on().unwrap();

            let mut f = std::fs::File::options().append(true).create(true).open("gs_iterations.log").unwrap();
            for i in &pressure{
                write!(f, "{} ", i).unwrap();
            }
            writeln!(f).unwrap();

            let div = state
                .get_scalar_field(ScalarFieldID(1)).unwrap()
                .read_buffer(&gpu_context.device, &gpu_context.queue)
                .block_on().unwrap();

            let mut f = std::fs::File::options().append(true).create(true).open("gs_iterations_div.log").unwrap();
            for i in &div{
                write!(f, "{} ", i).unwrap();
            }
            writeln!(f).unwrap();
        }

        gs_operation.validate(&state)?;
        let gs_kernel = gs_operation.create_kernel(&gpu_context, &state)?;
        let mut update_encoder = gpu_context.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("Update encoder") });
        gs_kernel.update_resources(&state, &mut update_encoder);
        gpu_context.queue.submit([update_encoder.finish()]);
        gs_kernel.execute_and_log_iterations(&gpu_context, &state, logger)?;

        let actual = state
            .get_scalar_field(pressure)?
            .read_buffer(&gpu_context.device, &gpu_context.queue)
            .block_on()?;

        assertions::assert_approximately_equal(
            &format!("rbgs_sine_result_{:?}", grid_size),
            &actual,
            &exact,
            1e-4,
            1e-4,
        );

        Ok(())
    })
}