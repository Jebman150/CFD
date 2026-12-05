use std::{fs::OpenOptions, sync::Arc};

use nalgebra::SMatrix;
use rstest::fixture;
use tracing_subscriber::{Layer, layer::SubscriberExt};

use cfd::*;
use math::*;

pub const PLOT_SOLUTIONS: bool = true;

#[fixture]
pub fn cpu_backend() -> CPUBackend {
    CPUBackend {}
}

#[fixture]
pub fn simulation(cpu_backend: CPUBackend) -> Simulation<CPUBackend> {
    Simulation::new(cpu_backend)
}

#[fixture]
pub fn mesh_1d() -> Mesh<1> {
    Mesh::uniform_1d(0.0, 1.0, 10)
}

#[fixture]
pub fn mesh() -> Mesh<2> {
    Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], 40)
}

pub fn add_2d_boundary_conditions<T: TensorValue, SID, A: Location, Func: Fn(SMatrix<f32, 2, 1>) -> T::Storage + Send + Sync + 'static>(
    mesh: &Mesh<2>,
    simulation: &mut Simulation<CPUBackend>,
    field: &mut FieldInstance<CPUBackend, R2, T, SID, 2, A>,
    func: Arc<Func>,
)
where 
    T: TensorValue,
    T::Storage: Default + std::ops::Mul<f32, Output = T::Storage> + std::ops::Sub<Output = T::Storage>
{
    simulation.add_boundary_conditions(
        mesh,
        field,
        vec![
            ("Left boundary", Condition::FixedFuncValue(func.clone())),
            ("Right boundary", Condition::FixedFuncValue(func.clone())),
            ("Top boundary", Condition::FixedFuncValue(func.clone())),
            ("Bottom boundary", Condition::FixedFuncValue(func)),
        ],
    );
}

pub fn add_1d_boundary_conditions<T: TensorValue, SID, A: Location, Func: Fn(SMatrix<f32, 1, 1>) -> T::Storage + Send + Sync + 'static>(
    mesh: &Mesh<1>,
    simulation: &mut Simulation<CPUBackend>,
    field: &mut FieldInstance<CPUBackend, R1, T, SID, 1, A>,
    func: Arc<Func>,
)
where 
    T: TensorValue,
    T::Storage: Default + std::ops::Mul<f32, Output = T::Storage> + std::ops::Sub<Output = T::Storage>
{
    simulation.add_boundary_conditions(
        mesh,
        field,
        vec![
            ("Left boundary", Condition::FixedFuncValue(func.clone())),
            ("Right boundary", Condition::FixedFuncValue(func.clone()))
        ],
    );
}

pub fn with_test_tracing<T>(
    log_name: &str,
    test: impl FnOnce() -> T,
) -> T {
    std::fs::create_dir_all("tests/log").unwrap();

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .open(format!("tests/log/{log_name}.log"))
        .unwrap();

    let subscriber = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_writer(file),
        )
        .with(
            tracing_subscriber::fmt::layer()
                .with_filter(tracing_subscriber::filter::LevelFilter::INFO),
        );

    tracing::subscriber::with_default(subscriber, test)
}