#![allow(unused)]

use std::{f32::consts::PI, sync::Arc};

use math::ScalarField;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use cfd::*;
use math::*;

pub fn explicit_operators_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_scalar");

    for size in [32, 64, 128, 256, 512] {
        let mesh = Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], size);
        let backend = CPUBackend {};
        let packed_mesh = PackedMesh::from_mesh(&backend, &mesh);
        let mut simulation = Simulation::new(backend);

        let phi = ScalarField::<Dimensionless>::new("phi");
        let grad_field = grad(phi.expr()).create_field("grad_phi");

        let mut phi = simulation.create_cell_field(&mesh, phi);
        let mut grad_phi = simulation.create_cell_field(&mesh, grad_field);

        let func = Arc::new(|pos: nalgebra::SMatrix<f32, 2, 1>| scalar!((PI * pos.x).sin() * (PI * pos.y).sin()));
        simulation.add_boundary_conditions(
            &mesh,
            &mut phi,
            vec![
                ("Left boundary", Condition::FixedFuncValue(func.clone())),
                ("Right boundary", Condition::FixedFuncValue(func.clone())),
                ("Top boundary", Condition::FixedFuncValue(func.clone())),
                ("Bottom boundary", Condition::FixedFuncValue(func)),
            ],
        );

        simulation.fill_func(&mesh, &mut phi, |pos| scalar!((PI * pos.x).sin() * (PI * pos.y).sin()));
        simulation.update_boundary_conditions(&mesh, &mut phi);

        group.throughput(Throughput::Elements((size * size) as u64));
        group.bench_function(BenchmarkId::new("packed mesh", size), 
        |b| b.iter(|| 
            simulation.gradient(&packed_mesh, &phi, &mut grad_phi)
        ));
    }
    group.finish();

    let mut group = c.benchmark_group("laplacian");

    for size in [32, 64, 128, 256, 512] {
        let mesh = Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], size);
        let backend = CPUBackend {};
        let packed_mesh = PackedMesh::from_mesh(&backend, &mesh);
        let mut simulation = Simulation::new(backend);

        let phi = ScalarField::<Dimensionless>::new("phi");
        let laplacian_field = laplacian(phi.expr()).create_field("laplace_phi");

        let mut phi = simulation.create_cell_field(&mesh, phi);
        let mut lap_phi = simulation.create_cell_field(&mesh, laplacian_field);

        let func = Arc::new(|pos: nalgebra::SMatrix<f32, 2, 1>| scalar!((PI * pos.x).sin() * (PI * pos.y).sin()));
        simulation.add_boundary_conditions(
            &mesh,
            &mut phi,
            vec![
                ("Left boundary", Condition::FixedFuncValue(func.clone())),
                ("Right boundary", Condition::FixedFuncValue(func.clone())),
                ("Top boundary", Condition::FixedFuncValue(func.clone())),
                ("Bottom boundary", Condition::FixedFuncValue(func)),
            ],
        );

        simulation.fill_func(&mesh, &mut phi, |pos| scalar!((PI * pos.x).sin() * (PI * pos.y).sin()));
        simulation.update_boundary_conditions(&mesh, &mut phi);

        group.throughput(Throughput::Elements((size * size) as u64));
        group.bench_function(BenchmarkId::new("packed mesh", size), 
        |b| b.iter(|| 
            simulation.laplacian(&packed_mesh, &phi, &mut lap_phi)
        ));
    }
    group.finish();
    
}

pub fn matrix_assembly(c: &mut Criterion) {
    let mut group = c.benchmark_group("diffusion_matrix");

    for size in [32, 64, 128, 256, 512] {
        let mesh = Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], size);
        let backend = CPUBackend {};
        let packed_mesh = PackedMesh::from_mesh(&backend, &mesh);
        let mut simulation = Simulation::new(backend);

        let phi = ScalarField::<Dimensionless>::new("phi");
        let grad_field = grad(phi.expr()).create_field("grad_phi");

        let mut phi = simulation.create_cell_field(&mesh, phi);
        let mut grad_phi = simulation.create_cell_field(&mesh, grad_field);

        let func = Arc::new(|pos: nalgebra::SMatrix<f32, 2, 1>| scalar!((PI * pos.x).sin() * (PI * pos.y).sin()));
        simulation.add_boundary_conditions(
            &mesh,
            &mut phi,
            vec![
                ("Left boundary", Condition::FixedFuncValue(func.clone())),
                ("Right boundary", Condition::FixedFuncValue(func.clone())),
                ("Top boundary", Condition::FixedFuncValue(func.clone())),
                ("Bottom boundary", Condition::FixedFuncValue(func)),
            ],
        );

        simulation.fill_func(&mesh, &mut phi, |pos| scalar!((PI * pos.x).sin() * (PI * pos.y).sin()));
        simulation.update_boundary_conditions(&mesh, &mut phi);

        let mut matrix = simulation.create_matrix(&mesh);

        group.throughput(Throughput::Elements((size * size) as u64));
        group.bench_function(BenchmarkId::new("unpacked mesh", size), 
        |b| b.iter(|| 
            simulation.add_implicit_diffusion(&packed_mesh, &phi, 1.0, &mut matrix)
        ));
    }
    group.finish();
}

criterion_group!(benches, explicit_operators_benchmark, matrix_assembly);
criterion_main!(benches);
