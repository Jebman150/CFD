// tests/common/problems.rs

use crate::assertions::assert_fields_close;
use crate::solver::matrix::{MatrixProblem, MatrixProperties};

use cfd::{
    CPUBackend, FieldOperations, SparseOperations, scalar
};
use nalgebra::SMatrix;
use rstest::*;

use crate::common::cpu_backend;
use crate::solver::matrix::materialize;

#[rstest]
#[case::diagonal(diagonal_system())]
#[case::small_spd(small_spd_system())]
#[case::poisson_1d(poisson_1d(10))]
#[case::poisson_2d(poisson_2d(4, 4))]
fn show_problem_matrix<const K: usize>(
    cpu_backend: CPUBackend,
    #[case] problem: MatrixProblem<1, K>,
) {

    let matrix = materialize(&problem, &cpu_backend);

    println!("Problem {}: \n {}", problem.name, matrix);
    println!("Solution: {:?}", problem.expected_solution);
}

#[rstest]
#[case::diagonal(diagonal_system())]
#[case::small_spd(small_spd_system())]
#[case::poisson_1d(poisson_1d(10))]
#[case::poisson_2d(poisson_2d(4, 4))]
#[case::nonsymmetric_system(nonsymmetric_system())]
fn validate_problem<const K: usize>(
    cpu_backend: CPUBackend,
    #[case] problem: MatrixProblem<1, K>,
) -> anyhow::Result<()> {

    let matrix = materialize(&problem, &cpu_backend);

    let mut output = cpu_backend.allocate(problem.source.len());
    let input = cpu_backend.upload(&problem.expected_solution);
    cpu_backend.matvec(&matrix, &input, &mut output)?;

    if problem.properties.nonsingular {
        if assert_fields_close(
            output.get_values(), 
            &problem.source, 
            1e-5, 
            |a| a.norm()
        ).is_err() {
            println!("Problem {} is invalid:", problem.name);
            println!("Matrix: {:?}", matrix);
            println!("Vector: {:.2?}", problem.expected_solution);
            println!("Expected RHS: {:.2?}", problem.source);
            println!("Result: {:.2?}", output.get_values());
            anyhow::bail!("Problem {} is invalid.", problem.name);
        }
    }

    Ok(())
}

pub fn diagonal_system() -> MatrixProblem<1, 0> {
    MatrixProblem {
        name: "diagonal",

        diagonal: vec![
            2.0,
            4.0,
            8.0,
        ],

        neighbours: vec![],

        source: vec![
            nalgebra::SVector::<f32, 1>::new(2.0),
            nalgebra::SVector::<f32, 1>::new(8.0),
            nalgebra::SVector::<f32, 1>::new(24.0),
        ],

        expected_solution: vec![
            nalgebra::SVector::<f32, 1>::new(1.0),
            nalgebra::SVector::<f32, 1>::new(2.0),
            nalgebra::SVector::<f32, 1>::new(3.0),
        ],

        properties: MatrixProperties {
            symmetric: true,
            positive_definite: true,
            nonsingular: true,
        },
    }
}

pub fn small_spd_system() -> MatrixProblem<1, 4> {
    MatrixProblem {
        name: "small spd system",

        diagonal: vec![
            4.0,
            3.0,
            5.0,
            4.0,
        ],

        neighbours: vec![
            [(-2, 0.0), (-1, 0.0), (1, 1.0), (2, -1.0)],
            [(-1, 0.0), (0, 1.0), (2, 0.0), (3, -1.0)],
            [(0, -1.0), (1, 0.0), (3, 2.0), (4, 0.0)],
            [(1, -1.0), (2, 2.0), (4, 4.0), (5, 0.0)],
        ],

        source: vec![
            nalgebra::SVector::<f32, 1>::new(7.0),
            nalgebra::SVector::<f32, 1>::new(4.0),
            nalgebra::SVector::<f32, 1>::new(0.0),
            nalgebra::SVector::<f32, 1>::new(8.0),
        ],

        expected_solution: vec![
            nalgebra::SVector::<f32, 1>::new(1.0),
            nalgebra::SVector::<f32, 1>::new(2.0),
            nalgebra::SVector::<f32, 1>::new(-1.0),
            nalgebra::SVector::<f32, 1>::new(3.0),
        ],

        properties: MatrixProperties {
            symmetric: true,
            positive_definite: true,
            nonsingular: true,
        },
    }
}

pub fn nonsymmetric_system() -> MatrixProblem<1, 4> {
    MatrixProblem {
        name: "nonsymmetric system",

        diagonal: vec![
            4.0,
            5.0,
            6.0,
        ],

        neighbours: vec![
            [(-2, 0.0), (-1, 0.0), (1, -1.0), (2, 2.0)],
            [(-1, 0.0), (0, 1.0), (2, -1.0), (3, 0.0)],
            [(0, 2.0), (1, 3.0), (3, 0.0), (4, 0.0)],
        ],

        source: vec![
            nalgebra::SVector::<f32, 1>::new(8.0),
            nalgebra::SVector::<f32, 1>::new(8.0),
            nalgebra::SVector::<f32, 1>::new(26.0),
        ],

        expected_solution: vec![
            nalgebra::SVector::<f32, 1>::new(1.0),
            nalgebra::SVector::<f32, 1>::new(2.0),
            nalgebra::SVector::<f32, 1>::new(3.0),
        ],

        properties: MatrixProperties {
            symmetric: false,
            positive_definite: true,
            nonsingular: true,
        },
    }
}

pub fn poisson_1d(size: usize) -> MatrixProblem<1, 2> {
    let h = 1.0 / (size as f32 + 1.0);
    let h2_inv = 1.0 / (h * h);

    MatrixProblem {
        name: "poisson 1d",

        diagonal: vec![h2_inv * 2.0; size],

        neighbours: (0..size).map(|i| [(i as i32 - 1, -h2_inv), (i as i32 + 1, -h2_inv)]).collect::<Vec<[(i32, f32); 2]>>(),

        source: vec![nalgebra::SVector::<f32, 1>::new(2.0); size],

        expected_solution: (0..size).map(|i| {
            let x = (i as f32 + 1.0) * h;
            scalar!(x * (1.0 - x))
        }).collect::<Vec<SMatrix<f32, 1, 1>>>(),

        properties: MatrixProperties {
            symmetric: true,
            positive_definite: true,
            nonsingular: true,
        },
    }
}


pub fn poisson_2d(n: usize, m: usize) -> MatrixProblem<1, 4> {
    assert!(n > 0 && m > 0);

    let hx = 1.0 / (n as f32 + 1.0);
    let hy = 1.0 / (m as f32 + 1.0);

    let hx2_inv = 1.0 / (hx * hx);
    let hy2_inv = 1.0 / (hy * hy);

    let size = n * m;

    let diagonal = vec![2.0 * (hx2_inv + hy2_inv); size];

    let mut neighbours = Vec::with_capacity(size);
    let mut source = Vec::with_capacity(size);
    let mut expected_solution = Vec::with_capacity(size);

    for j in 0..m {
        for i in 0..n {
            let k = j * n + i;

            let left = if i > 0 {
                (k as i32 - 1, -hx2_inv)
            } else {
                (-1, 0.0)
            };

            let right = if i + 1 < n {
                (k as i32 + 1, -hx2_inv)
            } else {
                (-1, 0.0)
            };

            let bottom = if j > 0 {
                (k as i32 - n as i32, -hy2_inv)
            } else {
                (-1, 0.0)
            };

            let top = if j + 1 < m {
                (k as i32 + n as i32, -hy2_inv)
            } else {
                (-1, 0.0)
            };

            neighbours.push([left, right, bottom, top]);

            let x = (i as f32 + 1.0) * hx;
            let y = (j as f32 + 1.0) * hy;

            let f = 2.0 * x * (1.0 - x)
                  + 2.0 * y * (1.0 - y);

            source.push(nalgebra::SVector::<f32, 1>::new(f));

            let u = x * (1.0 - x) * y * (1.0 - y);

            expected_solution.push(
                nalgebra::SVector::<f32, 1>::new(u)
            );
        }
    }

    MatrixProblem {
        name: "poisson 2d",
        diagonal,
        neighbours,
        source,
        expected_solution,

        properties: MatrixProperties {
            symmetric: true,
            positive_definite: true,
            nonsingular: true,
        },
    }
}
