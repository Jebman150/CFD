use cfd::{Backend, BlockEllMatrix, MATRIX_INVALID_IDX};
use nalgebra::SMatrix;

pub struct MatrixProblem<const D: usize, const K: usize> {
    pub name: &'static str,

    pub diagonal: Vec<f32>,
    pub neighbours: Vec<[(i32, f32); K]>,

    pub source: Vec<SMatrix<f32, D, 1>>,

    // Known analytical solution
    pub expected_solution: Vec<SMatrix<f32, D, 1>>,

    // Properties of the mathematical problem
    pub properties: MatrixProperties,
}

#[derive(Debug)]
pub struct MatrixProperties {
    pub symmetric: bool,
    pub positive_definite: bool,
    pub nonsingular: bool,
}

// tests/common/matrix.rs

pub fn materialize<B, const D: usize, const K: usize>(
    problem: &MatrixProblem<D, K>,
    backend: &B,
) -> BlockEllMatrix<B, D>
where
    B: Backend,
{
    let cell_num = problem.diagonal.len();

    let mut values = vec![0.0; cell_num * (K + 1)];
    let mut col_indices = vec![MATRIX_INVALID_IDX; cell_num * (K + 1)];
    for (i, d) in problem.diagonal.iter().enumerate() {
        values[i] = *d;
        col_indices[i] = i as u32;
    }

    for (i, cell_neighbours) in problem.neighbours.iter().enumerate() {
        for (k, (idx, value)) in cell_neighbours.iter().enumerate() {
            if *idx >= 0 && *idx < cell_num as i32 {
                values[(k + 1) * cell_num + i] = *value;
                col_indices[(k + 1) * cell_num + i] = *idx as u32;
            } else {
                values[(k + 1) * cell_num + i] = 0.0;
                col_indices[(k + 1) * cell_num + i] = MATRIX_INVALID_IDX;
            }
        }
    }

    BlockEllMatrix {
        num_cells: problem.diagonal.len(),
        max_neighbors: K + 1,
        col_indices: backend.upload(&col_indices),
        values: backend.upload(&values),
        source: backend.upload(&problem.source),
    }
}