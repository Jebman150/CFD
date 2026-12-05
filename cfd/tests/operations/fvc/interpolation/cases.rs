use cfd::scalar;
use function_name::named;
use nalgebra::{SMatrix, SVector};

use crate::operations::common::analytical::*;



pub struct InterpolationCase<const D: usize, const TD: usize> {
    pub name: &'static str,

    pub field: Vec<SVector<f32, TD>>,
    pub ghost_cells: Vec<SVector<f32, TD>>,

    pub expected: Vec<SVector<f32, TD>>,

    pub tolerance: f32,
}

#[named]
pub fn constant_scalar_interpolation_case() -> InterpolationCase<1, 1> {
    InterpolationCase {
        name: function_name!(),
        field: vec![scalar!(2.0); 16],
        ghost_cells: vec![scalar!(2.0); 2],
        expected: vec![scalar!(2.0); 17],
        tolerance: 1e-6
    }
}

#[named]
pub fn linear_scalar_interpolation_case() -> InterpolationCase<1, 1> {
    InterpolationCase {
        name: function_name!(),
        field: (0..16).into_iter().map(|i| scalar!(linear_1d(cell(i, 16)))).collect(),
        ghost_cells: vec![scalar!(linear_1d(cell(-1, 16))), scalar!(linear_1d(cell(16, 16)))],
        expected: (0..17).into_iter().map(|i| scalar!(linear_1d(face(i, 16)))).collect(),
        tolerance: 1e-6
    }
}

#[named]
pub fn constant_vector_interpolation_case() -> InterpolationCase<2, 2> {
    InterpolationCase {
        name: function_name!(),
        field: vec![SMatrix::<f32, 2, 1>::new(3.0, 2.0); 16*16],
        ghost_cells: vec![SMatrix::<f32, 2, 1>::new(3.0, 2.0); 16*4],
        expected: vec![SMatrix::<f32, 2, 1>::new(3.0, 2.0); 17*17],
        tolerance: 1e-6
    }
}

/*
#[named]
pub fn linear_vector_interpolation_case() -> InterpolationCase<2, 2> {
    InterpolationCase {
        name: function_name!(),
        field: (0..16).into_iter().zip((0..16).into_iter()).map(|(i, j)| 
            SMatrix::<f32, 2, 1>::new(
                linear_2d(cell(i, 16), cell(j, 16)), 
                linear_2d(cell(j, 16), cell(i, 16))
            )).collect(),
        ghost_cells: vec![scalar!(linear_1d(cell(-1, 16))), scalar!(linear_1d(cell(16, 16)))],
        expected: (0..17).into_iter().map(|i| scalar!(linear_1d(face(i, 16)))).collect(),
        tolerance: 1e-6
    }
}
    */