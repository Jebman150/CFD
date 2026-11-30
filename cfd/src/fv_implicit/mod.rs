use nalgebra::SMatrix;

use crate::backend::Backend;



pub struct FvMatrix<B: Backend> {
    // Indexed by cell indices
    // a_pp * x_p = y_p
    pub diagonal: B::Storage<f32>,

    // Indexed by face index (owner p and neighbour n)
    // a_pn * x_n = y_p
    // -> a_f * x_n = y_p
    pub upper: B::Storage<f32>,

    // Indexed by face index (owner p and neighbour n)
    // a_np * x_p = y_n
    // -> a_f * x_p = y_n
    pub lower: B::Storage<f32>,

    // Indexed by cell indices
    pub source: B::Storage<SMatrix<f32, 1, 1>>,
}

impl<B: Backend> FvMatrix<B> {
    
}