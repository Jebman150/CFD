use std::marker::PhantomData;

use nalgebra::{SMatrix, SVector};

pub mod differentiation;
pub mod arithmetic;

use crate::spaces::Dim;

pub struct Tensor<const RANK: usize, Dims> {
    _marker: PhantomData<Dims>,
}

pub type Scalar = Tensor<0, Dim<1>>;
pub type Vector<const N: usize> = Tensor<1, Dim<N>>;
pub type Matrix<const N: usize, const M: usize> = Tensor<2, (Dim<N>, Dim<M>)>;

pub trait TensorValue {
    type Dimensions;
    type Storage: Clone + Copy;
}

impl TensorValue for Scalar {
    type Dimensions = Dim<1>;
    type Storage = SVector<f32, 1>;
}

impl<const N: usize> TensorValue for Vector<N> {
    type Dimensions = Dim<N>;
    type Storage = SVector<f32, N>;
}

impl<const N: usize, const M: usize> TensorValue for Matrix<N, M> {
    type Dimensions = (Dim<N>, Dim<M>);
    type Storage = SMatrix<f32, N, M>;
}