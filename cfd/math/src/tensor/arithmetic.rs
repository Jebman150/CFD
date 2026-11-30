use crate::{Matrix, Scalar, Vector};

// Arithmetic operator traits:

pub trait HasMul<T> {
    type Output;
}

pub trait HasAdd<T> {
    type Output;
}

pub trait HasSub<T> {
    type Output;
}

pub trait HasDiv<T> {
    type Output;
}

// Valid arithmetic operators:

impl<const N: usize> HasMul<Vector<N>> for Vector<N> {
    type Output = Scalar;
}

impl<const N: usize, const M: usize> HasMul<Vector<N>> for Matrix<N, M> {
    type Output = Vector<N>;
}

impl<const N: usize> HasMul<Scalar> for Vector<N> {
    type Output = Vector<N>;
}

impl<const N: usize> HasMul<Vector<N>> for Scalar {
    type Output = Vector<N>;
}

impl HasMul<Scalar> for Scalar {
    type Output = Scalar;
}

impl HasAdd<Scalar> for Scalar {
    type Output = Scalar;
}

impl<const N: usize> HasAdd<Vector<N>> for Vector<N> {
    type Output = Vector<N>;
}

impl<const N: usize, const M: usize> HasAdd<Matrix<N, M>> for Matrix<N, M> {
    type Output = Matrix<N, M>;
}

impl HasSub<Scalar> for Scalar {
    type Output = Scalar;
}

impl<const N: usize> HasSub<Vector<N>> for Vector<N> {
    type Output = Vector<N>;
}

impl<const N: usize, const M: usize> HasSub<Matrix<N, M>> for Matrix<N, M> {
    type Output = Matrix<N, M>;
}

impl HasDiv<Scalar> for Scalar {
    type Output = Scalar;
}