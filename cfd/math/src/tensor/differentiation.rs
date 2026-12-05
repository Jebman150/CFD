use crate::{R1, Tensor, spaces::{Dim, Space}};

pub trait HasGradient<Domain: Space> {
    type Output;
}

pub trait HasDivergence<Domain: Space> {
    type Output;
}

pub trait HasLaplacian<Domain: Space> {
    type Output;
}

// Scalar -> Vector
impl<Domain: Space> HasGradient<Domain> for Tensor<0, Dim<1>> {
    type Output = Tensor<2, (Dim<1>, Domain::Dimension)>;
}

// Vector -> Matrix
impl<N, Domain: Space> HasGradient<Domain> for Tensor<1, N> {
    type Output = Tensor<2, (Domain::Dimension, N)>;
}

// Vector -> Scalar
impl<N, Domain: Space> HasDivergence<Domain> for Tensor<1, N> {
    type Output = Tensor<0, Dim<1>>;
}

// Scalar -> Scalar in R1
impl HasDivergence<R1> for Tensor<0, Dim<1>> {
    type Output = Tensor<0, Dim<1>>;
}

// Preserve dimensions
impl<Domain: Space, const R: usize, Dims> HasLaplacian<Domain> for Tensor<R, Dims> {
    type Output = Tensor<R, Dims>;
}