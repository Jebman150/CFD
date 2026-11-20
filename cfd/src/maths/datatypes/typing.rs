#[derive(Debug, Clone, Copy)]
pub struct Scalar;
#[derive(Debug, Clone, Copy)]
pub struct Vector;
#[derive(Debug, Clone, Copy)]
pub struct Matrix;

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

// Valid arithmetic operators:

impl HasMul<Vector> for Vector {
    type Output = Scalar;
}

impl HasMul<Vector> for Matrix {
    type Output = Vector;
}

impl HasMul<Scalar> for Vector {
    type Output = Vector;
}

impl HasAdd<Scalar> for Scalar {
    type Output = Scalar;
}

impl HasAdd<Vector> for Vector {
    type Output = Vector;
}

impl HasAdd<Matrix> for Matrix {
    type Output = Matrix;
}

impl HasSub<Scalar> for Scalar {
    type Output = Scalar;
}

impl HasSub<Vector> for Vector {
    type Output = Vector;
}

impl HasSub<Matrix> for Matrix {
    type Output = Matrix;
}

// Differential operators:

pub trait HasGradient {
    type Output;
}

pub trait HasDivergence {
    type Output;
}

pub trait HasLaplacian {
    type Output;
}

impl HasGradient for Scalar {
    type Output = Vector;
}

impl HasGradient for Vector {
    type Output = Matrix;
}

impl HasDivergence for Vector {
    type Output = Scalar;
}

impl HasLaplacian for Scalar {
    type Output = Scalar;
}

impl HasLaplacian for Vector {
    type Output = Vector;
}

impl HasLaplacian for Matrix {
    type Output = Matrix;
}