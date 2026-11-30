
mod spaces;
mod tensor;

mod constants;
mod fields;

mod expression;
mod equation;

pub use spaces::{Space, Dim, R, R1, R2, R3};

pub use tensor::{TensorValue, Tensor, Scalar, Vector, Matrix};

pub use tensor::arithmetic::*;
pub use tensor::differentiation::*;

pub use constants::Constant;
pub use fields::Field;

pub type ScalarField<D, S = R2> = Field<S, Scalar, D>;
pub type VectorField<Dims, D, S = R2> = Field<S, Tensor<1, Dims>, D>;
pub type VectorField2<D, S = R2> = Field<S, Vector<2>, D>;
pub type VectorField2T<D, S = R2> = Field<S, Matrix<1, 2>, D>;
pub type MatrixField2x2<D, S = R2> = Field<S, Matrix<2, 2>, D>;
pub type MatrixField<Dims, D, S = R2> = Field<S, Tensor<2, Dims>, D>;

pub type DimensionedScalar<D> = Constant<Scalar, D>;
pub type DimensionedVector2<D> = Constant<Vector<2>, D>;
pub type DimensionedMatrix2x2<D> = Constant<Matrix<2, 2>, D>;

pub use fields::dimensions::Dimension;

use typenum::{P3, P2, P1, Z0, N1, N2, N3};

pub type Dimensionless =
    Dimension<Z0, Z0, Z0, Z0, Z0, Z0, Z0>;

pub type Length =
    Dimension<P1, Z0, Z0, Z0, Z0, Z0, Z0>;

pub type Time =
    Dimension<Z0, Z0, P1, Z0, Z0, Z0, Z0>;

pub type Velocity =
    Dimension<P1, Z0, N1, Z0, Z0, Z0, Z0>;

pub type Acceleration =
    Dimension<P1, Z0, N2, Z0, Z0, Z0, Z0>;

pub type Force =
    Dimension<P1, P1, N2, Z0, Z0, Z0, Z0>;

pub type Area = 
    Dimension<P2, Z0, Z0, Z0, Z0, Z0, Z0>;

pub type Volume = 
    Dimension<P3, Z0, Z0, Z0, Z0, Z0, Z0>;

pub type Density = 
    Dimension<N3, P1, Z0, Z0, Z0, Z0, Z0>;

pub type Pressure = 
    Dimension<N1, P1, N2, Z0, Z0, Z0, Z0>;

pub type KinViscosity = 
    Dimension<P2, Z0, N1, Z0, Z0, Z0, Z0>;

pub type MassFlow = 
    Dimension<Z0, P1, N1, Z0, Z0, Z0, Z0>;

pub use expression::{
    Axis,
    Expr,
    ExprKind,
    Expression,
    differential_ops:: {
        grad,
        div,
        laplacian,
        ddt,
        dx,
        dxx,
        dy,
        dyy
    }
};

pub use equation::Equation;