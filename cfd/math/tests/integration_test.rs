use rstest::rstest;

use math::*;
use typenum::{N1, P2, Z0};

#[rstest]
fn test_heat_equation_1d() {
    let u = ScalarField::<Velocity, R1>::new("U");
    let alpha = DimensionedScalar::<Dimension<P2, Z0, N1, Z0, Z0, Z0, Z0>>::new("alpha");

    let equation = Equation::new(
        ddt(u.expr()),
        alpha.expr() * dxx(u.expr())
    );

    assert!(matches!(
        *equation.lhs.get_inner(),
        ExprKind::Derivative {
            axis: Axis::Time,
            order: 1,
            ..
        }
    ));

    assert!(matches!(
        *equation.rhs.get_inner(),
        ExprKind::Mul(_, _)
    ));

    println!("{equation}");
}

#[rstest]
fn test_viscosity_2d() {
    let u = VectorField2::<Velocity>::new("U");
    let nu = DimensionedScalar::<KinViscosity>::new("nu");

    println!("Dim of dx(U): {}", dx(u.expr()).print_dim());

    let equation = Equation::new(
        ddt(u.expr()) + grad(u.expr()) * u.expr(),
        nu.expr() * laplacian(u.expr())
    );

    assert!(matches!(
        *equation.lhs.get_inner(),
        ExprKind::Add(_, _)
    ));

    assert!(matches!(
        *equation.rhs.get_inner(),
        ExprKind::Mul(_, _)
    ));

    println!("{equation}");
}