use std::marker::PhantomData;
use std::ops::{Add, Sub};
use typenum::Integer;

use crate::{Length, Time};



// length meter, mass kilogram, time seconds, electric current ampere, temperature Kelvin (Theta), amount of substance mol, luminous intensity candela
pub struct Dimension<L, M, T, I, Th, N, J>(
    PhantomData<(L, M, T, I, Th, N, J)>
);


// Arithmetic operator traits:

pub trait DimMul<Rhs> {
    type Output;
}

pub trait DimDiv<Rhs> {
    type Output;
}

impl<L1, M1, T1, I1, Th1, N1, J1,
     L2, M2, T2, I2, Th2, N2, J2>
    DimMul<Dimension<L2, M2, T2, I2, Th2, N2, J2>>
    for Dimension<L1, M1, T1, I1, Th1, N1, J1>
where
    L1: Integer + Add<L2>,
    M1: Integer + Add<M2>,
    T1: Integer + Add<T2>,
    I1: Integer + Add<I2>,
    Th1: Integer + Add<Th2>,
    N1: Integer + Add<N2>,
    J1: Integer + Add<J2>,

    L2: Integer,
    M2: Integer,
    T2: Integer,
    I2: Integer,
    Th2: Integer,
    N2: Integer,
    J2: Integer,
{
    type Output = Dimension<
        <L1 as Add<L2>>::Output,
        <M1 as Add<M2>>::Output,
        <T1 as Add<T2>>::Output,
        <I1 as Add<I2>>::Output,
        <Th1 as Add<Th2>>::Output,
        <N1 as Add<N2>>::Output,
        <J1 as Add<J2>>::Output,
    >;
}

impl<L1, M1, T1, I1, Th1, N1, J1,
     L2, M2, T2, I2, Th2, N2, J2>
    DimDiv<Dimension<L2, M2, T2, I2, Th2, N2, J2>>
    for Dimension<L1, M1, T1, I1, Th1, N1, J1>
where
    L1: Integer + Sub<L2>,
    M1: Integer + Sub<M2>,
    T1: Integer + Sub<T2>,
    I1: Integer + Sub<I2>,
    Th1: Integer + Sub<Th2>,
    N1: Integer + Sub<N2>,
    J1: Integer + Sub<J2>,

    L2: Integer,
    M2: Integer,
    T2: Integer,
    I2: Integer,
    Th2: Integer,
    N2: Integer,
    J2: Integer,
{
    type Output = Dimension<
        <L1 as Sub<L2>>::Output,
        <M1 as Sub<M2>>::Output,
        <T1 as Sub<T2>>::Output,
        <I1 as Sub<I2>>::Output,
        <Th1 as Sub<Th2>>::Output,
        <N1 as Sub<N2>>::Output,
        <J1 as Sub<J2>>::Output,
    >;
}

// Differential operators:

pub struct X;
pub struct Y;
pub struct TimeAxis;

pub trait AxisDimension {
    type Dimension;
}

impl AxisDimension for X {
    type Dimension = Length;
}

impl AxisDimension for Y {
    type Dimension = Length;
}

impl AxisDimension for TimeAxis {
    type Dimension = Time;
}

pub trait DimDerivative<Axis> {
    type Output;
}

impl<D, A> DimDerivative<A> for D
where
    D: DimDiv<A::Dimension>,
    A: AxisDimension,
{
    type Output = <D as DimDiv<A::Dimension>>::Output;
}

pub trait DimensionDisplay {
    fn display_dimension() -> String;
}

impl<L, M, T, I, Th, N, J> DimensionDisplay for Dimension<L, M, T, I, Th, N, J>
where
    L: Integer,
    M: Integer,
    T: Integer,
    I: Integer,
    Th: Integer,
    N: Integer,
    J: Integer,
{
    fn display_dimension() -> String {
        format!(
            "L^{} M^{} T^{} I^{} Th^{} N^{} J^{}",
            L::to_i32(),
            M::to_i32(),
            T::to_i32(),
            I::to_i32(),
            Th::to_i32(),
            N::to_i32(),
            J::to_i32(),
        )
    }
}