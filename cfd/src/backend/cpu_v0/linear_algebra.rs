use nalgebra::SMatrix;

use crate::{CPUBackendV0, backend::LinearAlgebraOperations, scalar};



impl LinearAlgebraOperations for CPUBackendV0 {
    fn add<T>(
        &self,
        a: &Self::Storage<T>,
        b: &Self::Storage<T>,
        out: &mut Self::Storage<T>,
    )
    where 
        T: Copy + std::ops::Add<Output = T>
    {
        for ((a, b), result) in a.values
            .iter()
            .zip(&b.values)
            .zip(&mut out.values)
        {
            *result = *a + *b;
        }
    }

    fn div<T, D>(
        &self,
        a: &Self::Storage<T>,
        b: &Self::Storage<D>,
        out: &mut Self::Storage<T>,
    )
    where 
        T: Copy + std::ops::Div<D, Output = T>,
        D: Copy
    {
        for ((a, b), result) in a.values
            .iter()
            .zip(&b.values)
            .zip(&mut out.values)
        {
            *result = *a / *b;
        }
    }

    fn axpy<T, S>(
        &self,
        y: &mut Self::Storage<T>,
        x: &Self::Storage<T>,
        a: &S
    )
    where 
        T: Copy + std::ops::AddAssign + std::ops::Mul<S, Output = T>,
        S: Copy
    {
        for (y, x) in y.values.iter_mut().zip(x.values.iter()) {
            *y += *x * *a;
        }
    }

    fn xpay<T, S>(
        &self,
        y: &mut Self::Storage<T>,
        x: &Self::Storage<T>,
        a: &S
    )
    where 
        T: Copy + std::ops::Mul<S, Output = T> + std::ops::Add<Output = T>,
        S: Copy
    {
        for (y, x) in y.values.iter_mut().zip(x.values.iter()) {
            *y = *x + *y * *a;
        }
    }

    fn scale<T, S>(
        &self,
        y: &mut Self::Storage<T>,
        a: &S
    )
    where 
        T: Copy + std::ops::MulAssign<S>,
        S: Copy
    {
        for y in y.values.iter_mut() {
            *y *= *a;
        }
    }

    fn dot<const TD: usize>(
        &self,
        x: &Self::Storage<SMatrix<f32, TD, 1>>,
        y: &Self::Storage<SMatrix<f32, TD, 1>>,
        // xty: &mut Self::Variable<S>,
    ) -> anyhow::Result<f32>
    {
        Ok(x.values.iter().zip(y.values.iter()).map(|(x, y)| x.dot(y)).sum())
    }

    fn transpose<const N: usize, const M: usize>(
        &self,
        a: &Self::Storage<SMatrix<f32, N, M>>,
        b: &mut Self::Storage<SMatrix<f32, M, N>>
    )
    {
        for (a, b) in a.values.iter().zip(b.values.iter_mut()) {
            *b = a.transpose();
        }
    }

    fn divide_assign_elementwise<T, S>(
        &self,
        x: &mut Self::Storage<T>,
        d: &Self::Storage<S>,
    )
    where 
        T: std::ops::DivAssign<S>,
        S: Copy
    {
        for (x, d) in x.values.iter_mut().zip(d.values.iter()) {
            *x /= *d;
        }
    }

    fn mul_elementwise<T, S>(
        &self,
        a: &Self::Storage<T>,
        m: &Self::Storage<S>,
        out: &mut Self::Storage<T>,
    )
    where 
        T: Copy + std::ops::Mul<S, Output = T>,
        S: Copy
    {
        for (x, (a, m)) in out.values.iter_mut().zip(a.values.iter().zip(m.values.iter())) {
            *x = *a * *m;
        }
    }
    
    fn reciprocal(
        &self,
        diag: &Self::Storage<f32>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) {
        for (d, o) in diag.values.iter().zip(out.values.iter_mut()) {
            *o = scalar!(1.0 / *d);
        }
    }

    
}