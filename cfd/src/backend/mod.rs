use nalgebra::{SMatrix, SVector};

use crate::{Mesh, boundary_conditions::BoundaryConditions, fv_implicit::FvMatrix};



pub mod cpu;

pub trait Backend {
    type Storage<T>;
    type Variable<T>;

    fn allocate<T: Default + Clone>(
        &self,
        size: usize,
    ) -> Self::Storage<T>;

    fn allocate_like<T: Default + Clone>(
        &self,
        other: &Self::Storage<T>,
    ) -> Self::Storage<T>;

    fn allocate_var<T: Default + Clone>(
        &self,
    ) -> Self::Variable<T>;

    fn read_var<T: Clone>(
        &self,
        var: &Self::Variable<T>
    ) -> T;

    fn divide_vars<T>(
        &self,
        a: &Self::Variable<T>,
        b: &Self::Variable<T>,
        out: &mut Self::Variable<T>,
    )
    where 
        T: Copy + std::ops::Div<Output = T>;

    fn get_size<T>(
        &self,
        storage: &Self::Storage<T>
    ) -> usize;

    fn fill<T: Clone>(
        &self,
        storage: &mut Self::Storage<T>,
        value: T,
    );

    fn fill_func<T, Func: Fn(usize) -> T>(
        &self,
        field: &mut Self::Storage<T>,
        func: Func
    );

    fn copy<T: Clone>(
        &self,
        source: &Self::Storage<T>,
        destination: &mut Self::Storage<T>,
    );

    fn add<T>(
        &self,
        a: &Self::Storage<T>,
        b: &Self::Storage<T>,
        out: &mut Self::Storage<T>,
    )
    where 
        T: Copy + std::ops::Add<Output = T>;

    // Performs y_i = y_i + a * x_i
    fn axpy<T, S>(
        &self,
        y: &mut Self::Storage<T>,
        x: &Self::Storage<T>,
        a: &S
    )
    where 
        T: Copy + std::ops::AddAssign + std::ops::Mul<S, Output = T>,
        S: Copy;

    // Performs y_i = a * y_i + x_i
    fn xpay<T, S>(
        &self,
        y: &mut Self::Storage<T>,
        x: &Self::Storage<T>,
        a: &S
    )
    where 
        T: Copy + std::ops::Mul<S, Output = T> + std::ops::Add<Output = T>,
        S: Copy;


    fn scale<T, S>(
        &self,
        y: &mut Self::Storage<T>,
        a: &S
    )
    where
        T: Copy + std::ops::MulAssign<S>,
        S: Copy;

    fn dot<T>(
        &self,
        x: &Self::Storage<T>,
        y: &Self::Storage<T>,
        // xty: &mut Self::Variable<S>,
    ) -> anyhow::Result<T>
    where
        T: Copy + std::ops::Mul<Output = T> + std::iter::Sum;

    fn divide_assign_elementwise<T, S>(
        &self,
        x: &mut Self::Storage<T>,
        d: &Self::Storage<S>,
    )
    where 
        T: std::ops::DivAssign<S>,
        S: Copy;

    fn mul_elementwise<T, S>(
        &self,
        a: &Self::Storage<T>,
        m: &Self::Storage<S>,
        out: &mut Self::Storage<T>,
    )
    where 
        T: Copy + std::ops::Mul<S, Output = T>,
        S: Copy;

    fn interpolate_cell_to_face<const D: usize, const TD: usize>(
        &self,
        mesh: &Mesh<D>,
        f: &Self::Storage<SVector<f32, TD>>,
        boundary_conditions: &BoundaryConditions<D, SVector<f32, TD>>,
        out: &mut Self::Storage<SVector<f32, TD>>,
    ) -> anyhow::Result<()>;

    fn gradient<const D: usize, const TD: usize>(
        &self,
        mesh: &Mesh<D>,
        f: &Self::Storage<SVector<f32, TD>>,
        boundary_conditions: &BoundaryConditions<D, SVector<f32, TD>>,
        out: &mut Self::Storage<SMatrix<f32, TD, D>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum;

    fn divergence<const D: usize>(
        &self,
        mesh: &Mesh<D>,
        f: &Self::Storage<SVector<f32, D>>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum;

    fn laplacian<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        f: &Self::Storage<SMatrix<f32, 1, 1>>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, 1, 1>>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum;

    fn add_implicit_diffusion<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, 1, 1>>,
        diag: &mut Self::Storage<f32>,
        upper: &mut Self::Storage<f32>,
        lower: &mut Self::Storage<f32>,
        source: &mut Self::Storage<SMatrix<f32, 1, 1>>,
        factor: f32
    ) -> anyhow::Result<()>;

    fn update_source_diffusion<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, 1, 1>>,
        source: &mut Self::Storage<SMatrix<f32, 1, 1>>,
        factor: f32
    ) -> anyhow::Result<()>;

    fn add_implicit_ddt<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        phi: &Self::Storage<SMatrix<f32, 1, 1>>,
        diag: &mut Self::Storage<f32>,
        source: &mut Self::Storage<SMatrix<f32, 1, 1>>,
        dt: f32,
    ) -> anyhow::Result<()>;

    fn update_source_ddt<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        phi: &Self::Storage<SMatrix<f32, 1, 1>>,
        source: &mut Self::Storage<SMatrix<f32, 1, 1>>,
        dt: f32,
    ) -> anyhow::Result<()>;

    fn matvec<const D: usize>(
        &self,
        mesh: &Mesh<D>,
        matrix: &FvMatrix<Self>,
        x: &Self::Storage<SMatrix<f32, 1, 1>>,
        y: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        Self: Sized;
}