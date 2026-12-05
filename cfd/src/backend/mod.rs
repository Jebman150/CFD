use nalgebra::{SMatrix, SVector};

use crate::{BlockEllMatrix, Mesh, PackedMesh, fields::boundary::BoundaryConditions};



pub mod cpu;

pub trait BackendStorage {
    type Storage<T>;
    type Variable<T>;
}

pub trait Backend:
    FieldOperations
    + LinearAlgebraOperations
    + SparseOperations
    + FvcOperations
    + FvmOperations
{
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
    
    fn update_ghost_cells<T, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        phi: &Self::Storage<T>,
        ghost_cells: &mut Self::Storage<T>,
        boundary_conditions: &BoundaryConditions<D, T>
    ) -> anyhow::Result<()>
    where
        T: Copy + std::ops::Mul<f32, Output = T> + std::ops::Sub<Output = T>;
}

pub trait FieldOperations: BackendStorage {
    fn allocate<T: Default + Clone>(
        &self,
        size: usize,
    ) -> Self::Storage<T>;

    fn allocate_with<T: Clone>(
        &self,
        size: usize,
        value: T
    ) -> Self::Storage<T>;

    fn upload<T: Clone>(
        &self,
        values: &[T],
    ) -> Self::Storage<T>;

    fn download<T: Clone>(
        &self,
        storage: &Self::Storage<T>,
    ) -> Vec<T>;

    fn allocate_like<T: Default + Clone>(
        &self,
        other: &Self::Storage<T>,
    ) -> Self::Storage<T>;

    fn allocate_with_like<T: Clone>(
        &self,
        other: &Self::Storage<T>,
        value: T
    ) -> Self::Storage<T>;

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
}

pub trait LinearAlgebraOperations: BackendStorage {
    fn add<T>(
        &self,
        a: &Self::Storage<T>,
        b: &Self::Storage<T>,
        out: &mut Self::Storage<T>,
    )
    where 
        T: Copy + std::ops::Add<Output = T>;

    fn div<T, D>(
        &self,
        a: &Self::Storage<T>,
        b: &Self::Storage<D>,
        out: &mut Self::Storage<T>,
    )
    where 
        T: Copy + std::ops::Div<D, Output = T>,
        D: Copy;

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

    fn dot<const TD: usize>(
        &self,
        x: &Self::Storage<SMatrix<f32, TD, 1>>,
        y: &Self::Storage<SMatrix<f32, TD, 1>>,
        // xty: &mut Self::Variable<S>,
    ) -> anyhow::Result<f32>;

    fn transpose<const N: usize, const M: usize>(
        &self,
        a: &Self::Storage<SMatrix<f32, N, M>>,
        b: &mut Self::Storage<SMatrix<f32, M, N>>
    );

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

    fn reciprocal(
        &self,
        diag: &Self::Storage<f32>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    );
}

pub trait SparseOperations: BackendStorage {
    fn matvec<const TD: usize>(
        &self,
        matrix: &BlockEllMatrix<Self, TD>,
        x: &Self::Storage<SMatrix<f32, TD, 1>>,
        y: &mut Self::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<()>
    where
        Self: Sized;

    fn matvec_transpose<const TD: usize>(
        &self,
        matrix: &BlockEllMatrix<Self, TD>,
        x: &Self::Storage<SMatrix<f32, TD, 1>>,
        y: &mut Self::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<()>
    where
        Self: Sized;
}

pub trait FvcOperations: BackendStorage
where 
    Self: Sized
{
    fn interpolate_cell_to_face<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        f: &Self::Storage<SVector<f32, TD>>,
        ghost_cells: &Self::Storage<SVector<f32, TD>>,
        out: &mut Self::Storage<SVector<f32, TD>>,
    ) -> anyhow::Result<()>;

    fn gradient<const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<Self, D>,
        f: &Self::Storage<SVector<f32, TD>>,
        ghost_cells: &Self::Storage<SVector<f32, TD>>,
        patch_types: &Self::Storage<u8>,
        out: &mut Self::Storage<SMatrix<f32, TD, D>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum;

    fn divergence<const D: usize>(
        &self,
        mesh: &PackedMesh<Self, D>,
        f: &Self::Storage<SVector<f32, D>>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum;

    fn laplacian<const D: usize>(
        &self,
        mesh: &PackedMesh<Self, D>,
        f: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, 1, 1>>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum;

    fn face_flux<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        v: &Self::Storage<SVector<f32, D>>,
        flux: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum;

    fn correct_face_flux<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        correction: &Self::Storage<SVector<f32, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, 1, 1>>,
        factor: &Self::Storage<SMatrix<f32, 1, 1>>,
        flux: &mut Self::Storage<SMatrix<f32, 1, 1>>
    ) -> anyhow::Result<()>;
}

pub trait FvmOperations: BackendStorage
where
    Self: Sized
{
    fn add_implicit_diffusion<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        factor: f32
    ) -> anyhow::Result<()>;

    fn update_source_diffusion<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: f32
    ) -> anyhow::Result<()>;

    fn add_implicit_diffusion_field_factor<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        factor: &Self::Storage<SMatrix<f32, 1, 1>>
    ) -> anyhow::Result<()>;

    fn update_source_diffusion_field_factor<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: &Self::Storage<SMatrix<f32, 1, 1>>
    ) -> anyhow::Result<()>;

    fn add_implicit_convection<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        flux: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        matrix: &mut BlockEllMatrix<Self, TD>,
    ) -> anyhow::Result<()>;

    fn update_source_convection<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        flux: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>
    ) -> anyhow::Result<()>;

    fn add_implicit_ddt<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        phi: &Self::Storage<SMatrix<f32, TD, 1>>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        dt: f32,
    ) -> anyhow::Result<()>;

    fn update_source_ddt<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        phi: &Self::Storage<SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        dt: f32,
    ) -> anyhow::Result<()>;

    fn add_source<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        field: &Self::Storage<SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: f32,
    ) -> anyhow::Result<()>;

    fn add_div_source<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        field: &Self::Storage<SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: f32,
    ) -> anyhow::Result<()>;

    fn add_anchor_value<const TD: usize>(
        &self,
        matrix: &mut BlockEllMatrix<Self, TD>,
        value: SMatrix<f32, TD, 1>,
    );
}