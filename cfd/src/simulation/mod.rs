use math::{Dim, Field, HasDivergence, HasGradient, HasLaplacian, Space, TensorValue};
use nalgebra::{SMatrix, SVector};

use crate::{CellLocation, Condition, FaceLocation, Preconditioner, backend::Backend, fields::{FieldInstance, Location, PointLocation}, fv_implicit::FvMatrix, mesh::Mesh, scalar, solver::{LinearSolver, PreconditionedLinearSolver, SolveReport}};



pub struct Simulation<B: Backend> {
    pub backend: B,
}

impl<B: Backend> Simulation<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend
        }
    }

    pub fn create_cell_field<S: Space<Dimension = Dim<D>>, T, SID, const D: usize>(
        &mut self,
        mesh: &Mesh<D>,
        field: Field<S, T, SID>
    ) -> FieldInstance<B, S, T, SID, D, CellLocation>
    where 
        T: TensorValue,
        T::Storage: Default + Clone,
    {
        let size = mesh.entity_count::<CellLocation>();
        self.create_field_fixed_size::<S, T, SID, D, CellLocation>(size, field)
    }

    pub fn create_face_field<S: Space<Dimension = Dim<D>>, T, SID, const D: usize>(
        &mut self,
        mesh: &Mesh<D>,
        field: Field<S, T, SID>
    ) -> FieldInstance<B, S, T, SID, D, FaceLocation>
    where 
        T: TensorValue,
        T::Storage: Default + Clone,
    {
        let size = mesh.entity_count::<FaceLocation>();
        self.create_field_fixed_size::<S, T, SID, D, FaceLocation>(size, field)
    }

    pub fn create_vertex_field<S: Space<Dimension = Dim<D>>, T, SID, const D: usize>(
        &mut self,
        mesh: &Mesh<D>,
        field: Field<S, T, SID>
    ) -> FieldInstance<B, S, T, SID, D, PointLocation>
    where 
        T: TensorValue,
        T::Storage: Default + Clone,
    {
        let size = mesh.entity_count::<PointLocation>();
        self.create_field_fixed_size::<S, T, SID, D, PointLocation>(size, field)
    }

    pub fn create_field_fixed_size<S: Space<Dimension = Dim<D>>, T,  SID, const D: usize, A> (
        &mut self,
        size: usize,
        field: Field<S, T, SID>,
    ) -> FieldInstance<B, S, T, SID, D, A>
    where 
        T: TensorValue,
        T::Storage: Default + Clone,
        A: Location
    {
        let storage = self.backend.allocate::<T::Storage>(size);

        FieldInstance::new(
            field,
            storage
        )
    }

    pub fn add_boundary_conditions<S: Space<Dimension = Dim<D>>, T: TensorValue, SID, const D: usize, A>(
        &self,
        mesh: &Mesh<D>,
        field: &mut FieldInstance<B, S, T, SID, D, A>,
        conditions: Vec<(&str, Condition<D, T::Storage>)>
    ) {
        for (name, cond) in conditions.into_iter() {
            let Some(patch) = mesh.boundary_patches.iter().find(|p| p.name == name) else {
                tracing::warn!("Patch {} not found. Skipping boundary condition for field {:?}.", name, field.field.id);
                continue;
            };

            field.boundary_conditions.conditions.insert(patch.id, cond);
        }
    }

    pub fn fill<S: Space<Dimension = Dim<D>>, T, SID, const D: usize, A>(
        &self,
        field: &mut FieldInstance<B, S, T, SID, D, A>,
        value: T::Storage
    )
    where 
        T: TensorValue,
        T::Storage: Clone
    {
        self.backend.fill(&mut field.storage, value);
    }

    pub fn fill_func<S: Space<Dimension = Dim<D>>, T, SID, A, const D: usize, Func: Fn(SVector<f32, D>) -> T::Storage>(
        &self,
        mesh: &Mesh<D>,
        field: &mut FieldInstance<B, S, T, SID, D, A>,
        func: Func
    )
    where
        T: TensorValue,
        A: Location
    {
        self.backend.fill_func(&mut field.storage, |i| func(mesh.idx_to_coord::<A>(i)));
    }

    pub fn add<S: Space<Dimension = Dim<D>>, T, SID, const D: usize, A>(
        &self,
        a: &FieldInstance<B, S, T, SID, D, A>,
        b: &FieldInstance<B, S, T, SID, D, A>,
        out: &mut FieldInstance<B, S, T, SID, D, A>,
    )
    where 
        T: TensorValue,
        T::Storage: std::ops::Add<Output = T::Storage>
    {
        self.backend.add(&a.storage, &b.storage, &mut out.storage);
    }

    pub fn interpolate_to_faces<S: Space<Dimension = Dim<D>>, T, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &Mesh<D>,
        input: &FieldInstance<B, S, T, SID, D, CellLocation>,
        output: &mut FieldInstance<B, S, T, SID, D, FaceLocation>,
    )
    where
        T: TensorValue<Storage = SVector<f32, TD>>,
    {
        self.backend.interpolate_cell_to_face(mesh, &input.storage, &input.boundary_conditions, &mut output.storage).unwrap();
    }

    pub fn gradient<S: Space<Dimension = Dim<D>>, T, D1, D2, const D: usize, const TD: usize>(
        &self,
        mesh: &Mesh<D>,
        f: &FieldInstance<B, S, T, D1, D, CellLocation>,
        out: &mut FieldInstance<B, S, T::Output, D2, D, CellLocation>
    )
    where
        nalgebra::Const<D>: nalgebra::ToTypenum,
        T: TensorValue<Storage = SVector<f32, TD>>
            + HasGradient<S>,
        T::Output: TensorValue<Storage = SMatrix<f32, TD, D>>,
    {
        self.backend.gradient(mesh, &f.storage, &f.boundary_conditions, &mut out.storage).unwrap();
    }

    pub fn divergence<S: Space<Dimension = Dim<D>>, T, D1, D2, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        f: &FieldInstance<B, S, T, D1, D, FaceLocation>,
        out: &mut FieldInstance<B, S, T::Output, D2, D, CellLocation>
    )
    where
        nalgebra::Const<D>: nalgebra::ToTypenum,
        T: TensorValue<Storage = SVector<f32, D>>
            + HasDivergence<S>,
        T::Output: TensorValue<Storage = SMatrix<f32, 1, 1>>,
    {
        self.backend.divergence(mesh, &f.storage, &mut out.storage).unwrap();
    }

    pub fn laplacian<S: Space<Dimension = Dim<D>>, T, D1, D2, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        f: &FieldInstance<B, S, T, D1, D, CellLocation>,
        out: &mut FieldInstance<B, S, T::Output, D2, D, CellLocation>
    )
    where
        nalgebra::Const<D>: nalgebra::ToTypenum,
        T: TensorValue<Storage = SMatrix<f32, 1, 1>>
            + HasLaplacian<S>,
        T::Output: TensorValue<Storage = SMatrix<f32, 1, 1>>,
    {
        self.backend.laplacian(mesh, &f.storage, &f.boundary_conditions, &mut out.storage).unwrap();
    }

    pub fn matvec<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        matrix: &FvMatrix<B>,
        x: &FieldInstance<B, S, T, SID, D, CellLocation>,
        y: &mut FieldInstance<B, S, T, SID, D, CellLocation>
    ) {
        self.backend.matvec(
            mesh,
            matrix,
            &x.storage, 
            &mut y.storage
        ).unwrap();
    }

    pub fn create_fv_matrix<const D: usize>(
        &self,
        mesh: &Mesh<D>,
    ) -> FvMatrix<B> {
        let cells = mesh.number_of_cells();
        let faces = mesh.number_of_faces();
        FvMatrix {
            diagonal: self.backend.allocate(cells),
            upper: self.backend.allocate(faces),
            lower: self.backend.allocate(faces),
            source: self.backend.allocate(cells)
        }
    }

    pub fn clear_source(
        &self,
        matrix: &mut FvMatrix<B>
    ) {
        self.backend.fill(&mut matrix.source, scalar!(0.0));
    }

    pub fn add_implicit_diffusion<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        factor: f32,
        matrix: &mut FvMatrix<B>
    ) {
        self.backend.add_implicit_diffusion(
            mesh, 
            &phi.boundary_conditions,
            &mut matrix.diagonal,
            &mut matrix.upper,
            &mut matrix.lower,
            &mut matrix.source,
            factor
        ).unwrap();
    }

    pub fn update_source_diffusion<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        factor: f32,
        matrix: &mut FvMatrix<B>
    ) {
        self.backend.update_source_diffusion(
            mesh, 
            &phi.boundary_conditions,
            &mut matrix.source,
            factor
        ).unwrap();
    }

    pub fn add_implicit_ddt<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        dt: f32,
        matrix: &mut FvMatrix<B>
    ) {
        self.backend.add_implicit_ddt(
            mesh,
            &phi.storage, 
            &mut matrix.diagonal,
            &mut matrix.source,
            dt
        ).unwrap()
    }

    pub fn update_source_ddt<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        dt: f32,
        matrix: &mut FvMatrix<B>
    ) {
        self.backend.update_source_ddt(
            mesh,
            &phi.storage,
            &mut matrix.source,
            dt
        ).unwrap()
    }

    pub fn prepare_preconditioner<Solver, P>(
        &self,
        solver: &mut Solver,
        matrix: &FvMatrix<B>
    )
    where
        P: Preconditioner<B, SMatrix<f32, 1, 1>>,
        Solver: PreconditionedLinearSolver<B, SMatrix<f32, 1, 1>, P>
    {
        solver.prepare_precon(&self.backend, matrix).unwrap();
    }

    pub fn solve<S, T, SID, const D: usize, Solver>(
        &self,
        mesh: &Mesh<D>,
        solver: &Solver,
        matrix: &FvMatrix<B>,
        phi: &mut FieldInstance<B, S, T, SID, D, CellLocation>,
    ) -> SolveReport
    where 
        S: Space<Dimension = Dim<D>>,
        T: TensorValue<Storage = SMatrix<f32, 1, 1>>,
        Solver: LinearSolver<B, T::Storage>
    {
        solver.solve(
            &self.backend,
            mesh,
            matrix,
            &mut phi.storage
        ).unwrap()
    }
}