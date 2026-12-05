use math::{Dim, Dimensionless, Field, HasDivergence, HasGradient, HasLaplacian, Space, TensorValue};
use nalgebra::{SMatrix, SVector};

use crate::{BlockEllMatrix, CellLocation, Condition, FaceLocation, PackedMesh, Preconditioner, backend::Backend, fields::{FieldInstance, Location, PointLocation}, fv_implicit::MATRIX_INVALID_IDX, mesh::Mesh, scalar, solver::{LinearSolver, PreconditionedLinearSolver, SolveReport}};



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

    pub fn add_boundary_conditions<S, T, SID, const D: usize, A>(
        &self,
        mesh: &Mesh<D>,
        field: &mut FieldInstance<B, S, T, SID, D, A>,
        conditions: Vec<(&str, Condition<D, T::Storage>)>,
    )
    where 
        S: Space<Dimension = Dim<D>>,
        T: TensorValue,
        T::Storage: Default + std::ops::Mul<f32, Output = T::Storage> + std::ops::Sub<Output = T::Storage>,
        A: Location
    {
        let mut ghost_cells = self.backend.allocate::<T::Storage>(mesh.ghost_entity_count::<A>());
        let mut patch_types = vec![0; mesh.boundary_patches.len()];
        for (name, cond) in conditions.into_iter() {
            let Some(patch) = mesh.boundary_patches.iter().find(|p| p.name == name) else {
                tracing::warn!("Patch {} not found. Skipping boundary condition for field {:?}.", name, field.field.id);
                continue;
            };

            let index = mesh.patch_indices.get(&patch.id).unwrap();
            patch_types[*index] = cond.to_u8();
            field.boundary_conditions.conditions.insert(patch.id, cond);
        }
        let patch_types = self.backend.upload(&patch_types);
        self.backend.update_ghost_cells(mesh, &field.storage, &mut ghost_cells, &field.boundary_conditions).unwrap();
        field.ghost_cells = Some(ghost_cells);
        field.patch_types = Some(patch_types);
    }

    pub fn update_boundary_conditions<S, T, SID, const D: usize, A>(
        &self,
        mesh: &Mesh<D>,
        field: &mut FieldInstance<B, S, T, SID, D, A>,
    )
    where 
        S: Space<Dimension = Dim<D>>,
        T: TensorValue,
        T::Storage: Default + std::ops::Mul<f32, Output = T::Storage> + std::ops::Sub<Output = T::Storage>,
        A: Location
    {
        let Some(ghost_cells) = field.ghost_cells.as_mut() else {
            panic!("Missing boundary cells for update!");
        };
        self.backend.update_ghost_cells(mesh, &field.storage, ghost_cells, &field.boundary_conditions).unwrap();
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

    pub fn mul_elementwise<S: Space<Dimension = Dim<D>>, T, T2, D1, D2, D3, const D: usize, A>(
        &self,
        a: &FieldInstance<B, S, T, D1, D, A>,
        b: &FieldInstance<B, S, T2, D2, D, A>,
        out: &mut FieldInstance<B, S, T, D3, D, A>,
    )
    where 
        T: TensorValue,
        T2: TensorValue,
        T::Storage: std::ops::Mul<T2::Storage, Output = T::Storage>
    {
        self.backend.mul_elementwise(&a.storage, &b.storage, &mut out.storage);
    }

    pub fn axpy<S: Space<Dimension = Dim<D>>, T, D1, D2, const D: usize, A>(
        &self,
        a: &mut FieldInstance<B, S, T, D1, D, A>,
        b: &FieldInstance<B, S, T, D2, D, A>,
        factor: f32,
    )
    where 
        T: TensorValue,
        T::Storage: std::ops::AddAssign + std::ops::Mul<f32, Output = T::Storage>
    {
        self.backend.axpy(&mut a.storage, &b.storage, &factor);
    }

    /// Transposes each element in the field
    pub fn transpose<S: Space<Dimension = Dim<D>>, T1, T2, SID, const D: usize, A, const N: usize, const M: usize>(
        &self,
        a: &FieldInstance<B, S, T1, SID, D, A>,
        transpose: &mut FieldInstance<B, S, T2, SID, D, A>
    )
    where
        S: Space<Dimension = Dim<D>>,
        T1: TensorValue<Storage = SMatrix<f32, N, M>>,
        T2: TensorValue<Storage = SMatrix<f32, M, N>>
    {
        self.backend.transpose(&a.storage, &mut transpose.storage);
    }

    pub fn interpolate_to_faces<S: Space<Dimension = Dim<D>>, T, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        input: &FieldInstance<B, S, T, SID, D, CellLocation>,
        output: &mut FieldInstance<B, S, T, SID, D, FaceLocation>,
    )
    where
        T: TensorValue<Storage = SVector<f32, TD>>,
    {
        self.backend.interpolate_cell_to_face(mesh, &input.storage, input.get_ghost_cells(), &mut output.storage).unwrap();
    }

    pub fn gradient<S: Space<Dimension = Dim<D>>, T, D1, D2, const D: usize, const TD: usize>(
            &self,
            mesh: &PackedMesh<B, D>,
            phi: &FieldInstance<B, S, T, D1, D, CellLocation>,
            out: &mut FieldInstance<B, S, T::Output, D2, D, CellLocation>
        )
        where
            nalgebra::Const<D>: nalgebra::ToTypenum,
            T: TensorValue<Storage = SVector<f32, TD>>
                + HasGradient<S>,
            T::Output: TensorValue<Storage = SMatrix<f32, TD, D>>,
        {
            self.backend.gradient(mesh, &phi.storage, phi.get_ghost_cells(), &phi.get_patch_types(), &mut out.storage).unwrap();
        }

    pub fn divergence<S: Space<Dimension = Dim<D>>, T, D1, D2, const D: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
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
        mesh: &PackedMesh<B, D>,
        phi: &FieldInstance<B, S, T, D1, D, CellLocation>,
        out: &mut FieldInstance<B, S, T::Output, D2, D, CellLocation>
    )
    where
        nalgebra::Const<D>: nalgebra::ToTypenum,
        T: TensorValue<Storage = SMatrix<f32, 1, 1>>
            + HasLaplacian<S>,
        T::Output: TensorValue<Storage = SMatrix<f32, 1, 1>>,
    {
        self.backend.laplacian(mesh, &phi.storage, phi.get_ghost_cells(), &mut out.storage).unwrap();
    }

    pub fn face_flux<S: Space<Dimension = Dim<D>>, T, D1, D2, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        v: &FieldInstance<B, S, T, D1, D, FaceLocation>,
        flux: &mut FieldInstance<B, S, T::Output, D2, D, FaceLocation>
    )
    where
        nalgebra::Const<D>: nalgebra::ToTypenum,
        T: TensorValue<Storage = SVector<f32, D>>
            + HasDivergence<S>,
        T::Output: TensorValue<Storage = SMatrix<f32, 1, 1>>,
    {
        self.backend.face_flux(mesh, &v.storage, &mut flux.storage).unwrap();
    }

    pub fn matvec<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        matrix: &BlockEllMatrix<B, TD>,
        x: &FieldInstance<B, S, T, SID, D, CellLocation>,
        y: &mut FieldInstance<B, S, T, SID, D, CellLocation>
    ) {
        self.backend.matvec(
            matrix,
            &x.storage, 
            &mut y.storage
        ).unwrap();
    }

    pub fn create_matrix<const D: usize, const TD: usize>(
        &self,
        mesh: &Mesh<D>,
    ) -> BlockEllMatrix<B, TD> {
        let cells = mesh.number_of_cells();
        let neighbours_per_cell = D*2;
        BlockEllMatrix {
            source: self.backend.allocate_with(cells, SMatrix::<f32, TD, 1>::zeros()),
            num_cells: cells,
            max_neighbors: 1 + neighbours_per_cell,
            col_indices: self.backend.allocate_with(cells * (1 + neighbours_per_cell), MATRIX_INVALID_IDX),
            values: self.backend.allocate(cells * (1 + neighbours_per_cell)),
        }
    }

    pub fn clear_source<const TD: usize>(
        &self,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.fill(&mut matrix.source, SMatrix::<f32, TD, 1>::zeros());
    }

    /// Adds the matrix contribution for implicit diffusion operation:
    /// \nabla \cdot phi = 0
    /// with integrated boundary conditions in the source
    pub fn add_implicit_diffusion<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        factor: f32,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.add_implicit_diffusion(
            mesh, 
            phi.get_ghost_cells(),
            &phi.get_patch_types(),
            matrix,
            factor
        ).unwrap();
    }

    pub fn update_source_diffusion<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        factor: f32,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.update_source_diffusion(
            mesh, 
            phi.get_ghost_cells(),
            &phi.get_patch_types(),
            &mut matrix.source,
            factor
        ).unwrap();
    }

    pub fn add_implicit_diffusion_field_factor<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, T2: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        factor: &FieldInstance<B, S, T2, Dimensionless, D, FaceLocation>,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.add_implicit_diffusion_field_factor(
            mesh, 
            phi.get_ghost_cells(),
            &phi.get_patch_types(),
            matrix,
            &factor.storage
        ).unwrap();
    }

    pub fn update_source_diffusion_field_factor<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, T2: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        factor: &FieldInstance<B, S, T2, Dimensionless, D, FaceLocation>,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.update_source_diffusion_field_factor(
            mesh, 
            phi.get_ghost_cells(),
            &phi.get_patch_types(),
            &mut matrix.source,
            &factor.storage
        ).unwrap();
    }

    pub fn add_implicit_convection<S, T, F, D1, D2, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        flux: &FieldInstance<B, S, F, D1, D, FaceLocation>,
        phi: &FieldInstance<B, S, T, D2, D, CellLocation>,
        matrix: &mut BlockEllMatrix<B, TD>
    )
    where
        S: Space<Dimension = Dim<D>>,
        T: TensorValue<Storage = SMatrix<f32, TD, 1>>,
        F: TensorValue<Storage = SMatrix<f32, 1, 1>>,
    {
        self.backend.add_implicit_convection(
            mesh,
            &flux.storage,
            phi.get_ghost_cells(),
            &phi.get_patch_types(),
            matrix
        ).unwrap();
    }

    pub fn update_source_convection<S, T, F, D1, D2, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        flux: &FieldInstance<B, S, F, D1, D, FaceLocation>,
        phi: &FieldInstance<B, S, T, D2, D, CellLocation>,
        matrix: &mut BlockEllMatrix<B, TD>
    )
    where
        S: Space<Dimension = Dim<D>>,
        T: TensorValue<Storage = SMatrix<f32, TD, 1>>,
        F: TensorValue<Storage = SMatrix<f32, 1, 1>>,
    {
        self.backend.update_source_convection(
            mesh, 
            &flux.storage,
            phi.get_ghost_cells(),
            &phi.get_patch_types(),
            &mut matrix.source,
        ).unwrap();
    }

    pub fn add_implicit_ddt<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        dt: f32,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.add_implicit_ddt(
            mesh,
            &phi.storage, 
            matrix,
            dt
        ).unwrap()
    }

    pub fn update_source_ddt<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &PackedMesh<B, D>,
        phi: &FieldInstance<B, S, T, SID, D, CellLocation>,
        dt: f32,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.update_source_ddt(
            mesh,
            &phi.storage,
            &mut matrix.source,
            dt
        ).unwrap()
    }

    pub fn add_source<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &Mesh<D>,
        field: &FieldInstance<B, S, T, SID, D, CellLocation>,
        factor: f32,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.add_source(
            mesh,
            &field.storage,
            &mut matrix.source,
            factor,
        ).unwrap()
    }

    pub fn add_anchor_value<const TD: usize>(
        &self,
        matrix: &mut BlockEllMatrix<B, TD>,
        factor: SMatrix<f32, TD, 1>
    ) {
        self.backend.add_anchor_value(
            matrix,
            factor,
        )
    }

    pub fn add_div_source<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, TD, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        mesh: &Mesh<D>,
        field: &FieldInstance<B, S, T, SID, D, FaceLocation>,
        factor: f32,
        matrix: &mut BlockEllMatrix<B, TD>
    ) {
        self.backend.add_div_source(
            mesh,
            &field.storage,
            &mut matrix.source,
            factor,
        ).unwrap()
    }

    pub fn reciprocal<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize, const TD: usize>(
        &self,
        matrix: &BlockEllMatrix<B, TD>,
        b: &mut FieldInstance<B, S, T, SID, D, CellLocation>
    ) {
        self.backend.fill(&mut b.storage, scalar!(1.0));
        self.backend.divide_assign_elementwise(&mut b.storage, &matrix.values);
    }

    pub fn prepare_preconditioner<Solver, P, const TD: usize>(
        &self,
        solver: &mut Solver,
        matrix: &BlockEllMatrix<B, TD>
    )
    where
        P: Preconditioner<B, SMatrix<f32, TD, 1>, TD>,
        Solver: PreconditionedLinearSolver<B, SMatrix<f32, TD, 1>, TD, P>
    {
        solver.prepare_precon(&self.backend, matrix).unwrap();
    }

    pub fn solve<S, T, SID, const D: usize, Solver, const TD: usize>(
        &self,
        solver: &Solver,
        matrix: &BlockEllMatrix<B, TD>,
        phi: &mut FieldInstance<B, S, T, SID, D, CellLocation>,
    ) -> SolveReport
    where 
        S: Space<Dimension = Dim<D>>,
        T: TensorValue<Storage = SMatrix<f32, TD, 1>>,
        Solver: LinearSolver<B, T::Storage, TD>
    {
        solver.solve(
            &self.backend,
            matrix,
            &mut phi.storage
        ).unwrap()
    }

    pub fn correct_face_flux<S: Space<Dimension = Dim<D>>, T: TensorValue<Storage = SMatrix<f32, 1, 1>>, SID, const D: usize>(
        &self,
        mesh: &Mesh<D>,
        correction: &FieldInstance<B, S, T, SID, D, CellLocation>,
        factor: &FieldInstance<B, S, T, Dimensionless, D, FaceLocation>,
        flux: &mut FieldInstance<B, S, T, Dimensionless, D, FaceLocation>,
    ) {
        self.backend.correct_face_flux(
            mesh, 
            &correction.storage,
            correction.get_ghost_cells(),
            &factor.storage,
            &mut flux.storage
        ).unwrap();
    }

}