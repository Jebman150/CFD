use crate::{backend::{Backend, BackendStorage}, fields::boundary::BoundaryConditions};

pub mod field_operations;
pub mod linear_algebra;
pub mod sparse_operations;
pub mod fvc_operations;
pub mod fvm_operations;

pub struct CPUBackend;

pub struct CPUStorage<T> {
    pub values: Vec<T>,
}

impl<T> CPUStorage<T> {
    pub fn get_values(&self) -> &[T] {
        &self.values
    }

    pub fn get_size(&self) -> usize {
        self.values.len()
    }
}

impl BackendStorage for CPUBackend {
    type Storage<T> = CPUStorage<T>;
    type Variable<T> = T;
}

impl Backend for CPUBackend {
    fn allocate_var<T: Default + Clone>(
        &self,
    ) -> Self::Variable<T>
    {
        T::default()
    }

    fn read_var<T: Clone>(
        &self,
        var: &Self::Variable<T>
    ) -> T {
        var.clone()
    }

    fn divide_vars<T>(
        &self,
        a: &Self::Variable<T>,
        b: &Self::Variable<T>,
        out: &mut Self::Variable<T>,
    )
    where 
        T: Copy + std::ops::Div<Output = T>
    {
        *out = *a / *b;
    }

    fn update_ghost_cells<T, const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        phi: &Self::Storage<T>,
        ghost_cells: &mut Self::Storage<T>,
        boundary_conditions: &BoundaryConditions<D, T>
    ) -> anyhow::Result<()>
    where
        T: Copy + std::ops::Mul<f32, Output = T> + std::ops::Sub<Output = T>
    {
        for (face, ghost_cell_idx) in mesh.ghost_cell_indices.iter() {
            let face_idx = mesh.get_face_index(face);
            let Some(patch) = &mesh.faces[face_idx].patch else {
                anyhow::bail!("Tried constructing ghost value for a face that does not belong to a boundary patch.");
            };
            let geometry = &mesh.ghost_cells[*ghost_cell_idx];

            let owner_value = phi.values[geometry.owner_cell];

            let ghost_point = &mesh.ghost_cells[*ghost_cell_idx].center;
            let condition = boundary_conditions.conditions
                .get(patch)
                .ok_or_else(|| anyhow::anyhow!(
                    "Missing boundary condition for patch {:?}",
                    patch
                ))?;
                
            let value = match condition {
                crate::Condition::FixedValue(v) => *v * 2.0 - owner_value,
                crate::Condition::FixedFuncValue(func) => func(*ghost_point),
                crate::Condition::ZeroGradient => phi.values[geometry.owner_cell],
            };

            ghost_cells.values[*ghost_cell_idx] = value;
        }
        Ok(())
    }
}