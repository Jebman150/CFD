use nalgebra::{SMatrix, SVector};

use crate::{BlockEllMatrix, CPUBackend, Condition, INVALID_INDEX, backend::FvmOperations, fv_implicit::MATRIX_INVALID_IDX};



impl FvmOperations for CPUBackend {
    fn add_implicit_diffusion<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        factor: f32
    ) -> anyhow::Result<()> {
        for cell_idx in 0..mesh.num_cells {
            let diagonal = cell_idx;
            matrix.col_indices.values[diagonal] = cell_idx as u32;

            let start = mesh.cell_face_connectivity.offsets.values[2*cell_idx] as usize;
            let end = mesh.cell_face_connectivity.offsets.values[2*cell_idx + 1] as usize;

            for local_idx in start..end {
                let k = local_idx - start + 1;
                let slot = k * matrix.num_cells + cell_idx;

                let face_idx = mesh.cell_face_connectivity.face_indices.values[local_idx] as usize;

                let normal = &mesh.face_normals.values[face_idx];
                let area = mesh.face_area.values[face_idx];

                let owner_idx = mesh.owners.values[face_idx];
                let center_p = &mesh.cell_centers.values[owner_idx as usize];

                let neighbour_idx = mesh.neighbours.values[face_idx];

                if neighbour_idx == INVALID_INDEX {
                    let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_idx as u32).expect("Could not find boundary face index!");
                    let patch_index = mesh.face_to_patch.values[boundary_face_index];

                    if patch_types.values[patch_index as usize] != Condition::<D, SVector<f32, TD>>::ZeroGradient.to_u8() {
                        let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                        let ghost_point = mesh.ghost_cell_centers.values[ghost_cell_index as usize];
                        let ghost_value = ghost_cells.values[ghost_cell_index as usize];

                        let d = ghost_point - center_p;
                        let distance = d.dot(normal);
                        let diffusion_coeff = factor * area / distance;

                        matrix.values.values[diagonal] += diffusion_coeff;
                        matrix.source.values[cell_idx] += diffusion_coeff * ghost_value;
                    }                    
                } else {
                    let d = mesh.cell_centers.values[neighbour_idx as usize] - center_p;
                    let distance = d.dot(normal);
                    let diffusion_coeff = factor * area / distance;

                    let other_idx = 
                    if neighbour_idx as usize == cell_idx {
                        owner_idx
                    } else {
                        neighbour_idx
                    };

                    matrix.col_indices.values[slot] = other_idx as u32;
                    matrix.values.values[diagonal] += diffusion_coeff;
                    matrix.values.values[slot] -= diffusion_coeff;
                }
            }
        }

        Ok(())
    }

    fn update_source_diffusion<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: f32
    ) -> anyhow::Result<()> {
        for cell_idx in 0..mesh.num_cells {

            let start = mesh.cell_face_connectivity.offsets.values[2*cell_idx] as usize;
            let end = mesh.cell_face_connectivity.offsets.values[2*cell_idx + 1] as usize;

            for local_idx in start..end {
                let face_idx = mesh.cell_face_connectivity.face_indices.values[local_idx] as usize;

                let normal = &mesh.face_normals.values[face_idx];
                let area = mesh.face_area.values[face_idx];

                let owner_idx = mesh.owners.values[face_idx];
                let center_p = &mesh.cell_centers.values[owner_idx as usize];

                let neighbour_idx = mesh.neighbours.values[face_idx];

                if neighbour_idx == INVALID_INDEX {
                    let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_idx as u32).expect("Could not find boundary face index!");
                    let patch_index = mesh.face_to_patch.values[boundary_face_index];

                    if patch_types.values[patch_index as usize] != Condition::<D, SVector<f32, TD>>::ZeroGradient.to_u8() {
                        let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                        let ghost_point = mesh.ghost_cell_centers.values[ghost_cell_index as usize];
                        let ghost_value = ghost_cells.values[ghost_cell_index as usize];

                        let d = ghost_point - center_p;
                        let distance = d.dot(normal);
                        let diffusion_coeff = factor * area / distance;

                        source.values[cell_idx] += diffusion_coeff * ghost_value;
                    }
                }
            }
        }

        Ok(())
    }

    fn add_implicit_diffusion_field_factor<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        factor: &Self::Storage<SMatrix<f32, 1, 1>>
    ) -> anyhow::Result<()>
    {
        for cell_idx in 0..mesh.num_cells {
            let diagonal = cell_idx;
            matrix.col_indices.values[diagonal] = cell_idx as u32;

            let start = mesh.cell_face_connectivity.offsets.values[2*cell_idx] as usize;
            let end = mesh.cell_face_connectivity.offsets.values[2*cell_idx + 1] as usize;

            for local_idx in start..end {
                let k = local_idx - start + 1;
                let slot = k * matrix.num_cells + cell_idx;

                let face_idx = mesh.cell_face_connectivity.face_indices.values[local_idx] as usize;

                let normal = &mesh.face_normals.values[face_idx];
                let area = mesh.face_area.values[face_idx];

                let owner_idx = mesh.owners.values[face_idx];
                let center_p = &mesh.cell_centers.values[owner_idx as usize];

                let neighbour_idx = mesh.neighbours.values[face_idx];

                if neighbour_idx == INVALID_INDEX {
                    let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_idx as u32).expect("Could not find boundary face index!");
                    let patch_index = mesh.face_to_patch.values[boundary_face_index];

                    if patch_types.values[patch_index as usize] != Condition::<D, SVector<f32, TD>>::ZeroGradient.to_u8() {
                        let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                        let ghost_point = mesh.ghost_cell_centers.values[ghost_cell_index as usize];
                        let ghost_value = ghost_cells.values[ghost_cell_index as usize];

                        let d = ghost_point - center_p;
                        let distance = d.dot(normal);
                        let diffusion_coeff = factor.values[face_idx].to_scalar() * area / distance;

                        matrix.values.values[diagonal] += diffusion_coeff;
                        matrix.source.values[cell_idx] += diffusion_coeff * ghost_value;
                    }                    
                } else {
                    let d = mesh.cell_centers.values[neighbour_idx as usize] - center_p;
                    let distance = d.dot(normal);
                    let diffusion_coeff = factor.values[face_idx].to_scalar() * area / distance;

                    let other_idx = 
                    if neighbour_idx as usize == cell_idx {
                        owner_idx
                    } else {
                        neighbour_idx
                    };

                    matrix.col_indices.values[slot] = other_idx as u32;
                    matrix.values.values[diagonal] += diffusion_coeff;
                    matrix.values.values[slot] -= diffusion_coeff;
                }
            }
        }

        Ok(())
    }

    fn update_source_diffusion_field_factor<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: &Self::Storage<SMatrix<f32, 1, 1>>
    ) -> anyhow::Result<()>
    {
        for cell_idx in 0..mesh.num_cells {

            let start = mesh.cell_face_connectivity.offsets.values[2*cell_idx] as usize;
            let end = mesh.cell_face_connectivity.offsets.values[2*cell_idx + 1] as usize;

            for local_idx in start..end {
                let face_idx = mesh.cell_face_connectivity.face_indices.values[local_idx] as usize;

                let normal = &mesh.face_normals.values[face_idx];
                let area = mesh.face_area.values[face_idx];

                let owner_idx = mesh.owners.values[face_idx];
                let center_p = &mesh.cell_centers.values[owner_idx as usize];

                let neighbour_idx = mesh.neighbours.values[face_idx];

                if neighbour_idx == INVALID_INDEX {
                    let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_idx as u32).expect("Could not find boundary face index!");
                    let patch_index = mesh.face_to_patch.values[boundary_face_index];

                    if patch_types.values[patch_index as usize] != Condition::<D, SVector<f32, TD>>::ZeroGradient.to_u8() {
                        let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                        let ghost_point = mesh.ghost_cell_centers.values[ghost_cell_index as usize];
                        let ghost_value = ghost_cells.values[ghost_cell_index as usize];

                        let d = ghost_point - center_p;
                        let distance = d.dot(normal);
                        let diffusion_coeff = factor.values[face_idx].to_scalar() * area / distance;

                        source.values[cell_idx] += diffusion_coeff * ghost_value;
                    }
                }
            }
        }

        Ok(())
    }
    
    fn add_implicit_ddt<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        phi: &Self::Storage<SMatrix<f32, TD, 1>>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        dt: f32,
    ) -> anyhow::Result<()> {
        for (cell_idx, volume) in mesh.cell_volumes.values.iter().enumerate() {
            matrix.col_indices.values[cell_idx] = cell_idx as u32;
            matrix.values.values[cell_idx] += volume / dt;
            matrix.source.values[cell_idx] += (volume / dt) * phi.values[cell_idx];
        }

        Ok(())
    }

    fn update_source_ddt<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        phi: &Self::Storage<SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        dt: f32,
    ) -> anyhow::Result<()> {
        for (cell_idx, volume) in mesh.cell_volumes.values.iter().enumerate() {
            source.values[cell_idx] += (volume / dt) * phi.values[cell_idx];
        }

        Ok(())
    }
    
    fn add_implicit_convection<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        flux: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        matrix: &mut BlockEllMatrix<Self, TD>
    ) -> anyhow::Result<()> {
        for cell_idx in 0..mesh.num_cells {
            let diagonal = cell_idx;
            matrix.col_indices.values[diagonal] = cell_idx as u32;

            let start = mesh.cell_face_connectivity.offsets.values[2*cell_idx] as usize;
            let end = mesh.cell_face_connectivity.offsets.values[2*cell_idx + 1] as usize;

            for local_idx in start..end {
                let k = local_idx - start + 1;
                let slot = k * mesh.num_cells + cell_idx;

                let face_idx = mesh.cell_face_connectivity.face_indices.values[local_idx] as usize;

                let owner_idx = mesh.owners.values[face_idx];

                let flux = 
                if owner_idx as usize == cell_idx {
                    flux.values[face_idx].to_scalar()
                } else {
                    -flux.values[face_idx].to_scalar()
                };

                let neighbour_idx = mesh.neighbours.values[face_idx];

                if neighbour_idx == INVALID_INDEX {
                    let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_idx as u32).expect("Could not find boundary face index!");
                    let patch_index = mesh.face_to_patch.values[boundary_face_index];

                    if patch_types.values[patch_index as usize] != Condition::<D, SVector<f32, TD>>::ZeroGradient.to_u8() {
                        let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                        let ghost_value = ghost_cells.values[ghost_cell_index as usize];

                        if flux >= 0.0 {
                            matrix.values.values[diagonal] += flux;
                        } else {
                            matrix.source.values[cell_idx] -= flux * ghost_value;
                        }
                    } else {
                        matrix.values.values[diagonal] += flux;
                    }
                } else {
                    let other_idx = 
                    if neighbour_idx as usize == cell_idx {
                        owner_idx
                    } else {
                        neighbour_idx
                    };

                    matrix.col_indices.values[slot] = other_idx as u32;
                    matrix.values.values[diagonal] += flux.max(0.0);
                    matrix.values.values[slot] += flux.min(0.0);
                }
            }
        }

        Ok(())
    }
    
    fn update_source_convection<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        flux: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        patch_types: &Self::Storage<u8>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<()> {
        for cell_idx in 0..mesh.num_cells {
            let start = mesh.cell_face_connectivity.offsets.values[2*cell_idx] as usize;
            let end = mesh.cell_face_connectivity.offsets.values[2*cell_idx + 1] as usize;

            for local_idx in start..end {

                let face_idx = mesh.cell_face_connectivity.face_indices.values[local_idx] as usize;

                let owner_idx = mesh.owners.values[face_idx];

                let flux = 
                if owner_idx as usize == cell_idx {
                    flux.values[face_idx].to_scalar()
                } else {
                    -flux.values[face_idx].to_scalar()
                };

                let neighbour_idx = mesh.neighbours.values[face_idx];

                if neighbour_idx == INVALID_INDEX {
                    let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_idx as u32).expect("Could not find boundary face index!");
                    let patch_index = mesh.face_to_patch.values[boundary_face_index];

                    if patch_types.values[patch_index as usize] != Condition::<D, SVector<f32, TD>>::ZeroGradient.to_u8() {
                        let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                        let ghost_value = ghost_cells.values[ghost_cell_index as usize];

                        if flux < 0.0 {
                            source.values[cell_idx] -= flux * ghost_value;
                        }
                    }
                }
            }
        }

        Ok(())
    }
    
    fn add_source<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        field: &Self::Storage<SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: f32,
    ) -> anyhow::Result<()> {
        for (cell_idx, geometry) in mesh.cell_geometries.iter().enumerate() {
            let volume = &geometry.volume;

            source.values[cell_idx] += factor * volume * field.values[cell_idx];
        }
        Ok(())
    }

    fn add_div_source<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        field: &Self::Storage<SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: f32,
    ) -> anyhow::Result<()> {
        for (cell_idx, cell) in mesh.cells.iter().enumerate() {

            let mut sum = SMatrix::zeros();
            for face in cell.faces.iter() {
                let face_idx = mesh.get_face_index(face);
                let face_owner = mesh.faces[face_idx].owner;
                if face_owner == cell.id {
                    sum += field.values[face_idx];
                } else {
                    sum -= field.values[face_idx];
                }
            }

            source.values[cell_idx] += factor * sum;
        }
        Ok(())
    }
    
    fn add_anchor_value<const TD: usize>(
        &self,
        matrix: &mut BlockEllMatrix<Self, TD>,
        value: SMatrix<f32, TD, 1>,
    ) {
        matrix.values.values[0] = 1.0;
        for k in 1..matrix.max_neighbors {
            matrix.col_indices.values[k * matrix.num_cells] = MATRIX_INVALID_IDX;
        }
        matrix.source.values[0] = value;
    }

    
    
}