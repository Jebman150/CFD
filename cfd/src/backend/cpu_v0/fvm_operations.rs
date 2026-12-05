use nalgebra::SMatrix;

use crate::{BlockEllMatrix, CPUBackendV0, Condition, backend::FvmOperations, fields::boundary::BoundaryConditions, fv_implicit::MATRIX_INVALID_IDX};



impl FvmOperations for CPUBackendV0 {
    fn add_implicit_diffusion<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, TD, 1>>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        factor: f32
    ) -> anyhow::Result<()> {
        for (cell_idx, cell) in mesh.cells.iter().enumerate() {
            let diagonal = cell_idx;
            matrix.col_indices.values[diagonal] = cell_idx as u32;

            for (local_face_idx, face_id) in cell.faces.iter().enumerate() {
                let k = local_face_idx + 1;
                let slot = k * matrix.num_cells + cell_idx;

                let face_idx = mesh.get_face_index(face_id);
                let face = &mesh.faces[face_idx];
                let face_geometry = &mesh.face_geometries[face_idx];

                let normal = &face_geometry.normal;
                let area = face_geometry.area;

                let owner_idx = mesh.get_cell_index(&face.owner);
                let center_p = mesh.cell_geometries[owner_idx].center;

                if let Some(face_neighbour) = &face.neighbour {
                    let neighbour_idx = *mesh.cell_indices
                        .get(face_neighbour)
                        .ok_or_else(|| anyhow::anyhow!("Missing face owner"))?;

                    let d = mesh.cell_geometries[neighbour_idx].center - center_p;
                    let distance = d.dot(normal);
                    let diffusion_coeff = factor * area / distance;

                    let other_idx = 
                    if neighbour_idx == cell_idx {
                        owner_idx
                    } else {
                        neighbour_idx
                    };

                    matrix.col_indices.values[slot] = other_idx as u32;
                    matrix.values.values[diagonal] += diffusion_coeff;
                    matrix.values.values[slot] -= diffusion_coeff;
                } else {
                    let Some(patch) = &face.patch else {
                        anyhow::bail!("Missing boundary patch for face {:?}!", face.id);
                    };
                    if let Some(cond) = boundary_conditions.conditions.get(patch) {
                        if matches!(cond, Condition::ZeroGradient) {
                            continue;
                        }
                    }
                    let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                        anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                    };

                    let ghost_point = mesh.ghost_cells[*ghost_cell_index].center;
                    let ghost_value = ghost_cells.values[*ghost_cell_index];

                    let d = ghost_point - center_p;
                    let distance = d.dot(normal);
                    let diffusion_coeff = factor * area / distance;

                    matrix.values.values[diagonal] += diffusion_coeff;
                    matrix.source.values[cell_idx] += diffusion_coeff * ghost_value;
                }
            }
        }

        Ok(())
    }

    fn update_source_diffusion<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: f32
    ) -> anyhow::Result<()> {
        for (cell_idx, cell) in mesh.cells.iter().enumerate() {
            let center_p = mesh.cell_geometries[cell_idx].center;

            for face_id in cell.faces.iter() {
                let face_idx = mesh.get_face_index(face_id);
                let face = &mesh.faces[face_idx];
                let face_geometry = &mesh.face_geometries[face_idx];

                let normal = &face_geometry.normal;
                let area = face_geometry.area;

                if let Some(_) = &face.neighbour {
                    continue;
                }

                let Some(patch) = &face.patch else {
                    anyhow::bail!("Missing boundary patch for face {:?}!", face.id);
                };
                if let Some(cond) = boundary_conditions.conditions.get(patch) {
                    if matches!(cond, Condition::ZeroGradient) {
                        continue;
                    }
                }
                let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                    anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                };

                let ghost_point = mesh.ghost_cells[*ghost_cell_index].center;
                let ghost_value = ghost_cells.values[*ghost_cell_index];

                let d = ghost_point - center_p;
                let distance = d.dot(normal);
                let diffusion_coeff = factor * area / distance;

                source.values[cell_idx] += diffusion_coeff * ghost_value;
            }
        }

        Ok(())
    }

    fn add_implicit_diffusion_field_factor<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, TD, 1>>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        factor: &Self::Storage<SMatrix<f32, 1, 1>>
    ) -> anyhow::Result<()>
    {
        for (cell_idx, cell) in mesh.cells.iter().enumerate() {
            let diagonal = cell_idx;
            matrix.col_indices.values[diagonal] = cell_idx as u32;

            for (local_face_idx, face_id) in cell.faces.iter().enumerate() {
                let k = local_face_idx + 1;
                let slot = k * matrix.num_cells + cell_idx;

                let face_idx = mesh.get_face_index(face_id);
                let face = &mesh.faces[face_idx];
                let face_geometry = &mesh.face_geometries[face_idx];

                let normal = &face_geometry.normal;
                let area = face_geometry.area;

                let owner_idx = mesh.get_cell_index(&face.owner);
                let center_p = mesh.cell_geometries[owner_idx].center;

                if let Some(face_neighbour) = &face.neighbour {
                    let neighbour_idx = *mesh.cell_indices
                    .get(face_neighbour)
                    .ok_or_else(|| anyhow::anyhow!("Missing face owner"))?;

                    let d = mesh.cell_geometries[neighbour_idx].center - center_p;
                    let distance = d.dot(normal);
                    let diffusion_coeff = factor.values[face_idx].to_scalar() * area / distance;

                    let other_idx = 
                    if neighbour_idx == cell_idx {
                        owner_idx
                    } else {
                        neighbour_idx
                    };

                    matrix.col_indices.values[slot] = other_idx as u32;
                    matrix.values.values[diagonal] += diffusion_coeff;
                    matrix.values.values[slot] -= diffusion_coeff;
                } else {
                    let Some(patch) = &face.patch else {
                        anyhow::bail!("Missing boundary patch for face {:?}!", face.id);
                    };
                    if let Some(cond) = boundary_conditions.conditions.get(patch) {
                        if matches!(cond, Condition::ZeroGradient) {
                            continue;
                        }
                    }
                    let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                        anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                    };

                    let ghost_point = mesh.ghost_cells[*ghost_cell_index].center;
                    let ghost_value = ghost_cells.values[*ghost_cell_index];

                    let d = ghost_point - center_p;
                    let distance = d.dot(normal);
                    let diffusion_coeff = factor.values[face_idx].to_scalar() * area / distance;

                    matrix.values.values[diagonal] += diffusion_coeff;
                    matrix.source.values[cell_idx] += diffusion_coeff * ghost_value;
                }
            }
        }

        Ok(())
    }

    fn update_source_diffusion_field_factor<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        factor: &Self::Storage<SMatrix<f32, 1, 1>>
    ) -> anyhow::Result<()>
    {
        for (cell_idx, cell) in mesh.cells.iter().enumerate() {
            let center_p = mesh.cell_geometries[cell_idx].center;

            for face_id in cell.faces.iter() {
                let face_idx = mesh.get_face_index(face_id);
                let face = &mesh.faces[face_idx];
                let face_geometry = &mesh.face_geometries[face_idx];

                let normal = &face_geometry.normal;
                let area = face_geometry.area;

                if let Some(_) = &face.neighbour {
                    continue;
                }

                let Some(patch) = &face.patch else {
                    anyhow::bail!("Missing boundary patch for face {:?}!", face.id);
                };
                if let Some(cond) = boundary_conditions.conditions.get(patch) {
                    if matches!(cond, Condition::ZeroGradient) {
                        continue;
                    }
                }
                let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                    anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                };

                let ghost_point = mesh.ghost_cells[*ghost_cell_index].center;
                let ghost_value = ghost_cells.values[*ghost_cell_index];

                let d = ghost_point - center_p;
                let distance = d.dot(normal);
                let diffusion_coeff = factor.values[face_idx].to_scalar() * area / distance;

                source.values[cell_idx] += diffusion_coeff * ghost_value;
            }
        }

        Ok(())
    }
    
    fn add_implicit_ddt<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        phi: &Self::Storage<SMatrix<f32, TD, 1>>,
        matrix: &mut BlockEllMatrix<Self, TD>,
        dt: f32,
    ) -> anyhow::Result<()> {
        for (cell_idx, cell) in mesh.cell_geometries.iter().enumerate() {
            matrix.col_indices.values[cell_idx] = cell_idx as u32;
            matrix.values.values[cell_idx] += cell.volume / dt;
            matrix.source.values[cell_idx] += (cell.volume / dt) * phi.values[cell_idx];
        }

        Ok(())
    }

    fn update_source_ddt<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        phi: &Self::Storage<SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
        dt: f32,
    ) -> anyhow::Result<()> {
        for (cell_idx, cell) in mesh.cell_geometries.iter().enumerate() {
            source.values[cell_idx] += (cell.volume / dt) * phi.values[cell_idx];
        }

        Ok(())
    }
    
    fn add_implicit_convection<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        flux: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, TD, 1>>,
        matrix: &mut BlockEllMatrix<Self, TD>
    ) -> anyhow::Result<()> {
        for (cell_idx, cell) in mesh.cells.iter().enumerate() {
            let diagonal = cell_idx;
            matrix.col_indices.values[diagonal] = cell_idx as u32;

            for (local_face_idx, face_id) in cell.faces.iter().enumerate() {
                let k = local_face_idx + 1;
                let slot = k * matrix.num_cells + cell_idx;

                let face_idx = mesh.get_face_index(face_id);
                let face = &mesh.faces[face_idx];

                let owner_idx = mesh.get_cell_index(&face.owner);

                let flux = 
                if face.owner == cell.id {
                    flux.values[face_idx].to_scalar()
                } else {
                    -flux.values[face_idx].to_scalar()
                };

                if let Some(face_neighbour) = &face.neighbour {
                    let neighbour_idx = *mesh.cell_indices
                    .get(face_neighbour)
                    .ok_or_else(|| anyhow::anyhow!("Missing face owner"))?;

                    let other_idx = 
                    if neighbour_idx == cell_idx {
                        owner_idx
                    } else {
                        neighbour_idx
                    };

                    matrix.col_indices.values[slot] = other_idx as u32;
                    matrix.values.values[diagonal] += flux.max(0.0);
                    matrix.values.values[slot] += flux.min(0.0);
                } else {
                    let Some(patch) = &face.patch else {
                        anyhow::bail!("Missing boundary patch for face {:?}!", face.id);
                    };

                    if let Some(cond) = boundary_conditions.conditions.get(patch) {
                        if matches!(cond, Condition::ZeroGradient) {
                            matrix.values.values[diagonal] += flux;
                            continue;
                        }
                    }
                    let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                        anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                    };

                    let ghost_value = ghost_cells.values[*ghost_cell_index];

                    if flux >= 0.0 {
                        matrix.values.values[diagonal] += flux;
                    } else {
                        matrix.source.values[cell_idx] -= flux * ghost_value;
                    }
                }
            }
        }

        Ok(())
    }
    
    fn update_source_convection<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        flux: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, TD, 1>>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, TD, 1>>,
        source: &mut Self::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<()> {
        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let owner_idx = *mesh.cell_indices
                .get(&face.owner)
                .ok_or_else(|| anyhow::anyhow!("Missing face owner"))?;

            let Some(_) = &face.neighbour else {
                let Some(patch) = &face.patch else {
                    anyhow::bail!("Missing boundary patch for face {:?}!", face.id);
                };
                if let Some(Condition::ZeroGradient) = boundary_conditions.conditions.get(patch) {
                    continue;
                }
                let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                    anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                };

                let ghost_value = ghost_cells.values[*ghost_cell_index];
                
                let flux = flux.values[face_idx].to_scalar();

                if flux < 0.0 {
                    source.values[owner_idx] -= flux * ghost_value;
                }
                continue;
            };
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