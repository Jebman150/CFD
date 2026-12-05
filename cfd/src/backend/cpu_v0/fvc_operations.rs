use nalgebra::{SMatrix, SVector};

use crate::{CPUBackendV0, Condition, INVALID_INDEX, backend::FvcOperations, fields::boundary::BoundaryConditions, scalar};



impl FvcOperations for CPUBackendV0 {
    fn gradient<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        f: &Self::Storage<SVector<f32, TD>>,
        ghost_cells: &Self::Storage<SVector<f32, TD>>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, TD, 1>>,
        out: &mut Self::Storage<SMatrix<f32, TD, D>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum,
    {
        for (cell_index, cell) in mesh.cells.iter().enumerate() {
            let mut a = SMatrix::<f32, D, D>::zeros();
            let mut b = SMatrix::<f32, D, TD>::zeros();

            let center_p = &mesh.cell_geometries[cell_index].center;
            let value_p = &f.values[cell_index];

            for face_id in &cell.faces {
                let face_index = *mesh.face_indices
                    .get(face_id)
                    .ok_or_else(|| anyhow::anyhow!("Could not find face index!"))?;

                let face = &mesh.faces[face_index];

                let neighbour_id = if face.owner == cell.id {
                    face.neighbour
                } else {
                    Some(face.owner)
                };

                let (center_n, value_n) =
                match neighbour_id {
                    Some(id) => {
                        let neighbour_index = *mesh.cell_indices
                            .get(&id)
                            .ok_or_else(|| anyhow::anyhow!("Could not find neighbour!"))?;

                        (mesh.cell_geometries[neighbour_index].center, f.values[neighbour_index])
                    },
                    None => {
                        let Some(patch) = &face.patch else {
                            anyhow::bail!("Missing boundary patch for face {:?}!", face.id);
                        };
                        if let Some(cond) = boundary_conditions.conditions.get(patch) {
                            if std::mem::discriminant(cond) == std::mem::discriminant(&Condition::ZeroGradient) {
                                continue;
                            }
                        }
                        let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(face_id) else {
                            anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face_id);
                        };

                        (mesh.ghost_cells[*ghost_cell_index].center, ghost_cells.values[*ghost_cell_index])
                    },
                };

                let d = center_n - center_p;
                let df = value_n - value_p;

                a += d * d.transpose();
                b += d * df.transpose();
            }

            // Solve A * gradient = B.
            let Some(cholesky) = a.cholesky() else {
                anyhow::bail!(
                    "Could not construct cholesky for cell {}: singular least-squares system",
                    cell_index
                );
            };

            out.values[cell_index] = cholesky.solve(&b).transpose();
        }

        Ok(())
    }
    
    fn interpolate_cell_to_face<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        f: &Self::Storage<SVector<f32, TD>>,
        ghost_cells: &Self::Storage<SVector<f32, TD>>,
        out: &mut Self::Storage<SVector<f32, TD>>,
    ) -> anyhow::Result<()>
    {
        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let owner_idx = *mesh.cell_indices
                .get(&face.owner)
                .ok_or_else(|| anyhow::anyhow!("Could not find face owner!"))?;

            let center_p = &mesh.cell_geometries[owner_idx].center;
            let value_p = &f.values[owner_idx];

            let (center_n, value_n) =
            match face.neighbour {
                Some(id) => {
                    let neighbour_index = *mesh.cell_indices
                        .get(&id)
                        .ok_or_else(|| anyhow::anyhow!("Could not find neighbour!"))?;

                    (mesh.cell_geometries[neighbour_index].center, f.values[neighbour_index])
                },
                None => {
                    let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                        anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                    };

                    (mesh.ghost_cells[*ghost_cell_index].center, ghost_cells.values[*ghost_cell_index])
                },
            };

            let center_f = &mesh.face_geometries[face_idx].center;

            let d_pf = center_f.metric_distance(center_p);
            let d_nf = center_n.metric_distance(center_f);

            let sum = d_nf * value_p + d_pf * value_n;
            let denom = d_pf + d_nf;

            out.values[face_idx] = sum / denom;
        }
        Ok(())
    }
    
    fn divergence<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        f: &Self::Storage<SVector<f32, D>>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum {
        for (cell_index, cell) in mesh.cells.iter().enumerate() {
            let volume = &mesh.cell_geometries[cell_index].volume;

            anyhow::ensure!(
                *volume > 0.0,
                "Invalid cell volume for cell {:?}",
                cell.id
            );

            let mut sum = 0.0;

            for face_id in &cell.faces {
                let face_index = *mesh.face_indices
                    .get(face_id)
                    .ok_or_else(|| anyhow::anyhow!("Could not find face index!"))?;

                let face = &mesh.faces[face_index];
                let face_geometry = &mesh.face_geometries[face_index];
                let face_area_normal = face_geometry.area * face_geometry.normal;

                if face.owner == cell.id {
                    sum += f.values[face_index].dot(&face_area_normal);
                } else {
                    sum -= f.values[face_index].dot(&face_area_normal);
                };
            }

            out.values[cell_index] = scalar!(1.0/volume * sum);
        }

        Ok(())
    }

    fn laplacian<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        phi: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, 1, 1>>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum {
        out.values.fill(SMatrix::zeros());

        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let owner_idx = *mesh.cell_indices
                .get(&face.owner)
                .ok_or_else(|| anyhow::anyhow!("Missing face owner"))?;

            let center_p = &mesh.cell_geometries[owner_idx].center;
            let phi_p = phi.values[owner_idx];

            let geometry = &mesh.face_geometries[face_idx];
            let area = geometry.area;
            let normal = &geometry.normal;

            let (center_n, phi_n, neighbour_idx) =
            match face.neighbour {
                Some(id) => {
                    let neighbour_index = *mesh.cell_indices
                        .get(&id)
                        .ok_or_else(|| anyhow::anyhow!("Could not find neighbour!"))?;

                    (mesh.cell_geometries[neighbour_index].center, phi.values[neighbour_index], Some(neighbour_index))
                },
                None => {
                    let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                        anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                    };

                    (mesh.ghost_cells[*ghost_cell_index].center, ghost_cells.values[*ghost_cell_index], None)
                },
            };

            let d = center_n - center_p;
            let distance = d.dot(normal);

            anyhow::ensure!(
                distance > f32::EPSILON,
                "Invalid or incorrectly oriented face normal"
            );

            let normal_gradient = (phi_n - phi_p) / distance;
            let flux = area * normal_gradient;

            out.values[owner_idx] += flux / mesh.cell_geometries[owner_idx].volume;

            if let Some(neighbour_idx) = neighbour_idx {
                out.values[neighbour_idx] -=
                    flux / mesh.cell_geometries[neighbour_idx].volume;
            }
        }

        Ok(())
    }
    
    fn face_flux<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        v: &Self::Storage<SVector<f32, D>>,
        flux: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum
    {
        for face_index in 0..mesh.faces.len() {
            let normal = &mesh.face_geometries[face_index].normal;
            let area = &mesh.face_geometries[face_index].area;
            flux.values[face_index] = scalar!(v.values[face_index].dot(&(*area * normal)));
        }
        Ok(())
    }
    
    fn correct_face_flux<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        correction: &Self::Storage<SVector<f32, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, 1, 1>>,
        factor: &Self::Storage<SMatrix<f32, 1, 1>>,
        flux: &mut Self::Storage<SMatrix<f32, 1, 1>>
    ) -> anyhow::Result<()> {
        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let normal = &mesh.face_geometries[face_idx].normal;
            let area = &mesh.face_geometries[face_idx].area;

            let owner = mesh.get_cell_index(&face.owner);

            let center_p = &mesh.cell_geometries[owner].center;
            let value_p = correction.values[owner];
            
            let (center_n, value_n) = 
            match &face.neighbour {
                Some(id) => {
                    let neighbour = mesh.get_cell_index(id);
                    (&mesh.cell_geometries[neighbour].center, correction.values[neighbour])
                },
                None => {
                    let Some(ghost_cell_index) = mesh.ghost_cell_indices.get(&face.id) else {
                        anyhow::bail!("Missing boundary ghost cell index for face {:?}!", face.id);
                    };

                    (&mesh.ghost_cells[*ghost_cell_index].center, ghost_cells.values[*ghost_cell_index])
                },
            };
            let d = (center_n - center_p).abs();

            let face_factor = factor.values[face_idx].to_scalar() * area / d.dot(normal);
            let p_diff = value_n - value_p;

            flux.values[face_idx] -= face_factor * p_diff;
        }
        Ok(())
    }

    
    
}