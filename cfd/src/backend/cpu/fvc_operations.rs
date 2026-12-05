use nalgebra::{SMatrix, SVector};

use crate::{CPUBackend, Condition, INVALID_INDEX, backend::FvcOperations, scalar};



impl FvcOperations for CPUBackend {
    fn gradient<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        f: &Self::Storage<SVector<f32, TD>>,
        ghost_cells: &Self::Storage<SVector<f32, TD>>,
        patch_types: &Self::Storage<u8>,
        out: &mut Self::Storage<SMatrix<f32, TD, D>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum,
    {
        for (cell_index, center_p) in mesh.cell_centers.values.iter().enumerate() {
            let mut a = SMatrix::<f32, D, D>::zeros();
            let mut b = SMatrix::<f32, D, TD>::zeros();

            let value_p = &f.values[cell_index];

            let start = mesh.cell_face_connectivity.offsets.values[2 * cell_index];
            let end = mesh.cell_face_connectivity.offsets.values[2 * cell_index + 1];
            for local_idx in start..end {
                let face_index = mesh.cell_face_connectivity.face_indices.values[local_idx as usize];

                let face_neighbour = 
                if mesh.owners.values[face_index as usize] == cell_index as u32 {
                    mesh.neighbours.values[face_index as usize]
                } else {
                    cell_index as u32
                };

                let (center_n, value_n) =
                if face_neighbour == INVALID_INDEX {
                    let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_index).expect("Could not find boundary face index!");
                    let patch_index = mesh.face_to_patch.values[boundary_face_index];
                    if patch_types.values[patch_index as usize] == Condition::<D, SVector<f32, TD>>::ZeroGradient.to_u8() {
                        (center_p.clone(), value_p.clone())
                    } else {
                        let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                        (mesh.ghost_cell_centers.values[ghost_cell_index as usize], ghost_cells.values[ghost_cell_index as usize])
                    }
                } else {
                    (mesh.cell_centers.values[face_neighbour as usize], f.values[face_neighbour as usize])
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
        mesh: &crate::PackedMesh<Self, D>,
        f: &Self::Storage<SVector<f32, TD>>,
        ghost_cells: &Self::Storage<SVector<f32, TD>>,
        out: &mut Self::Storage<SVector<f32, TD>>,
    ) -> anyhow::Result<()>
    {
        for (face_idx, owner) in mesh.owners.values.iter().enumerate() {

            let center_p = &mesh.cell_centers.values[*owner as usize];
            let value_p = &f.values[*owner as usize];

            let neighbour_index = mesh.neighbours.values[face_idx];

            let (center_n, value_n) =
            if neighbour_index == INVALID_INDEX {
                let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_idx as u32).expect("Could not find boundary face index!");
                let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                (mesh.ghost_cell_centers.values[ghost_cell_index as usize], ghost_cells.values[ghost_cell_index as usize])
            } else {
                (mesh.cell_centers.values[neighbour_index as usize], f.values[neighbour_index as usize])
            };

            let center_f = &mesh.face_centers.values[face_idx];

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
        mesh: &crate::PackedMesh<Self, D>,
        f: &Self::Storage<SVector<f32, D>>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum {
        for (cell_idx, volume) in mesh.cell_volumes.values.iter().enumerate() {
            anyhow::ensure!(
                *volume > 0.0,
                "Invalid cell volume for cell {:?}",
                cell_idx
            );

            let start = mesh.cell_face_connectivity.offsets.values[2 * cell_idx];
            let end = mesh.cell_face_connectivity.offsets.values[2 * cell_idx + 1];

            let mut sum = 0.0;
            for local_idx in start..end {
                let face_index = mesh.cell_face_connectivity.face_indices.values[local_idx as usize] as usize;

                let face_area_normal = mesh.face_area_vectors.values[face_index];

                if mesh.owners.values[face_index] == cell_idx as u32 {
                    sum += f.values[face_index].dot(&face_area_normal);
                } else {
                    sum -= f.values[face_index].dot(&face_area_normal);
                };
            }

            out.values[cell_idx] = scalar!(1.0/volume * sum);
        }

        Ok(())
    }

    fn laplacian<const D: usize>(
        &self,
        mesh: &crate::PackedMesh<Self, D>,
        phi: &Self::Storage<SMatrix<f32, 1, 1>>,
        ghost_cells: &Self::Storage<SMatrix<f32, 1, 1>>,
        out: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        nalgebra::Const<D>: nalgebra::ToTypenum {
        out.values.fill(SMatrix::zeros());

        for (face_idx, owner) in mesh.owners.values.iter().enumerate() {
            let center_p = &mesh.cell_centers.values[*owner as usize];
            let phi_p = phi.values[*owner as usize];

            let area = mesh.face_area.values[face_idx];
            let normal = &mesh.face_normals.values[face_idx];

            let neighbour_index = mesh.neighbours.values[face_idx];

            let (center_n, phi_n) =
            if neighbour_index == INVALID_INDEX {
                let boundary_face_index = mesh.boundary_face_indices.values.iter().position(|i| *i == face_idx as u32).expect("Could not find boundary face index!");
                let ghost_cell_index = mesh.face_to_ghost.values[boundary_face_index];
                (mesh.ghost_cell_centers.values[ghost_cell_index as usize], ghost_cells.values[ghost_cell_index as usize])
            } else {
                (mesh.cell_centers.values[neighbour_index as usize], phi.values[neighbour_index as usize])
            };

            let d = center_n - center_p;
            let distance = d.dot(normal);

            anyhow::ensure!(
                distance > f32::EPSILON,
                "Invalid or incorrectly oriented face normal"
            );

            let normal_gradient = (phi_n - phi_p) / distance;
            let flux = area * normal_gradient;

            out.values[*owner as usize] += flux / mesh.cell_volumes.values[*owner as usize];

            if neighbour_index != INVALID_INDEX {
                out.values[neighbour_index as usize] -=
                    flux / mesh.cell_volumes.values[neighbour_index as usize];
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