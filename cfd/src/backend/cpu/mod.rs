use nalgebra::{SMatrix, SVector};

use crate::{backend::Backend, boundary_conditions::BoundaryConditions, scalar};


pub struct CPUBackend;

pub struct CPUStorage<T> {
    values: Vec<T>,
}

impl<T> CPUStorage<T> {
    pub fn get_values(&self) -> &[T] {
        &self.values
    }

    pub fn get_size(&self) -> usize {
        self.values.len()
    }
}

impl Backend for CPUBackend {
    type Storage<T> = CPUStorage<T>;
    type Variable<T> = T;

    fn allocate<T: Default + Clone>(
        &self,
        size: usize,
    ) -> Self::Storage<T> {
        CPUStorage {
            values: vec![T::default(); size]
        }
    }

    fn allocate_like<T: Default + Clone>(
        &self,
        other: &Self::Storage<T>,
    ) -> Self::Storage<T> {
        CPUStorage {
            values: vec![T::default(); other.get_size()]
        }
    }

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
    
    fn fill<T: Clone>(
        &self,
        storage: &mut Self::Storage<T>,
        value: T,
    ) {
        storage.values.fill(value);
    }
    
    fn copy<T: Clone>(
        &self,
        source: &Self::Storage<T>,
        destination: &mut Self::Storage<T>,
    ) {
        destination.values = source.values.clone();
    }
    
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

    fn dot<T>(
        &self,
        x: &Self::Storage<T>,
        y: &Self::Storage<T>,
        // xty: &mut Self::Variable<S>,
    ) -> anyhow::Result<T>
    where
        T: Copy + std::ops::Mul<Output = T> + std::iter::Sum,
    {
        Ok(x.values.iter().zip(y.values.iter()).map(|(x, y)| *x * *y).sum())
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
    
    fn get_size<T>(
        &self,
        storage: &Self::Storage<T>
    ) -> usize {
        storage.get_size()
    }

    fn gradient<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        f: &Self::Storage<SVector<f32, TD>>,
        boundary_conditions: &BoundaryConditions<D, SVector<f32, TD>>,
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
                        let Some(patch_id) = &face.patch else {
                            anyhow::bail!("Face {:?} has no neighbour and is not assigned to a boundary patch!", face_id);
                        };
                        let Some(condition) = boundary_conditions.conditions.get(patch_id) else {
                            anyhow::bail!("Missing boundary condition for face {:?}! Skipping...", face_id);
                        };

                        let face_geometry = &mesh.face_geometries[face_index];
                        let ghost_point = 2.0*face_geometry.center - center_p;
                        
                        match condition {
                            crate::Condition::FixedValue(v) => {
                                (ghost_point, 2.0 * v - value_p)
                            },
                            crate::Condition::ZeroGradient => {
                                (ghost_point, value_p.clone())
                            },
                            crate::Condition::FixedFuncValue(f) => {
                                let value = f(face_geometry.center);
                                (ghost_point, 2.0 * value - value_p)
                            },
                        }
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
    
    fn fill_func<T, Func: Fn(usize) -> T>(
        &self,
        field: &mut Self::Storage<T>,
        func: Func
    ) {
        field.values.iter_mut().enumerate().for_each(|(i, v)| *v = func(i));
    }
    
    fn interpolate_cell_to_face<const D: usize, const TD: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        f: &Self::Storage<SVector<f32, TD>>,
        boundary_conditions: &BoundaryConditions<D, SVector<f32, TD>>,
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
                    let Some(patch_id) = &face.patch else {
                        anyhow::bail!("Face {:?} has no neighbour and is not assigned to a boundary patch!", face.id);
                    };
                    let Some(condition) = boundary_conditions.conditions.get(patch_id) else {
                        anyhow::bail!("Missing boundary condition for face {:?}! Skipping...", face.id);
                    };

                    let face_geometry = &mesh.face_geometries[face_idx];
                    
                    match condition {
                        crate::Condition::FixedValue(v) => {
                            out.values[face_idx] = *v;
                        },
                        crate::Condition::ZeroGradient => {
                            out.values[face_idx] = *value_p;
                        },
                        crate::Condition::FixedFuncValue(f) => {
                            out.values[face_idx] = f(face_geometry.center);
                        },
                    }
                    continue;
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
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, 1, 1>>,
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

            let (flux, neighbour_idx) =
            if let Some(neighbour_id) = face.neighbour {
                let neighbour_idx = *mesh.cell_indices
                    .get(&neighbour_id)
                    .ok_or_else(|| anyhow::anyhow!("Missing neighbour"))?;

                let center_n = &mesh.cell_geometries[neighbour_idx].center;
                let phi_n = phi.values[neighbour_idx];

                let d = center_n - center_p;
                let distance = d.dot(normal);

                anyhow::ensure!(
                    distance > f32::EPSILON,
                    "Invalid or incorrectly oriented face normal"
                );

                let normal_gradient = (phi_n - phi_p) / distance;
                let flux = area * normal_gradient;


                (flux, Some(neighbour_idx))
            } else {
                let patch_id = face.patch.as_ref()
                    .ok_or_else(|| anyhow::anyhow!("Boundary face has no patch"))?;

                let condition = boundary_conditions.conditions.get(patch_id)
                    .ok_or_else(|| anyhow::anyhow!("Missing boundary condition"))?;

                let ghost_point = 2.0*geometry.center - center_p;

                let flux = match condition {
                    crate::Condition::FixedValue(value) => {
                        let d = geometry.center - center_p;
                        let distance = d.dot(normal);

                        anyhow::ensure!(distance > f32::EPSILON, "Invalid boundary distance");

                        area * (value - phi_p) / distance
                    }
                    crate::Condition::FixedFuncValue(func) => {
                        let value = func(ghost_point);
                        
                        let d = ghost_point - center_p;
                        let distance = d.dot(normal);

                        anyhow::ensure!(distance > f32::EPSILON, "Invalid boundary distance");

                        area * (value - phi_p) / distance
                    }
                    crate::Condition::ZeroGradient => SMatrix::zeros(),
                };

                (flux, None)
            };

            out.values[owner_idx] += flux / mesh.cell_geometries[owner_idx].volume;

            if let Some(neighbour_idx) = neighbour_idx {
                out.values[neighbour_idx] -=
                    flux / mesh.cell_geometries[neighbour_idx].volume;
            }
        }

        Ok(())
    }
    
    fn add_implicit_diffusion<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, 1, 1>>,
        diag: &mut Self::Storage<f32>,
        upper: &mut Self::Storage<f32>,
        lower: &mut Self::Storage<f32>,
        source: &mut Self::Storage<SMatrix<f32, 1, 1>>,
        factor: f32
    ) -> anyhow::Result<()> {
        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let face_geometry = &mesh.face_geometries[face_idx];

            let owner_idx = *mesh.cell_indices
                .get(&face.owner)
                .ok_or_else(|| anyhow::anyhow!("Missing face owner"))?;


            let center_p = mesh.cell_geometries[owner_idx].center;

            let normal = &face_geometry.normal;
            let area = face_geometry.area;

            if let Some(face_neighbour) = &face.neighbour {
                let neighbour_idx = *mesh.cell_indices
                    .get(face_neighbour)
                    .ok_or_else(|| anyhow::anyhow!("Missing face owner"))?;

                let d = mesh.cell_geometries[neighbour_idx].center - center_p;
                let distance = d.dot(normal);
                let diffusion_coeff = factor * area / distance;

                diag.values[owner_idx] += diffusion_coeff;
                diag.values[neighbour_idx] += diffusion_coeff;
                upper.values[face_idx] -= diffusion_coeff;
                lower.values[face_idx] -= diffusion_coeff;
            } else {
                let patch_id = face.patch.as_ref()
                    .ok_or_else(|| anyhow::anyhow!("Boundary face has no patch"))?;

                let condition = boundary_conditions.conditions.get(patch_id)
                    .ok_or_else(|| anyhow::anyhow!("Missing boundary condition"))?;

                let ghost_point = 2.0*face_geometry.center - center_p;

                let ghost_value = match condition {
                    crate::Condition::FixedValue(value) => {
                        value.clone()
                    }
                    crate::Condition::FixedFuncValue(func) => {
                        func(ghost_point)
                    }
                    crate::Condition::ZeroGradient => SMatrix::zeros(),
                };

                let d = ghost_point - center_p;
                let distance = d.dot(normal);
                let diffusion_coeff = factor * area / distance;

                diag.values[owner_idx] += diffusion_coeff;
                source.values[owner_idx] += diffusion_coeff * ghost_value;
            };
        }

        Ok(())
    }

    fn update_source_diffusion<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        boundary_conditions: &BoundaryConditions<D, SMatrix<f32, 1, 1>>,
        source: &mut Self::Storage<SMatrix<f32, 1, 1>>,
        factor: f32
    ) -> anyhow::Result<()> {
        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let face_geometry = &mesh.face_geometries[face_idx];

            let owner_idx = *mesh.cell_indices
                .get(&face.owner)
                .ok_or_else(|| anyhow::anyhow!("Missing face owner"))?;


            let center_p = mesh.cell_geometries[owner_idx].center;

            let normal = &face_geometry.normal;
            let area = face_geometry.area;

            let Some(_) = &face.neighbour else {
                let patch_id = face.patch.as_ref()
                    .ok_or_else(|| anyhow::anyhow!("Boundary face has no patch"))?;

                let condition = boundary_conditions.conditions.get(patch_id)
                    .ok_or_else(|| anyhow::anyhow!("Missing boundary condition"))?;

                let ghost_point = 2.0*face_geometry.center - center_p;

                let ghost_value = match condition {
                    crate::Condition::FixedValue(value) => {
                        value.clone()
                    }
                    crate::Condition::FixedFuncValue(func) => {
                        func(ghost_point)
                    }
                    crate::Condition::ZeroGradient => SMatrix::zeros(),
                };

                let d = ghost_point - center_p;
                let distance = d.dot(normal);
                let diffusion_coeff = factor * area / distance;

                source.values[owner_idx] += diffusion_coeff * ghost_value;
                continue;
            };
        }

        Ok(())
    }
    
    fn add_implicit_ddt<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        phi: &Self::Storage<SMatrix<f32, 1, 1>>,
        diag: &mut Self::Storage<f32>,
        source: &mut Self::Storage<SMatrix<f32, 1, 1>>,
        dt: f32,
    ) -> anyhow::Result<()> {
        for (cell_idx, cell) in mesh.cell_geometries.iter().enumerate() {

            diag.values[cell_idx] += cell.volume / dt;
            source.values[cell_idx] += scalar!(cell.volume / dt) * phi.values[cell_idx];
        }

        Ok(())
    }

    fn update_source_ddt<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        phi: &Self::Storage<SMatrix<f32, 1, 1>>,
        source: &mut Self::Storage<SMatrix<f32, 1, 1>>,
        dt: f32,
    ) -> anyhow::Result<()> {
        for (cell_idx, cell) in mesh.cell_geometries.iter().enumerate() {
            source.values[cell_idx] += scalar!(cell.volume / dt) * phi.values[cell_idx];
        }

        Ok(())
    }
    
    fn matvec<const D: usize>(
        &self,
        mesh: &crate::Mesh<D>,
        matrix: &crate::fv_implicit::FvMatrix<Self>,
        x: &Self::Storage<SMatrix<f32, 1, 1>>,
        y: &mut Self::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()>
    where
        Self: Sized {
        y.values.fill(scalar!(0.0));

        for cell_idx in 0..mesh.cells.len() {
            y.values[cell_idx] += matrix.diagonal.values[cell_idx] * x.values[cell_idx];
        }

        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let Some(neighbour_id) = &face.neighbour else {
                continue;
            };

            let owner_idx = mesh.cell_indices[&face.owner];
            let neighbour_idx = mesh.cell_indices[neighbour_id];

            y.values[owner_idx] += matrix.upper.values[face_idx] * x.values[neighbour_idx];

            y.values[neighbour_idx] += matrix.lower.values[face_idx] * x.values[owner_idx];
        }

        Ok(())
    }

    
}