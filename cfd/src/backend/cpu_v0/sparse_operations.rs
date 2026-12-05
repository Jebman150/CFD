use nalgebra::SMatrix;

use crate::{CPUBackendV0, backend::SparseOperations, fv_implicit::MATRIX_INVALID_IDX};



impl SparseOperations for CPUBackendV0 {
    fn matvec<const TD: usize>(
        &self,
        matrix: &crate::fv_implicit::BlockEllMatrix<Self, TD>,
        x: &Self::Storage<SMatrix<f32, TD, 1>>,
        y: &mut Self::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<()>
    where
        Self: Sized {
        y.values.fill(SMatrix::<f32, TD, 1>::zeros());

        for i in 0..matrix.num_cells {
            let mut sum = SMatrix::zeros();

            for k in 0..matrix.max_neighbors {
                let slot = k * matrix.num_cells + i;
                let j = matrix.col_indices.values[slot];

                if j != MATRIX_INVALID_IDX {
                    sum += matrix.values.values[slot] * x.values[j as usize];
                }
            }

            y.values[i] = sum;
        }

        Ok(())
    }

    fn matvec_transpose<const TD: usize>(
        &self,
        matrix: &crate::fv_implicit::BlockEllMatrix<Self, TD>,
        x: &Self::Storage<SMatrix<f32, TD, 1>>,
        y: &mut Self::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<()>
    where
        Self: Sized {
        y.values.fill(SMatrix::<f32, TD, 1>::zeros());

        for i in 0..matrix.num_cells {
            for k in 0..matrix.max_neighbors {
                let slot = k * matrix.num_cells + i;
                let j = matrix.col_indices.values[slot];

                if j != MATRIX_INVALID_IDX {
                    y.values[j as usize] += matrix.values.values[slot] * x.values[j as usize];
                }
            }
        }


        Ok(())
    }
}