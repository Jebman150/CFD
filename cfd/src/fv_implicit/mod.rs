use nalgebra::SMatrix;

use crate::backend::{BackendStorage, cpu::CPUStorage};


pub const MATRIX_INVALID_IDX: u32 = u32::MAX;
/// Represents a sparse matrix in Column-Major Block-ELLPACK format.
/// - `N`: Number of cells in the mesh
/// - `K`: Max non-zero blocks per cell (5 for pure quads: 1 self + 4 faces)
pub struct BlockEllMatrix<B: BackendStorage, const D: usize> {
    pub num_cells: usize,
    pub max_neighbors: usize, // K = 5 for pure quads

    /// Flat array of length: `max_neighbors * num_cells`
    /// Indexed by: `k * num_cells + cell_idx`
    pub col_indices: B::Storage<u32>,

    /// Flat array of length: `max_neighbors * num_cells * block_size`
    /// Each block is stored contiguously (B floats) for fast CPU cache access
    /// and direct mapping to `vec4<f32>` in WGSL when B = 4.
    pub values: B::Storage<f32>,

    pub source: B::Storage<SMatrix<f32, D, 1>>,
}

impl<const D: usize, B: BackendStorage<Storage<u32> = CPUStorage<u32>, Storage<f32> = CPUStorage<f32>, Storage<SMatrix<f32, D, 1>> = CPUStorage<SMatrix<f32, D, 1>>>> BlockEllMatrix<B, D> {
    pub fn get(&self, i: usize, j: usize) -> f32 {
        if i == j {
            return self.values.get_values()[i];
        }

        for k in 1..self.max_neighbors {
            let slot = k * self.num_cells + i;
            if self.col_indices.get_values()[slot] == j as u32 {
                return self.values.get_values()[slot];
            }
        }

        0.0
    }
}

impl<const D: usize, B: BackendStorage<Storage<u32> = CPUStorage<u32>, Storage<f32> = CPUStorage<f32>, Storage<SMatrix<f32, D, 1>> = CPUStorage<SMatrix<f32, D, 1>>>> std::fmt::Display for BlockEllMatrix<B, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "N: {}", self.num_cells)?;
        writeln!(f, "K: {}", self.max_neighbors)?;

        if self.num_cells < 50 {
            fn val_width<T: std::fmt::Display>(val: &T, f: &mut std::fmt::Formatter<'_>) -> usize {
                match f.precision() {
                    Some(precision) => format!("{:.1$}", val, precision)
                        .chars()
                        .count(),
                    None => format!("{:.2}", val).chars().count(),
                }
            }

            let (nrows, ncols) = (self.num_cells, self.num_cells);

            if nrows == 0 || ncols == 0 {
                return write!(f, "[ ]");
            }

            let mut max_length = 0;

            for i in 0..nrows {
                for j in 0..ncols {
                    max_length = max_length.max(val_width(&self.get(i, j), f));
                }
            }

            let max_length_with_space = max_length + 1;

            writeln!(f)?;
            writeln!(
                f,
                "  ┌ {:>width$} ┐",
                "",
                width = max_length_with_space * ncols - 1
            )?;

            for i in 0..nrows {
                write!(f, "  │")?;
                for j in 0..ncols {
                    let number_length = val_width(&self.get(i, j), f) + 1;
                    let pad = max_length_with_space - number_length;
                    write!(f, " {:>thepad$}", "", thepad = pad)?;
                    match f.precision() {
                        Some(precision) => {
                            write!(f, "{:.1$}", self.get(i, j), precision)?
                        }
                        None => write!(f, "{:.2}", self.get(i, j))?,
                    }
                }
                writeln!(f, " │")?;
            }

            writeln!(
                f,
                "  └ {:>width$} ┘",
                "",
                width = max_length_with_space * ncols - 1
            )?;
            writeln!(f)?;

            writeln!(f, "Source: {:?}", self.source.get_values())?;
            return writeln!(f)
        }

        writeln!(f, "Cols indices: {:?}", self.col_indices.get_values())?;
        writeln!(f, "Values: {:?}", self.values.get_values())?;
        writeln!(f, "Source: {:?}", self.source.get_values())
    }
}

impl<B: BackendStorage<Storage<u32> = CPUStorage<u32>, Storage<f32> = CPUStorage<f32>, Storage<SMatrix<f32, D, 1>> = CPUStorage<SMatrix<f32, D, 1>>>, const D: usize> std::fmt::Debug for BlockEllMatrix<B, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockEllMatrix: ")
            .field("\n - num_cells: ", &self.num_cells)
            .field("\n - max_neighbors: ", &self.max_neighbors)
            .field("\n - col_indices: ", &self.col_indices.get_values())
            .field("\n - values: ", &self.values.get_values())
            .field("\n - source: ", &self.source.get_values()).finish()
    }
}

#[cfg(test)]
mod test {
    use crate::{CPUBackend, backend::FieldOperations, fv_implicit::BlockEllMatrix, scalar};


    #[test]
    fn test_ell_format() {
        let backend = CPUBackend {};

        let matrix = BlockEllMatrix::<CPUBackend, 1> {
            num_cells: 4,
            max_neighbors: 5,
            col_indices: backend.upload(&[
                0, 1, 2, 3,
                1, 1, 3, 3,
                0, 0, 2, 2,
                2, 3, 2, 3,
                0, 1, 0, 1,
            ]),
            values: backend.upload(&[
                2.0,  2.0,  2.0,  2.0,
                -1.0,  0.0, -1.0,  0.0,
                0.0, -1.0,  0.0, -1.0,
                -1.0, -1.0,  0.0,  0.0,
                0.0,  0.0, -1.0, -1.0,
            ]),
            source: backend.upload(&[scalar!(0.0), scalar!(0.0), scalar!(0.0), scalar!(0.0)]),
        };

        println!("{matrix}");
    }
}