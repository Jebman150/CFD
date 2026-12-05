use core::panic;


pub struct DeviationReport {
    pub mae: f32,
    pub rmse: f32,
    pub max_err: f32,
    pub rel_err: f32,
    pub hamming_distance: usize,
    pub error_fraction: f32,
}

impl DeviationReport {
    pub fn analyse<T: Copy + std::ops::Sub<Output = T>>(
        actual: &[T],
        expected: &[T],
        tolerance: f32,
        norm: impl Fn(&T) -> f32,
    ) -> Self {
        let difference = actual.iter().zip(expected.iter()).map(|(a, e)| norm(&(*a - *e)));
        let mae = difference.clone().sum::<f32>() / actual.len() as f32;
        let rmse = difference.clone().map(|d| d * d).sum::<f32>() / actual.len() as f32;
        let max_err = difference.clone().reduce(f32::max).unwrap_or(0.);
        let rel_err = difference.clone().map(|d| d).sum::<f32>() / expected.iter().map(|e| norm(e)).sum::<f32>();
        let hamming_distance = difference.filter(|d| *d > tolerance).count();

        Self {
            mae,
            rmse,
            max_err,
            rel_err,
            hamming_distance,
            error_fraction: hamming_distance as f32 / actual.len() as f32,
        } 
    }
}

impl std::fmt::Display for DeviationReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Deviation report: ")?;
        writeln!(f, " - MAE: {}", self.mae)?;
        writeln!(f, " - RMSE: {}", self.rmse)?;
        writeln!(f, " - Max error: {}", self.max_err)?;
        writeln!(f, " - Relative error: {}", self.rel_err)?;
        writeln!(f, " - Non-passing elements: {}", self.hamming_distance)?;
        writeln!(f, " - Wrong fraction: {}", self.error_fraction)
    }
}

pub fn assert_fields_close<T: Copy + std::ops::Sub<Output = T> + std::fmt::Debug>(
    actual: &[T],
    expected: &[T],
    tolerance: f32,
    norm: impl Fn(&T) -> f32,
) -> anyhow::Result<()> {
    if actual.len() != expected.len() {
        panic!("Expected equal length. Got {} and {}", actual.len(), expected.len());
    };

    let report = DeviationReport::analyse(actual, expected, tolerance, norm);

    let mut precision = 0;
    while 10.0f32.powf(-(precision as f32)) > tolerance {
        precision += 1;
    }

    anyhow::ensure!(
        report.hamming_distance == 0,
        "Field did not meet the requirements. \n - Tolerance: {}\n - Report: {:.*}\n - Result: {:.*?}\n - Expected: {:.*?}",
        tolerance,
        precision,
        report,
        precision,
        actual,
        precision,
        expected,
    );

    Ok(())
}

pub fn assert_field_close_val<T: std::fmt::Debug>(
    actual: &[T],
    expected: &T,
    tolerance: f32,
    distance: impl Fn(&T, &T) -> f32,
) -> anyhow::Result<()> {
    for (i, result) in actual.iter().enumerate() {
        let error = distance(result, expected);

        anyhow::ensure!(
            error < tolerance,
            "Unexpected value {:?} at index {}: expected {:?}, distance {}",
            result,
            i,
            expected,
            error
        );
    }

    Ok(())
}

pub fn max_flux_divergence(
    mesh: &cfd::Mesh<2>,
    flux: &[nalgebra::SMatrix<f32, 1, 1>],
) -> f32 {
    let mut max_div: f32 = 0.0;

    for (cell_idx, cell) in mesh.cells.iter().enumerate() {
        let mut sum = 0.0;

        for face_id in &cell.faces {
            let face_idx = mesh.get_face_index(face_id);
            let face = &mesh.faces[face_idx];

            let sign = if face.owner == cell.id {
                1.0
            } else {
                -1.0
            };

            sum += sign * flux[face_idx].to_scalar();
        }

        let volume = mesh.cell_geometries[cell_idx].volume;

        max_div = max_div.max((sum / volume).abs());
    }

    max_div
}