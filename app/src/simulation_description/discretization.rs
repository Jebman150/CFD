
pub enum DiscretizationScheme {
    StaggeredGrid {
        resolution: Vec<usize>,
    },
}

impl Default for DiscretizationScheme {
    fn default() -> Self {
        Self::StaggeredGrid {
            resolution: vec![20, 15]
        }
    }
}

impl DiscretizationScheme {
    pub fn validate(&self, dimensions: usize) -> anyhow::Result<()> {
        return match self {
            Self::StaggeredGrid { resolution } => Self::validate_staggered_grid(dimensions, &resolution),
        }
    }

    fn validate_staggered_grid(dimensions: usize, resolution: &[usize]) -> anyhow::Result<()> {
        anyhow::ensure!(
            resolution.len() == dimensions,
            "Resolution dimensionality mismatch: {} != {}",
            resolution.len(),
            dimensions
        );

        for &n in resolution {
            anyhow::ensure!(
                n > 0,
                "Resolution must be positive."
            );

            anyhow::ensure!(
                u32::try_from(n).is_ok(),
                "Resolution exceeds supported GPU indexing range."
            );
        }

        let total_cells = resolution.iter().try_fold(
            1usize,
            |acc, &n| acc.checked_mul(n),
        );

        anyhow::ensure!(
            total_cells.is_some(),
            "Total cell count overflows usize"
        );
        Ok(())
    }
}