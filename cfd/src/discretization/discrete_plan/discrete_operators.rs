use crate::{discretization::{DiscretizationScheme, Grid}, execution_planner::execution_graph::Operation};


#[derive(Debug)]
pub enum DiscretizedOperator {
    FdmDivergence {
        dx: f32,
        dy: f32,
        nx: usize,
        ny: usize,
    },
    FdmLaplacian,
    FdmGradient
}

impl DiscretizedOperator {
    pub fn from_scheme(scheme: &DiscretizationScheme, operation: &Operation, grid: &Grid) -> Option<Self> {
        match (scheme, operation) {
            (_, Operation::Input(..)) => None,
            (DiscretizationScheme::FiniteDifferences, Operation::Divergence) => Some(Self::FdmDivergence {
                dx: grid.dx,
                dy: grid.dy,
                nx: grid.nx,
                ny: grid.ny,
            }),
            (DiscretizationScheme::FiniteDifferences, Operation::Laplacian) => Some(Self::FdmLaplacian),
            (DiscretizationScheme::FiniteDifferences, Operation::Gradient) => Some(Self::FdmGradient),
            (DiscretizationScheme::FiniteDifferences, Operation::TimeIntegrator(..)) => todo!(),
        }
    }
}