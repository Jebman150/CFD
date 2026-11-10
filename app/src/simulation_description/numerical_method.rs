use std::any;



pub enum NumericalMethod {
    ConjugateGradientSolver{
        fixed_iteration_count: usize
    }
}

impl Default for NumericalMethod {
    fn default() -> Self {
        Self::ConjugateGradientSolver {
            fixed_iteration_count: 30
        }
    }
}

impl NumericalMethod {
    pub fn validate(&self) -> anyhow::Result<()> {
        match self {
            Self::ConjugateGradientSolver { fixed_iteration_count } => {
                anyhow::ensure!(*fixed_iteration_count > 0, "Solver iteration count must be greater than zero. (got {})", fixed_iteration_count);
            }
        }
        Ok(())
    }
}