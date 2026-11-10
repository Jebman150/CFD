use crate::simulation_description::{
    boundary_conditions::BoundaryConditions,
    discretization::DiscretizationScheme,
    domain::Domain,
    numerical_method::NumericalMethod,
    physical_model::PhysicalModel
};

pub mod physical_context;
pub mod domain;
pub mod physical_model;
pub mod boundary_conditions;
pub mod discretization;
pub mod numerical_method;

pub struct SimulationDescription {
    // Physical description:
    pub domain: Domain,
    pub physical_model: PhysicalModel,
    pub boundary_conditions: BoundaryConditions,
    
    // Numerical description:
    pub discretization: DiscretizationScheme,
    pub numerical_method: NumericalMethod,
}

impl SimulationDescription {
    pub fn new() -> Self {
        Self {
            domain: Domain::default(),
            physical_model: PhysicalModel::default(),
            boundary_conditions: BoundaryConditions::default(),
            discretization: DiscretizationScheme::default(),
            numerical_method: NumericalMethod::default(),
        }
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        let dimensions = self.domain.dimensions;

        self.physical_model.validate()
            .map_err(|e| anyhow::Error::msg(format!("Invalid physical model: {}", e)))?;
        tracing::info!("Physical model: OK.");

        self.boundary_conditions.validate(dimensions)
            .map_err(|e| anyhow::Error::msg(format!("Invalid boundary conditions: {}", e)))?;
        tracing::info!("Boundary conditions: OK.");

        self.discretization.validate(dimensions)
            .map_err(|e| anyhow::Error::msg(format!("Invalid discretization: {}", e)))?;
        tracing::info!("Discretization scheme: OK.");

        self.numerical_method.validate()
            .map_err(|e| anyhow::Error::msg(format!("Invalid numerical methods: {}", e)))?;
        tracing::info!("Numerical methods: OK.");

        Ok(())
    }
}