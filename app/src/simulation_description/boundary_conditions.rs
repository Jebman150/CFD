use std::collections::HashMap;

use crate::simulation_description::physical_context::PhysicalValue;


#[derive(Debug)]
pub struct BoundaryConditions {
    pub boundary_walls: HashMap<Direction, BoundaryCondition>,
}

impl BoundaryConditions {
    pub fn no_slip(mut self, direction: Direction) -> Self {
        *self.boundary_walls
            .entry(direction)
            .or_insert(BoundaryCondition::NoSlipWall) = BoundaryCondition::NoSlipWall;
        self
    }

    pub fn velocity_inlet(mut self, direction: Direction, value: f32) -> Self {
        *self.boundary_walls
            .entry(direction)
            .or_insert(BoundaryCondition::VelocityInlet{value: PhysicalValue::velocity(value)}) = BoundaryCondition::VelocityInlet {value: PhysicalValue::velocity(value)};
        self
    }

    pub fn validate(&self, dimensions: usize) -> anyhow::Result<()> {
        let expected_bc_count = match dimensions {
            2 => 4,
            3 => 6,
            _ => return Err(anyhow::Error::msg(format!("Dimensionality is {}. This is not valid. Choose 2 or 3.", dimensions)))
        };
        anyhow::ensure!(
            expected_bc_count == self.boundary_walls.len(),
            "Dimension is {} but received {} boundary conditions. Expected {} boundary conditions.",
            dimensions,
            self.boundary_walls.len(),
            expected_bc_count
        );
        Ok(())
    }
}

impl Default for BoundaryConditions {
    fn default() -> Self {
        let default_conditions = vec![
            (Direction::Left, BoundaryCondition::VelocityInlet {value: PhysicalValue::velocity(1.0)}),
            (Direction::Right, BoundaryCondition::ZeroPressureGradient),
            (Direction::Top, BoundaryCondition::NoSlipWall),
            (Direction::Bottom, BoundaryCondition::NoSlipWall),
        ];
        Self {
            boundary_walls: HashMap::from_iter(default_conditions.into_iter())
        }
    }
}

#[derive(Debug)]
pub enum BoundaryCondition {
    VelocityInlet{
        value: PhysicalValue
    },
    FixedPressure{
        value: PhysicalValue
    },
    ZeroPressureGradient,
    NoSlipWall,
    SlipWall,

    // Future ideas:
    // FixedVelocity(pub PhysicalValue),
    // Periodic,
}


#[derive(Debug, Hash, PartialEq, Eq)]
pub enum Direction {
    Left,
    Right,
    Top,
    Bottom,
    Front,
    Back
}