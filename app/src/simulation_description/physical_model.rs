use crate::simulation_description::physical_context::{PhysicalValue, SIDimensions};



pub struct PhysicalModel {
    pub density: PhysicalValue,
}

impl PhysicalModel {
    pub fn validate(&self) -> anyhow::Result<()> {
        self.density.check_unit(SIDimensions::DENSITY)?;

        Ok(())
    }
}

impl Default for PhysicalModel {
    fn default() -> Self {
        Self {
            density: PhysicalValue::density(1000.0),
        }
    }
}