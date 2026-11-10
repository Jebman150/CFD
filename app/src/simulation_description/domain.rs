use crate::simulation_description::physical_context::PhysicalValue;


#[derive(Debug)]
pub struct Domain {
    pub dimensions: usize,
    pub size: Vec<PhysicalValue>,
}

impl Domain {
    pub fn new_2d() -> Self {
        Self {
            dimensions: 2,
            size: vec![PhysicalValue::meter(1.0); 2]
        }
    }

    pub fn new_3d() -> Self {
        Self {
            dimensions: 3,
            size: vec![PhysicalValue::meter(1.0); 3]
        }
    }

    pub fn size(mut self, x: f32, y: f32) -> Self {
        self.size[0] = PhysicalValue::meter(x);
        self.size[1] = PhysicalValue::meter(y);
        self
    }

    pub fn size_3d(mut self, x: f32, y: f32, z: f32) -> Self {
        self.size[0] = PhysicalValue::meter(x);
        self.size[1] = PhysicalValue::meter(y);
        self.size[2] = PhysicalValue::meter(z);
        self
    }
}

impl Default for Domain {
    fn default() -> Self {
        Self {
            dimensions: 2,
            size: vec![PhysicalValue::meter(1.0); 2]
        }
    }
}