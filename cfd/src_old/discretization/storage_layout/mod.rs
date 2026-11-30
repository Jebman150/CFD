use std::collections::HashMap;

use crate::discretization::discrete_plan::DofSpaceID;



pub struct StorageLayout {
    pub dof_space_layouts: HashMap<DofSpaceID, DofSpaceLayout>,
}

pub struct DofSpaceLayout {
    pub id: DofSpaceID,
    pub dimensions: [usize; 2],
    pub strides: [usize; 2],
    pub element_count: usize,
}