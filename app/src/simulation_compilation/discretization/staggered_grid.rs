use crate::{simulation_compilation::discretization::{DiscretizationIR, FieldDefinition, FieldID, OperatorDefinition, OperatorID, OperatorKind, SampleLocation, SpaceDefinition, SpaceID}, simulation_description::domain::Domain};



pub fn generate_staggered_grid_ir(domain: &Domain, resolution: &[usize]) -> DiscretizationIR {
    let mut spaces = Vec::new();

    let cell_center_space = SpaceID(0);
    spaces.push(SpaceDefinition {
        id: cell_center_space,
        location: SampleLocation::CellCenter,
        resolution: resolution.to_vec(),
    });

    let cell_face_spaces: Vec<SpaceID> = (0..domain.dimensions).into_iter()
        .map(|axis| {
            let id = SpaceID(spaces.len());
            let mut res = resolution.to_vec();
            res[axis] += 1;
            spaces.push(SpaceDefinition {
                id: id,
                location: SampleLocation::Face { axis },
                resolution: res,
            });
            id
        }).collect();

    
    let pressure_field = FieldDefinition {
        id: FieldID(0),
        name: "Pressure".to_string(),
        components: vec![cell_center_space],
    };

    let velocity_field = FieldDefinition {
        id: FieldID(1),
        name: "Velocity".to_string(),
        components: cell_face_spaces.clone(),
    };


    let operators = vec![
        OperatorDefinition {
            id: OperatorID(0),
            kind: OperatorKind::Divergence,
            input: cell_face_spaces.clone(),
            output: vec![cell_center_space]
        },
        OperatorDefinition {
            id: OperatorID(1),
            kind: OperatorKind::Gradient,
            input: vec![cell_center_space],
            output: cell_face_spaces.clone()
        },
        OperatorDefinition {
            id: OperatorID(2),
            kind: OperatorKind::Laplacian,
            input: vec![cell_center_space],
            output: vec![cell_center_space]
        },
    ];

    DiscretizationIR {
        spaces,
        fields: vec![pressure_field, velocity_field],
        operators
    }
}