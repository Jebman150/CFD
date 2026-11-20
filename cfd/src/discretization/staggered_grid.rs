use std::collections::HashMap;

use anyhow::Result;

use crate::{discretization::{NumericalLowering, StorageLayoutGeneration, discrete_plan::{Axis, DiscreteBuffer, DiscretePlan, DiscreteValue, DofSpace, DofSpaceID, EntityKind}, discrete_plan_builder::DiscretePlanBuilder, storage_layout::{DofSpaceLayout, StorageLayout}}, execution_planner::execution_plan::{DerivativeComponent, DerivativeTerm, ExecutionPlan, Operation, PlannedNode}, maths::datatypes::ValueType};


pub struct StaggeredGrid {
    pub nx: usize,
    pub ny: usize,

    dof_spaces: HashMap<DofSpaceID, DofSpace>,
    entity_to_dof_space: HashMap<EntityKind, DofSpaceID>,
}

impl super::Discretization for StaggeredGrid {
    fn discretize(
        &self,
        execution_plan: &ExecutionPlan
    ) -> Result<DiscretePlan> {
        tracing::info!("Selected discretization scheme: Staggered grid - deriving representation for fields.");
        let mut builder = DiscretePlanBuilder::from_copy(execution_plan)?;

        for b in execution_plan.global_inputs.values() {
            let buffer = execution_plan.buffers.get(b).unwrap();
            let discrete_buffer = DiscreteBuffer { id: *b, representation: self.represent_input(buffer.value_type)? };
            tracing::info!("Discretized buffer ({}) to {:?}", b.0, discrete_buffer);
            builder.buffers.insert(
                *b,
                discrete_buffer
            );
        }

        for node in execution_plan.nodes.iter().cloned() {
            let inputs: Vec<DiscreteValue> = node.input_buffers.iter().map(|b| &builder.buffers.get(b).expect("Buffer has not been discretized yet!").representation).cloned().collect();
            let output_type = execution_plan.buffers.get(&node.output_buffer).unwrap().value_type;
            let Some(repr) = self.lower(&mut builder, node.clone(), &inputs, output_type)? else { continue; };
            let discrete_buffer = DiscreteBuffer { id: node.output_buffer, representation: repr };
            tracing::info!("Discretized buffer ({}) to {:?}", node.output_buffer.0, discrete_buffer);
            builder.buffers.insert(
                node.output_buffer,
                discrete_buffer
            );
        }

        Ok(builder.finish())
    }
}

impl StaggeredGrid {
    pub fn new(nx: usize, ny: usize) -> Self {
        let mut dof_spaces = HashMap::new();
        let mut entity_to_dof_space = HashMap::new();
        
        let cell_id = DofSpaceID::new();
        dof_spaces.insert(
            cell_id,
            DofSpace {
                id: cell_id,
                entity: EntityKind::Cell,
                basis: None,
            }
        );
        entity_to_dof_space.insert(EntityKind::Cell, cell_id);

        let x_face_id = DofSpaceID::new();
        dof_spaces.insert(
            x_face_id,
            DofSpace {
                id: x_face_id,
                entity: EntityKind::Face(Axis::X),
                basis: None,
            }
        );
        entity_to_dof_space.insert(EntityKind::Face(Axis::X), x_face_id);

        let y_face_id = DofSpaceID::new();
        dof_spaces.insert(
            y_face_id,
            DofSpace {
                id: y_face_id,
                entity: EntityKind::Face(Axis::Y),
                basis: None,
            }
        );
        entity_to_dof_space.insert(EntityKind::Face(Axis::Y), y_face_id);

        let vertex_id = DofSpaceID::new();
        dof_spaces.insert(
            vertex_id,
            DofSpace {
                id: vertex_id,
                entity: EntityKind::Vertex,
                basis: None,
            }
        );
        entity_to_dof_space.insert(EntityKind::Vertex, vertex_id);
        
        Self {
            nx,
            ny,
            dof_spaces,
            entity_to_dof_space,
        }
    }

    fn derive_arithmetic(
        &self,
        builder: &mut DiscretePlanBuilder,
        node: PlannedNode,
        inputs: &[DiscreteValue]
    ) -> Result<DiscreteValue> {
        if inputs.is_empty() {
            anyhow::bail!("Arithmetic operation requires inputs");
        }

        if node.operation == Operation::Mul {
            if inputs[0].components.len() == 2 && inputs[1].components.len() == 2 {
                let required_vector_representation = DiscreteValue {
                    components: vec![
                        *self.entity_to_dof_space.get(&EntityKind::Cell).unwrap(),
                        *self.entity_to_dof_space.get(&EntityKind::Cell).unwrap(),
                    ],
                };
                builder.ensure_representation(node.id, node.input_buffers[0], &inputs[0], &required_vector_representation)?;
                builder.ensure_representation(node.id, node.input_buffers[1], &inputs[1], &required_vector_representation)?;
            }
            if inputs[0].components.len() == 4 && inputs[1].components.len() == 2 {
                let required_matrix_representation = DiscreteValue {
                    components: vec![
                        inputs[1].components[0],
                        inputs[1].components[0],
                        inputs[1].components[1],
                        inputs[1].components[1],
                    ],
                };
                tracing::info!("Generated required matrix representation: {:?}", required_matrix_representation);
                tracing::info!("For matrix vector product with: {:?}", inputs[1]);
                builder.ensure_representation(node.id, node.input_buffers[0], &inputs[0], &required_matrix_representation)?;
                return Ok(inputs[1].clone())
            }
        }

        Ok(inputs[0].clone())
    }

    fn derive_differential(
        &self,
        input: &DiscreteValue,
        diff_scheme: HashMap<ValueType, Vec<DerivativeComponent>>,
    ) -> Result<DiscreteValue> {
        let input_entities: Vec<&EntityKind> = input.components.iter().map(|c| &self.dof_spaces.get(c).unwrap().entity).collect();

        let input_type = input.get_value_type();

        let scheme = diff_scheme
            .get(&input_type)
            .ok_or_else(|| anyhow::anyhow!(
                "No differential scheme found for {:?}",
                input_type
            ))?;

        Ok(DiscreteValue {
            components: scheme.iter()
                .map(|component| {
                    let kind = self.derive_partial_derivative(&input_entities[component.terms[0].component], &component.terms[0].axis);
                    for t in component.terms.iter() {
                        anyhow::ensure!(
                            kind == self.derive_partial_derivative(&input_entities[t.component], &t.axis),
                            "Invalid dff operator! Mismatch of entity kinds."
                        )
                    }
                    Ok(kind)
                })
                .flatten()
                .map(|entity| *self.entity_to_dof_space.get(&entity).unwrap())
                .collect(),
        })
    }

    fn derive_laplacian(
        &self,
        input: &DiscreteValue
    ) -> Result<DiscreteValue> {
        Ok(input.clone())
    }

    fn derive_gradient(
        &self,
        input: &DiscreteValue,
    ) -> Result<DiscreteValue> {
        let diff_scheme = Operation::Gradient.get_derivative_scheme();
        self.derive_differential(input, diff_scheme)
    }

    fn derive_divergence(
        &self,
        input: &DiscreteValue,
    ) -> Result<DiscreteValue> {
        let diff_scheme = Operation::Divergence.get_derivative_scheme();
        self.derive_differential(input, diff_scheme)
    }

    fn derive_partial_derivative(
        &self,
        entity: &EntityKind,
        derive_axis: &Axis
    ) -> EntityKind {
        match entity {
            EntityKind::Cell => EntityKind::Face(*derive_axis),
            EntityKind::Face(face_axis) => {
                if face_axis == derive_axis {
                    EntityKind::Cell
                } else {
                    EntityKind::Vertex
                }
            },
            EntityKind::Vertex => EntityKind::Face(
                match derive_axis {
                    Axis::X => Axis::Y,
                    Axis::Y => Axis::X,
                }
            ),
        }
    }

    fn dimensions_of_space(&self, space: &DofSpace) -> [usize; 2] {
        match space.entity {
            EntityKind::Cell => [self.nx, self.ny],
            EntityKind::Face(axis) => match axis {
                Axis::X => [self.nx + 1, self.ny],
                Axis::Y => [self.nx, self.ny + 1],
            },
            EntityKind::Vertex => [self.nx + 1, self.ny + 1],
        }
    }
}

impl NumericalLowering for StaggeredGrid {
    fn represent_input(
        &self,
        value_type: ValueType,
    ) -> Result<super::discrete_plan::DiscreteValue> {
        match value_type {
            ValueType::Scalar => Ok(DiscreteValue {
                components: vec![
                    *self.entity_to_dof_space.get(&EntityKind::Cell).unwrap()
                ],
            }),
            ValueType::Vector => Ok(DiscreteValue {
                components: vec![
                    *self.entity_to_dof_space.get(&EntityKind::Face(Axis::X)).unwrap(),
                    *self.entity_to_dof_space.get(&EntityKind::Face(Axis::Y)).unwrap()
                ],
            }),
            ValueType::Matrix => Ok(DiscreteValue {
                components: vec![
                    *self.entity_to_dof_space.get(&EntityKind::Cell).unwrap(),
                    *self.entity_to_dof_space.get(&EntityKind::Cell).unwrap(),
                    *self.entity_to_dof_space.get(&EntityKind::Cell).unwrap(),
                    *self.entity_to_dof_space.get(&EntityKind::Cell).unwrap()
                ],
            }),
        }
    }
    
    fn lower(
        &self,
        builder: &mut DiscretePlanBuilder,
        node: PlannedNode,
        inputs: &[DiscreteValue],
        output_type: ValueType,
    ) -> Result<Option<DiscreteValue>> {
        match node.operation {
            Operation::Input(_) => self.represent_input(output_type).map(|v| Some(v)),
            Operation::Divergence => self.derive_divergence(&inputs[0]).map(|v| Some(v)),
            Operation::Laplacian => self.derive_laplacian(&inputs[0]).map(|v| Some(v)),
            Operation::Gradient => self.derive_gradient(&inputs[0]).map(|v| Some(v)),
            Operation::SolvePDE(_) => Ok(None),
            Operation::TimeIntegrator(_) => Ok(None),
            _ => self.derive_arithmetic(builder, node, inputs).map(|v| Some(v)),
        }
    }
}

impl StorageLayoutGeneration for StaggeredGrid {
    fn generate_storage_layout(
        &self,
        _discrete_plan: &DiscretePlan,
    ) -> super::storage_layout::StorageLayout {
        StorageLayout {
            dof_space_layouts: self.dof_spaces.values()
                .map(|space| {
                    let dimensions = self.dimensions_of_space(space);
                    tracing::info!("Dimensions of space {}: {:?}", space.id.0, dimensions);
                    (
                        space.id,
                        DofSpaceLayout {
                            id: space.id,
                            dimensions: dimensions,
                            strides: [1, dimensions[0]],
                            element_count: dimensions.iter().product(),
                        }
                    )
                })
                .collect()
        }
    }
}