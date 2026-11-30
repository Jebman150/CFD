use std::collections::HashMap;

use anyhow::Result;
use tracing::Value;

use crate::{discretization::{NumericalLowering, StorageLayoutGeneration, discrete_plan::{Axis, BufferID, DiscreteBuffer, DiscreteOp, DiscretePlan, DiscreteTy, DofSpace, DofSpaceID, EntityKind}, discrete_plan_builder::DiscretePlanBuilder, storage_layout::{DofSpaceLayout, StorageLayout}}, execution_plan::{Node, PlanBuilder, ValueID, ValueInfo}, math_planner::{execution_plan::{DerivativeComponent, ExecutionPlan, Operation, PlannedNode}, math_plan::{MathOp, MathPlan, MathTy}}, maths::{datatypes::ValueType, expressions::StorageType}};


pub struct StaggeredGrid {
    pub nx: usize,
    pub ny: usize,

    dof_spaces: HashMap<DofSpaceID, DofSpace>,
    entity_to_dof_space: HashMap<EntityKind, DofSpaceID>,
}

impl super::Discretization for StaggeredGrid {
    fn discretize(
        &self,
        math_plan: &MathPlan
    ) -> Result<DiscretePlan> {
        tracing::info!("Selected discretization scheme: Staggered grid - deriving representation for fields.");

        let operations: Vec<Node<DiscreteOp>> = math_plan.operations.iter()
            .map(|node| Node {
                id: node.id,
                operation: (&node.operation).into(),
                inputs: node.inputs.clone(),
                output: node.output,
            })
            .collect();

        let mut values = HashMap::new();
        for (id, val) in math_plan.values.iter() {
            values.insert(*id, self.represent_math_val(&operations, &values, val)?);
        }
        
        let mut builder: PlanBuilder<DiscreteOp, DiscreteTy> = PlanBuilder::load(transformed);
        tracing::info!("Math plan successfully transformed. Checking for representation matching.");




        for node in execution_plan.nodes.iter().cloned() {
            let input_ids: Vec<BufferID> = 
            match node.operation {
                Operation::PersistentField(..) => vec![],
                _ => {
                    node.input.iter()
                        .map(|n| *builder.node_outputs.get(n).unwrap())
                        .collect()
                }
            };

            let inputs: Vec<DiscreteValue> = input_ids.iter()
                    .map(|b| &builder.buffers.get(b).expect("Buffer has not been discretized yet!").representation)
                    .cloned()
                    .collect();
                
            let Some(repr) = self.lower(&mut builder, node.clone(), &inputs, node.output_type)? else { continue; };

            let is_persistent = execution_plan.labeled_nodes.values().find(|id| **id == node.id).is_some();

            let buffer_id = BufferID::new();
            let discrete_buffer = DiscreteBuffer {
                id: buffer_id,
                producer: node.id,
                is_persistent,
                representation: repr
            };

            tracing::info!("Discretized node ({}) output to buffer ({}): {:?}", node.id.0, buffer_id.0, discrete_buffer);
            builder.buffers.insert(
                buffer_id,
                discrete_buffer
            );
            builder.node_outputs.insert(
                node.id,
                buffer_id
            );
            if let Some(op) = DiscreteOperation::transform(node.operation)? {
                builder.nodes.push(DiscreteNode {
                    id: node.id,
                    operation: op,
                    input_buffers: input_ids,
                    output_buffer: buffer_id,
                })
            }
        }

        for (_, node) in execution_plan.labeled_nodes.iter() {
            let buffer = *builder.node_outputs.get(node).unwrap();
            builder.persistent_buffers.push(buffer);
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

    fn represent_math_val(
        &self,
        operations: &Vec<Node<DiscreteOp>>,
        discretized_values: &HashMap<ValueID, ValueInfo<DiscreteTy>>,
        math_val: &ValueInfo<MathTy>
    ) -> anyhow::Result<ValueInfo<DiscreteTy>> {
        let Some(producer_id) = math_val.producer else {
            return Ok(ValueInfo {
                producer: None,
                type_info: self.represent_input(&math_val.type_info)?
            });
        };

        let Some(producer_node) = operations.iter().find(|n| n.id == producer_id) else {
            anyhow::bail!("Could not find producer {:?} for value in math plan!", producer_id);
        };

        let producer_inputs: Vec<DiscreteTy> = producer_node.inputs.iter()
            .map(|i| 
                discretized_values.get(i)
                .map(|info| info.type_info.clone())
            )
            .flatten()
            .collect();

        let Some(repr) = self.lower(producer_node, &producer_inputs, &math_val.type_info)? else {
            return Ok(ValueInfo {
                producer: None,
                type_info: self.represent_input(&math_val.type_info)?
            });
        };

        Ok(ValueInfo {
            producer: math_val.producer,
            type_info: repr
        })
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
                builder.ensure_representation(node.id, node.input[0], &inputs[0], &required_vector_representation)?;
                builder.ensure_representation(node.id, node.input[1], &inputs[1], &required_vector_representation)?;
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
                builder.ensure_representation(node.id, node.input[0], &inputs[0], &required_matrix_representation)?;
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
        math_ty: &MathTy,
    ) -> Result<DiscreteTy> {
        match math_ty {
            MathTy::Scalar => Ok(DiscreteTy {
                components: vec![
                    *self.entity_to_dof_space.get(&EntityKind::Cell).unwrap()
                ],
            }),
            MathTy::Vector => Ok(DiscreteTy {
                components: vec![
                    *self.entity_to_dof_space.get(&EntityKind::Face(Axis::X)).unwrap(),
                    *self.entity_to_dof_space.get(&EntityKind::Face(Axis::Y)).unwrap()
                ],
            }),
            MathTy::Matrix => Ok(DiscreteTy {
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
        node: &Node<DiscreteOp>,
        inputs: &[DiscreteTy],
        output_type: &MathTy,
    ) -> Result<Option<DiscreteTy>> {
        match node.operation {
            Operation::PersistentField(..) => self.represent_input(output_type).map(|v| Some(v)),
            Operation::Divergence => self.derive_divergence(&inputs[0]).map(|v| Some(v)),
            Operation::Laplacian => self.derive_laplacian(&inputs[0]).map(|v| Some(v)),
            Operation::Gradient => self.derive_gradient(&inputs[0]).map(|v| Some(v)),
            Operation::SolvePDE(_) => Ok(None),
            Operation::TimeIntegrator(_) => Ok(None),
            _ => self.derive_arithmetic(node, inputs).map(|v| Some(v)),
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