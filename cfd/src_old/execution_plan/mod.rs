use std::{collections::HashMap, hash::Hash};

use anyhow::Ok;

use crate::global_id;


global_id!(NodeID);
global_id!(ValueID);
global_id!(VariableID);

pub struct ExecutionPlan<Op, Ty> {
    pub operations: Vec<Node<Op>>,
    pub values: HashMap<ValueID, ValueInfo<Ty>>,

    pub inputs: Vec<ValueID>,
    pub outputs: Vec<ValueID>,

    pub input_states: Vec<(VariableID, ValueID)>,
    pub output_states: Vec<(VariableID, ValueID)>,
}

pub struct Node<Op> {
    pub id: NodeID,
    pub operation: Op,
    pub inputs: Vec<ValueID>,
    pub output: ValueID,
}

pub struct ValueInfo<Ty> {
    pub producer: Option<NodeID>,
    pub type_info: Ty,
}

impl<Op, Ty> ExecutionPlan<Op, Ty> {
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            values: HashMap::new(),

            inputs: Vec::new(),
            outputs: Vec::new(),

            input_states: Vec::new(),
            output_states: Vec::new(),
        }
    }
    
    pub fn transform<BOp, BTy, OpTrafo: Fn(&BOp) -> anyhow::Result<Op>, TyTrafo: Fn(&ValueInfo<BTy>) -> anyhow::Result<ValueInfo<Ty>>>(
        other: &ExecutionPlan<BOp, BTy>,
        op_trafo: OpTrafo,
        ty_trafo: TyTrafo,
    ) -> anyhow::Result<Self> {
        let operations: Vec<Node<Op>> = other.operations.iter()
            .map(|n| Ok(Node {
                id: n.id,
                operation: op_trafo(&n.operation)?,
                inputs: n.inputs.clone(),
                output: n.output,
            }))
            .flatten()
            .collect();

        let values: HashMap<ValueID, ValueInfo<Ty>> = other.values.iter()
            .map(|(id, info)| Ok((*id, ty_trafo(info)?)))
            .flatten()
            .collect();

        Ok(Self {
            operations,
            values,
            inputs: other.inputs.clone(),
            outputs: other.outputs.clone(),
            input_states: other.input_states.clone(),
            output_states: other.output_states.clone(),
        })
    }
}

pub struct PlanBuilder<Op, Ty> {
    plan: ExecutionPlan<Op, Ty>,
    current_states: HashMap<VariableID, ValueID>,
}

impl<Op, Ty> PlanBuilder<Op, Ty> {
    pub fn new() -> Self {
        Self {
            plan: ExecutionPlan::new(),
            current_states: HashMap::new(),
        }
    }

    pub fn load(plan: ExecutionPlan<Op, Ty>) -> Self {
        let current_states = plan.output_states.iter()
            .map(|p| *p)
            .collect();

        Self {
            plan,
            current_states
        }
    }

    pub fn add_input(&mut self, ty: Ty) -> ValueID {
        let id = ValueID::new();
        self.plan.values.insert(id, ValueInfo {
            producer: None,
            type_info: ty
        });
        self.plan.inputs.push(id);
        id
    }

    pub fn add_operation(
        &mut self,
        operation: Op,
        inputs: Vec<ValueID>,
        output_ty: Ty,
    ) -> anyhow::Result<ValueID> {
        let output = ValueID::new();
        let id = NodeID::new();

        for id in inputs.iter() {
            anyhow::ensure!(
                self.plan.values.contains_key(id),
                "Tried inserting operation with input value {:?}. The value is not available yet!",
                id
            );
        }

        self.plan.values.insert(output, ValueInfo {
            producer: Some(id),
            type_info: output_ty
        });

        self.plan.operations.push(Node {
            id,
            operation,
            inputs,
            output
        });

        Ok(output)
    }

    pub fn operator_assign(
        &mut self,
        operation: Op,
        inputs: Vec<ValueID>,
        output_ty: Ty,
        output: VariableID,
    ) -> anyhow::Result<()> {
        let output_val = ValueID::new();
        let id = NodeID::new();

        for id in inputs.iter() {
            anyhow::ensure!(
                self.plan.values.contains_key(id),
                "Tried inserting operation with input value {:?}. The value is not available yet!",
                id
            );
        }

        let Some(var) = self.current_states.get_mut(&output) else {
            anyhow::bail!("Could not find variable {:?} to assign with value {:?}!", output, output_val);
        };

        self.plan.values.insert(output_val, ValueInfo {
            producer: Some(id),
            type_info: output_ty
        });

        *var = output_val;

        self.plan.operations.push(Node {
            id,
            operation,
            inputs,
            output: output_val
        });

        Ok(())
    }

    pub fn add_output(&mut self, value: ValueID) {
        self.plan.outputs.push(value);
    }

    pub fn add_variable(&mut self, ty: Ty) -> (VariableID, ValueID) {
        let id = VariableID::new();

        let initial_value = self.add_input(ty);

        self.current_states.insert(id, initial_value);

        (id, initial_value)
    }

    pub fn init_variable(&mut self, value_id: ValueID) -> anyhow::Result<VariableID> {
        let id = VariableID::new();

        let Some(_) = self.plan.values.get(&value_id) else {
            anyhow::bail!("Could not find value {:?} to initialize new variable {:?}!", value_id, id);
        };

        self.current_states.insert(id, value_id);

        Ok(id)
    }

    pub fn finish(mut self) -> anyhow::Result<ExecutionPlan<Op, Ty>> {
        for (variable, value) in self.current_states.iter() {
            self.plan.output_states.push((*variable, *value));
        }

        self = self.validate().map_err(|err| anyhow::anyhow!("Invalid execution plan: {:?}", err))?;
        
        Ok(self.plan)
    }

    fn validate(self) -> anyhow::Result<Self> {
        for (val_id, value_info) in self.plan.values.iter() {
            let Some(producer) = value_info.producer else {
                if !self.plan.inputs.contains(val_id) {
                    continue;
                }
                anyhow::bail!("No producer found for non-external input value {:?}!", val_id);
            };

            if let Some(_) = self.plan.operations.iter().find(|n| n.id == producer) {
                continue;
            }
            anyhow::bail!(
                "Could not find producer of value {:?} which should be {:?}!",
                val_id,
                producer
            );
        }

        for val in self.plan.inputs.iter() {
            let Some(value) = self.plan.values.get(val) else {
                anyhow::bail!("Could not find value info for input value {:?}!", val);
            };

            let Some(prod) = value.producer else {
                continue;
            };

            anyhow::bail!(
                "External input {:?} has a producer {:?}. External values should not have a producer!",
                val,
                prod
            );
        }

        for val in self.plan.outputs.iter() {
            let Some(_) = self.plan.values.get(val) else {
                anyhow::bail!("Could not find value info for output value {:?}!", val);
            };

            // Producer already checked
        }

        Ok(self)
    }
}

impl<Op: std::fmt::Debug, Ty> crate::logging::Dottable for ExecutionPlan<Op, Ty> {
    fn to_dot(&self, path: &str) {
        use std::fmt::Write;
        let mut dot = String::new();

        writeln!(&mut dot, "digraph ExecutionPlan {{").unwrap();
        writeln!(&mut dot, "    rankdir=TB;").unwrap();
        writeln!(&mut dot, "    node [fontname=\"Helvetica\"];").unwrap();

        for node in &self.operations {
            let label = format!(
                "Node {}\\n{:?}",
                node.id.0, node.operation
            );

            writeln!(
                &mut dot,
                "    node_{} [shape=box, style=filled, fillcolor=lightblue, label=\"{}\"];",
                node.id.0,
                label
            ).unwrap();
        }

        for (id, _) in self.values.iter() {
            let label = format!(
                "Value {}",
                id.0,
            );

            writeln!(
                &mut dot,
                "    value_{} [shape=ellipse, style=filled, fillcolor=lightyellow, label=\"{}\"];",
                id.0,
                label
            ).unwrap();
        }

        for node in &self.operations {
            for buffer in &node.inputs {
                writeln!(
                    &mut dot,
                    "    value_{} -> node_{};",
                    buffer.0,
                    node.id.0
                ).unwrap();
            }
            writeln!(
                &mut dot,
                "    node_{} -> value_{};",
                node.id.0,
                node.output.0
            ).unwrap();
        }

        writeln!(&mut dot, "}}").unwrap();

        std::fs::write(path, dot).expect("Failed to write execution plan");
        tracing::info!("Wrote execution plan dot to {}", path);
    }
}