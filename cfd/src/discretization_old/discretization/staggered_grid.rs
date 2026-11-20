use crate::{discretization_old::{buffer_storage_layout::{Axis, BufferLayout}, discretization::{CPUDiscretization, Discretization, create_cell_located_metadata, create_face_located_metadata, general_kernels::{BinaryOp, ElementwiseBinaryKernel, ElementwiseUnaryKernel, UnaryOp}}}, execution_planner::execution_plan::Operation, maths::datatypes::ValueType};

mod kernels;

pub struct StaggeredGrid {
    pub nx: usize,
    pub ny: usize,
}

impl Discretization for StaggeredGrid {
    fn create_buffer_layout(
        &self,
        value_type: ValueType,
    ) -> BufferLayout {
        match value_type {
            ValueType::Scalar => {
                BufferLayout::Scalar { meta:
                    create_cell_located_metadata(self.nx, self.ny)
                }
            },
            ValueType::Vector => {
                BufferLayout::Vector { components: [
                    create_face_located_metadata(self.nx, self.ny, Axis::X),
                    create_face_located_metadata(self.nx, self.ny, Axis::Y)
                ]}
            },
            ValueType::Matrix => {
                BufferLayout::Matrix { components: [
                    create_cell_located_metadata(self.nx, self.ny),
                    create_cell_located_metadata(self.nx, self.ny),
                    create_cell_located_metadata(self.nx, self.ny),
                    create_cell_located_metadata(self.nx, self.ny)
                ]}
            },
        }
    }
}

impl CPUDiscretization for StaggeredGrid {
    fn compile_kernel(
        &self,
        node: &crate::execution_planner::execution_plan::PlannedNode,
        settings: &crate::SimulationSettings,
    ) -> anyhow::Result<Option<Box<dyn crate::simulation_program::cpu::cpu_program::CPUKernel>>> {
        let domain = &settings.domain;

        let dx = domain.get_x_range() / self.nx as f32;
        let dy = domain.get_y_range() / self.ny as f32;

        match &node.operation {
            Operation::Divergence => Ok(Some(
                Box::new(kernels::divergence::StaggeredDivergenceKernel::new(dx, dy, self.nx, &node.input_buffers, node.output_buffer))
            )),
            Operation::Input(..) => Ok(None),
            Operation::Laplacian => todo!(),
            Operation::Gradient => Ok(Some(
                Box::new(kernels::gradient::StaggeredGradientKernel::new(dx, dy, self.nx, self.ny, &node.input_buffers, node.output_buffer))
            )),
            Operation::TimeIntegrator(field_id) => todo!(),
            Operation::SolvePDE( node) => todo!(),
            Operation::Mul => Ok(Some(Box::new(ElementwiseBinaryKernel::new(&node.input_buffers, node.output_buffer, BinaryOp::Mul)))),
            Operation::Add => Ok(Some(Box::new(ElementwiseBinaryKernel::new(&node.input_buffers, node.output_buffer, BinaryOp::Add)))),
            Operation::Sub => Ok(Some(Box::new(ElementwiseBinaryKernel::new(&node.input_buffers, node.output_buffer, BinaryOp::Sub)))),
            Operation::Scale(factor) => Ok(Some(
                Box::new(ElementwiseUnaryKernel::new(&node.input_buffers, node.output_buffer, UnaryOp::Scale(*factor)))
            )),
            Operation::Neg => Ok(Some(
                Box::new(ElementwiseUnaryKernel::new(&node.input_buffers, node.output_buffer, UnaryOp::Neg))
            )),
        }
    }
}