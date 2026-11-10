use std::{collections::HashMap, sync::Arc};

use wgpu::{BindGroup, CommandEncoder, ComputePass};

use crate::{GPUResource, core::{compute_shader_manager::ComputeKernel, wgpu_context::WGPUContext}, kernel_definition::ElementType};

pub enum PlannedOperation {
    Dispatch(PlannedDispatch),
    GlobalBarrier,
    ReadBack(Box<dyn GPUResource>),
}

pub struct ExecutionPlan {
    operations: Vec<PlannedOperation>,
    parameter_arena: ParameterArena,
}

impl ExecutionPlan {
    pub fn new(operations: Vec<PlannedOperation>, parameter_arena: ParameterArena) -> Self {
        Self {
            operations,
            parameter_arena
        }
    }

    pub fn encode(&self, wgpu_context: &WGPUContext, mut encoder: CommandEncoder) -> CommandEncoder {
        tracing::debug!("Start of compute pass");
        let mut compute_pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Execution plan compute pass"),
                timestamp_writes: None,
            });

        for op in self.operations.iter() {
            match op {
                PlannedOperation::Dispatch(d) => d.dispatch(&mut compute_pass),
                PlannedOperation::GlobalBarrier => {
                    drop(compute_pass);
                    encoder = self.refresh(wgpu_context, encoder);
                    compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Execution plan compute pass"),
                        timestamp_writes: None,
                    });
                },
                PlannedOperation::ReadBack(res) => {
                    self.read_back(wgpu_context, res);
                }
            }
        }
        tracing::debug!("End of compute pass");
        drop(compute_pass);
        encoder
    }

    fn refresh(&self, wgpu_context: &WGPUContext, encoder: CommandEncoder) -> CommandEncoder {
        wgpu_context.queue.submit([encoder.finish()]);
        wgpu_context.device.create_command_encoder(&wgpu::wgt::CommandEncoderDescriptor{
            label: None,
        })
    }

    fn read_back(&self, wgpu_context: &WGPUContext, res: &Box<dyn GPUResource>) {
        let staging_buffer = wgpu_context.device.create_buffer(
            &wgpu::BufferDescriptor {
                label: Some("Readback staging buffer"),
                size: res.buffer_ref().size(),
                usage: wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            },
        );

        let mut encoder = wgpu_context.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("Readback encoder"),
            },
        );

        encoder.copy_buffer_to_buffer(
            &res.buffer_ref(),
            0,
            &staging_buffer,
            0,
            staging_buffer.size(),
        );

        wgpu_context.queue.submit(Some(encoder.finish()));

        let slice = staging_buffer.slice(..);

        let (tx, rx) = std::sync::mpsc::channel();

        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });

        wgpu_context.device.poll(wgpu::wgt::PollType::Wait { submission_index: None, timeout: None }).unwrap();

        rx.recv().unwrap().unwrap();

        let mapped = slice.get_mapped_range().unwrap();

        let result = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();

        drop(mapped);
        staging_buffer.unmap();

        println!("Read back buffer: \n{:?}", result);
    }
}

pub struct PlannedDispatch {
    pub kernel: Arc<ComputeKernel>,
    pub bindings: KernelBindings,
    pub size: DispatchSize,
    pub local_parameter_index_offset: HashMap<ElementType, wgpu::Buffer>,
    pub global_index_buffer: Option<wgpu::Buffer>,
}

impl PlannedDispatch {
    pub fn dispatch(&self, compute_pass: &mut ComputePass) {
        compute_pass.set_pipeline(&self.kernel.pipeline);
        for (index, bg) in self.bindings.bind_groups.iter().enumerate() {
            compute_pass.set_bind_group(index as u32, bg, &[]);
        }

        compute_pass.dispatch_workgroups(self.size.0, self.size.1, self.size.2);
        tracing::debug!("Dispatched {}", self.kernel.definition.name);
    }
}

pub struct DispatchSize(pub u32, pub u32, pub u32);

pub struct KernelBindings {
    pub bind_groups: Vec<BindGroup>,
}

pub struct ParameterArena {
    buffer_map: HashMap<ElementType, wgpu::Buffer>,
}

impl ParameterArena {
    pub fn new(buffer_map: HashMap<ElementType, wgpu::Buffer>) -> Self {
        Self {
            buffer_map
        }
    }

    pub fn get_buffer_ref(&self, element_type: &ElementType) -> &wgpu::Buffer {
        self.buffer_map.get(element_type).expect(&format!("No parameter buffer initialized for type {:?}.", element_type))
    }
}