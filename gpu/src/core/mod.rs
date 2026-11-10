use std::collections::HashMap;

use pollster::FutureExt;
use wgpu::{CommandEncoder, wgt::CommandEncoderDescriptor};

use crate::{core::{compute_shader_manager::ComputeShaderManager, execution_plan::{plan::ExecutionPlan, planner::ExecutionPlanner}, wgpu_context::WGPUContext}, kernel_definition::{ElementType, KernelDefinition}, resources::*};

pub mod wgpu_context;
pub mod kernel_definition;
pub mod compute_shader_manager;

pub mod compiler;
pub mod execution_plan;
pub mod kernel_preperation;

#[derive(Debug, Default, Clone, Copy, Hash, PartialEq, Eq)]
pub struct ComputeKernelID (pub usize);

pub struct GPU {
    wgpu_context: wgpu_context::WGPUContext,
    compute_shader_manager: ComputeShaderManager,
    global_scalars: HashMap<ElementType, GPUScalarBuffer>,
}

impl GPU {
    pub fn new() -> anyhow::Result<Self> {
        let wgpu_context = wgpu_context::WGPUContext::new().block_on()?;

        Ok(Self {
            wgpu_context,
            compute_shader_manager: ComputeShaderManager::new(),
            global_scalars: HashMap::new()
        })
    }

    pub fn record_execution<F>(&self, recording: F) -> ExecutionPlan
    where 
        F: FnOnce(&mut ExecutionPlanner),
    {
        let mut planner = ExecutionPlanner::new(&self.wgpu_context, &self.compute_shader_manager, &self.global_scalars);
        recording(&mut planner);
        planner.finish()
    }

    pub fn execute_plan(&self, execution_plan: &ExecutionPlan) -> anyhow::Result<()> {
        let mut command_encoder = self.create_encoder();
        command_encoder = execution_plan.encode(&self.wgpu_context, command_encoder);
        self.finish_encoding(command_encoder);
        Ok(())
    }

    pub fn execute_kernel(&self, id: ComputeKernelID, args: KernelArguments, work_size: (u32, u32, u32)) {
        let mut planner = ExecutionPlanner::new(&self.wgpu_context, &self.compute_shader_manager, &self.global_scalars);
        
        planner.execute(id, args, work_size);
        let plan = planner.finish();

        let mut command_encoder = self.create_encoder();

        command_encoder = plan.encode(&self.wgpu_context, command_encoder);
        
        self.finish_encoding(command_encoder);
    }

    pub fn create_encoder(&self) -> CommandEncoder {
        self.wgpu_context.device.create_command_encoder(&CommandEncoderDescriptor{
            label: None,
        })
    }

    pub fn finish_encoding(&self, encoder: CommandEncoder) {
        self.wgpu_context.queue.submit([encoder.finish()]);
    }

    pub fn read_back<T: bytemuck::Pod>(&self, array: &GPUArray<T>) -> anyhow::Result<Vec<T>> {
        let staging_buffer = self.wgpu_context.device.create_buffer(
            &wgpu::BufferDescriptor {
                label: Some("Readback staging buffer"),
                size: array.size_bytes(),
                usage: wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            },
        );

        let mut encoder = self.wgpu_context.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("Readback encoder"),
            },
        );

        encoder.copy_buffer_to_buffer(
            &array.buffer_ref(),
            0,
            &staging_buffer,
            0,
            staging_buffer.size(),
        );

        self.wgpu_context.queue.submit(Some(encoder.finish()));

        let slice = staging_buffer.slice(..);

        let (tx, rx) = std::sync::mpsc::channel();

        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });

        self.wgpu_context.device.poll(wgpu::wgt::PollType::Wait { submission_index: None, timeout: None })?;

        rx.recv()??;

        let mapped = slice.get_mapped_range()?;

        let result = bytemuck::cast_slice::<u8, T>(&mapped).to_vec();

        drop(mapped);
        staging_buffer.unmap();

        Ok(result)
    }

    pub fn read_back_scalar<T: bytemuck::Pod + Default + std::fmt::Debug>(&self, scalar: &GPUScalar<T>) -> anyhow::Result<T>
    where 
        ElementType: From<T>
    {
        let Some(source) = self.global_scalars.get(&ElementType::from(T::default())) else {
            panic!("Missing global scalar buffer for value {:?}", ElementType::from(T::default()));
        };
        let staging_buffer = self.wgpu_context.device.create_buffer(
            &wgpu::BufferDescriptor {
                label: Some("Readback staging buffer"),
                size: source.buffer_ref().size(),
                usage: wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            },
        );

        let mut encoder = self.wgpu_context.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("Readback encoder"),
            },
        );

        encoder.copy_buffer_to_buffer(
            &source.buffer_ref(),
            0,
            &staging_buffer,
            0,
            staging_buffer.size(),
        );

        self.wgpu_context.queue.submit(Some(encoder.finish()));

        let slice = staging_buffer.slice(..);

        let (tx, rx) = std::sync::mpsc::channel();

        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });

        self.wgpu_context.device.poll(wgpu::wgt::PollType::Wait { submission_index: None, timeout: None })?;

        rx.recv()??;

        let mapped = slice.get_mapped_range()?;

        let result = bytemuck::cast_slice::<u8, T>(&mapped).to_vec();

        drop(mapped);
        staging_buffer.unmap();

        println!("Read: {:?}", result);

        Ok(result[scalar.get_index() as usize])
    }

    pub fn write_global_scalar<T>(&mut self, scalar: &GPUScalar<T>, value: T)
    where
        T: bytemuck::Pod + Default + std::fmt::Debug,
        ElementType: From<T>
    {
        let Some(source) = self.global_scalars.get_mut(&ElementType::from(T::default())) else {
            panic!("Missing global scalar buffer for value {:?}", ElementType::from(T::default()));
        };

        source.write(scalar.get_index() as usize, bytemuck::bytes_of(&value));
        source.update(&self.wgpu_context);
    }

    pub fn write_array_from_slice<T>(&self, array: &GPUArray<T>, data: &[T])
    where
        T: bytemuck::Pod + Default + std::fmt::Debug
    {
        self.wgpu_context.queue.write_buffer(
            array.buffer_ref(),
            0,
            bytemuck::cast_slice(data)
        );
    }

    pub fn compile_kernel(&mut self, kernel_def: KernelDefinition) -> ComputeKernelID {
        let layout_description = compiler::layout_compiler::compile_kernel_layout(&kernel_def);
        tracing::debug!("Generated kernel layout ({}): {:?}", kernel_def.name, layout_description);
        let shader_code = compiler::wgsl_generator::generate_wgsl(&kernel_def, &layout_description);
        tracing::debug!("Generated shader code for kernel {}: \n{}", kernel_def.name, shader_code);
        self.compute_shader_manager.compile_and_add(&self.wgpu_context, kernel_def, layout_description, shader_code, &self.global_scalars)
    }

    pub fn create_global_mut_scalar<T: Default + bytemuck::Pod + std::fmt::Debug>(&mut self, value: T) -> GPUScalar<T> 
    where 
        ElementType: From<T>
    {
        let buffer = self.global_scalars
            .entry(ElementType::from(T::default()))
            .or_insert(GPUScalarBuffer::new(&self.wgpu_context, std::mem::size_of::<T>() as u64, 16));

        buffer.add(bytemuck::bytes_of(&value));

        buffer.update(&self.wgpu_context);

        GPUScalar::new(buffer.len() as u32 - 1)
    }

    pub fn create_array<T: Default + bytemuck::Pod + std::fmt::Debug>(&self, length: usize, value: T) -> GPUArray<T> {
        GPUArray::filled(
            &self.wgpu_context.device,
            length,
            value,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
        )
    }

    pub fn create_array_from_slice<T: Default + bytemuck::Pod + std::fmt::Debug>(&self, data: &[T]) -> GPUArray<T> {
        GPUArray::from_slice(
            &self.wgpu_context.device,
            data,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
        )
    }

    pub fn create_array_mut<T: Default + bytemuck::Pod + std::fmt::Debug>(&self, length: usize, value: T) -> GPUArray<T> {
        GPUArray::filled(
            &self.wgpu_context.device,
            length,
            value,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
        ).mutable()
    }

    pub fn create_array_mut_from_slice<T: Default + bytemuck::Pod + std::fmt::Debug>(&self, data: &[T]) -> GPUArray<T> {
        GPUArray::from_slice(
            &self.wgpu_context.device,
            data,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
        ).mutable()
    }

    pub fn wgpu_context(&self) -> &WGPUContext {
        &self.wgpu_context
    }
}