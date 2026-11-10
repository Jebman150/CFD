use std::sync::Arc;

use anyhow::Error;
use wgpu::{BindGroup, BindGroupLayoutEntry, CommandEncoder, ComputePipeline, Device};

use crate::{GPUContext, ParamID, SimulationState, gpu::kernel_resources::{self, BufferCopy, LocalParameters, ParameterResource, StorageBuffer}};

use super::init_helper;

#[derive(Debug, Clone)]
pub struct ParameterLayout {
    f32_params: Vec<ParamID>,
    u32_params: Vec<ParamID>,
}

impl ParameterLayout {
    pub fn new(f32_params: Vec<ParamID>, u32_params: Vec<ParamID>) -> Self {
        Self {
            f32_params,
            u32_params
        }
    }

    pub fn create_f32_buffer(&self, device: &Arc<Device>) -> wgpu::Buffer {
        init_helper::create_storage_buffer::<f32>(
            device,
            "Float parameter buffer", 
            self.f32_params.len()
        )
    }

    pub fn create_u32_buffers(&self, device: &Arc<Device>) -> wgpu::Buffer {
        init_helper::create_storage_buffer::<u32>(
            device,
            "Unsigned integer parameter buffer", 
            self.u32_params.len()
        )
    }

    pub fn get_f32_params(&self) -> &[ParamID] {
        &self.f32_params
    }

    pub fn get_u32_params(&self) -> &[ParamID] {
        &self.u32_params
    }
}

pub trait ComputeKernel {
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder
    ) -> anyhow::Result<()>;

    fn get_name(&self) -> &'static str;

    fn update_resources(&self, state: &SimulationState, command_encoder: &mut CommandEncoder);
    fn execute_and_log_iterations(
        &self,
        gpu_context: &Arc<GPUContext>,
        state: &SimulationState,
        logger: fn(gpu_context: &Arc<GPUContext>, state: &SimulationState),
    ) -> anyhow::Result<()>;
}

#[derive(Debug, Clone)]
pub struct LeafKernel {
    name: &'static str,
    pipeline: Option<ComputePipeline>,
    bind_group: Option<BindGroup>,
    parameter: Option<kernel_resources::ParameterResource>,
    buffer_copies: Vec<kernel_resources::BufferCopy>,
    work_size: u64,
}

impl LeafKernel {
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            pipeline: None,
            bind_group: None,
            parameter: None,
            buffer_copies: Vec::new(),
            work_size: 0,
        }
    }

    pub fn build_pipeline(
        mut self,
        device: &Arc<Device>,
        shader_source: &str,
        entry_point: &str,
        buffer_layout: &[BindGroupLayoutEntry],
        binding_list: &[(u32, &wgpu::Buffer)],
        work_size: u64
    ) -> anyhow::Result<Self> {
        let shader_code = std::fs::read_to_string(shader_source)?;
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{} shader module", self.name)),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(&shader_code)),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{} bind group layout", self.name)),
            entries: &buffer_layout
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{} pipeline layout", self.name)),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        self.pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{} compute pipeline", self.name)),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            }));

        self.bind_group = Some(init_helper::create_bind_group(&device, &binding_list, &bind_group_layout));

        self.work_size = work_size;

        Ok(self)
    }

    pub fn add_parameter_resource(mut self, resource: ParameterResource) -> Self {
        self.parameter = Some(resource);
        self
    }

    pub fn add_buffer_copy(mut self, resource: BufferCopy) -> Self {
        self.buffer_copies.push(resource);
        self
    }
}

impl ComputeKernel for LeafKernel {
    
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,

    ) -> anyhow::Result<()> {
        let Some(pipeline) = &self.pipeline else { return Err(Error::msg("No pipeline initialized!")); };
        let Some(bind_group) = &self.bind_group else { return Err(Error::msg("No bind group created!")); };

        let mut compute_pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("{} compute Pass", self.name)),
                timestamp_writes: None,
            });

        compute_pass.set_pipeline(pipeline);
        compute_pass.set_bind_group(0, bind_group, &[]);

        compute_pass.dispatch_workgroups(self.work_size.div_ceil(64) as u32, 1, 1);
        Ok(())
    }

    fn get_name(&self) -> &'static str {
        &self.name
    }
    
    fn update_resources(&self, state: &SimulationState, command_encoder: &mut CommandEncoder) {
        if let Some(params) = &self.parameter {
            params.update(state.parameter_ref());
        }
        for cp in &self.buffer_copies {
            cp.encode_update(command_encoder);
        }
    }

    fn execute_and_log_iterations(
        &self,
        _gpu_context: &Arc<GPUContext>,
        _state: &SimulationState,
        _logger: fn(gpu_context: &Arc<GPUContext>, state: &SimulationState),
    ) -> anyhow::Result<()> {
        todo!()
    }
    
}

pub struct MultiStageKernel {
    name: &'static str,
    preprocessor: Vec<LeafKernel>,
    stages: Vec<LeafKernel>,
    postprocessor: Vec<LeafKernel>,
    iteration_count: usize,
    storage_buffers: Vec<StorageBuffer>,
    local_parameters: Option<LocalParameters>,
    parameter: Option<kernel_resources::ParameterResource>,
    buffer_copies: Vec<kernel_resources::BufferCopy>,
}

impl MultiStageKernel {
    pub fn new(
        name: &'static str,
        stages: Vec<LeafKernel>,
        iterations: usize
    ) -> Self {
        Self {
            name,
            preprocessor: Vec::new(),
            stages,
            postprocessor: Vec::new(),
            iteration_count: iterations,
            storage_buffers: Vec::new(),
            local_parameters: None,
            parameter: None,
            buffer_copies: Vec::new(),
        }
    }

    pub fn add_storage_buffer(mut self, buffer: StorageBuffer) -> Self {
        self.storage_buffers.push(buffer);
        self
    }

    pub fn add_local_parameters(mut self, params: LocalParameters) -> Self {
        self.local_parameters = Some(params);
        self
    }

    pub fn add_parameter_resource(mut self, resource: ParameterResource) -> Self {
        self.parameter = Some(resource);
        self
    }

    pub fn add_buffer_copy(mut self, resource: BufferCopy) -> Self {
        self.buffer_copies.push(resource);
        self
    }

    pub fn add_preprocessor(mut self, preprocessor: Vec<LeafKernel>) -> Self {
        self.preprocessor = preprocessor;
        self
    }

    pub fn add_postprocessor(mut self, postprocessor: Vec<LeafKernel>) -> Self {
        self.postprocessor = postprocessor;
        self
    }

    fn get_encoder(gpu_context: &Arc<GPUContext>) -> CommandEncoder {
        gpu_context.device.create_command_encoder(&wgpu::wgt::CommandEncoderDescriptor{
            label: Some("MultiStageKernel iteration execution encoder"),
        })
    }
}

impl ComputeKernel for MultiStageKernel {
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder
    ) -> anyhow::Result<()> {
        for prep in &self.preprocessor {
            prep.encode(encoder)?;
        }
        for _iter in 0..self.iteration_count {
            for stage in &self.stages {
                stage.encode(encoder)?;
            }
        }
        for postp in &self.postprocessor {
            postp.encode(encoder)?;
        }
        Ok(())
    }

    fn get_name(&self) -> &'static str {
        &self.name
    }
    
    fn update_resources(&self, state: &SimulationState, command_encoder: &mut CommandEncoder) {
        if let Some(params) = &self.parameter {
            params.update(state.parameter_ref());
        }
        for cp in &self.buffer_copies {
            cp.encode_update(command_encoder);
        }
        for prep in &self.preprocessor {
            prep.update_resources(state, command_encoder);
        }
        for stage in &self.stages {
            stage.update_resources(state, command_encoder);
        }
        for postp in &self.postprocessor {
            postp.update_resources(state, command_encoder);
        }
    }

    fn execute_and_log_iterations(
        &self,
        gpu_context: &Arc<GPUContext>,
        state: &SimulationState,
        logger: fn(gpu_context: &Arc<GPUContext>, state: &SimulationState),
    ) -> anyhow::Result<()> {
        for prep in &self.preprocessor {
            let mut encoder = Self::get_encoder(gpu_context);
            prep.encode(&mut encoder)?;
            gpu_context.queue.submit([encoder.finish()]);
            logger(gpu_context, state);
        }
        for _iter in 0..self.iteration_count {
            let mut encoder = Self::get_encoder(gpu_context);
            for stage in &self.stages {
                stage.encode(&mut encoder)?;
            }
            gpu_context.queue.submit([encoder.finish()]);
            logger(gpu_context, state);
        }
        for postp in &self.postprocessor {
            let mut encoder = Self::get_encoder(gpu_context);
            postp.encode(&mut encoder)?;
            gpu_context.queue.submit([encoder.finish()]);
            logger(gpu_context, state);
        }
        Ok(())
    }
}