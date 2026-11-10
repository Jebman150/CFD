use std::{collections::HashMap, sync::Arc};

use wgpu::{BindGroup, BindGroupLayout, ComputePipeline};

use crate::{GPUResource, core::{ComputeKernelID, compiler::layout_compiler::{BindingSource, KernelLayoutDefinition}, wgpu_context::WGPUContext}, kernel_definition::{ElementType, KernelDefinition}, resources::GPUScalarBuffer};

#[derive(Debug)]
pub struct ComputeShaderManager {
    kernels: HashMap<ComputeKernelID, Arc<ComputeKernel>>,

    kernel_count: usize,
}

impl ComputeShaderManager {
    pub fn new() -> Self {
        Self {
            kernels: HashMap::new(),
            kernel_count: 0,
        }
    }

    pub fn get_kernel(&self, id: ComputeKernelID) -> Arc<ComputeKernel> {
        self.kernels.get(&id).expect(&format!("Could not find kernel with id {:?}", id)).clone()
    }

    pub fn compile_and_add(
        &mut self,
        wgpu_context: &WGPUContext,
        kernel_def: KernelDefinition,
        layout_def: KernelLayoutDefinition,
        shader_code: String,
        global_scalar_buffers: &HashMap<ElementType, GPUScalarBuffer>
    ) -> ComputeKernelID {
        let shader_module = wgpu_context.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{} shader module", kernel_def.name)),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(&shader_code)),
        });

        tracing::debug!("Compiling kernel {}:", kernel_def.name);

        tracing::debug!("Generating wgpu layout");
        let bind_group_layouts = layout_def.generate_wgpu_layout(wgpu_context);

        let global_parameter_bind_group = generate_global_parameter_bind_group(
            wgpu_context,
            &layout_def,
            &bind_group_layouts[2],
            global_scalar_buffers,
        );

        let pipeline_layout = wgpu_context.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{} kernel pipeline layout", kernel_def.name)),
            bind_group_layouts: &bind_group_layouts.iter().map(|g| Some(g)).collect::<Vec<Option<&BindGroupLayout>>>(),
            immediate_size: 0,
        });

        let pipeline = wgpu_context.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{} compute pipeline", kernel_def.name)),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some(kernel_def.entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let kernel = ComputeKernel {
            definition: kernel_def,
            kernel_layout: layout_def,
            pipeline,
            bind_group_layouts,
            global_parameter_bind_group,
        };

        self.kernel_count += 1;
        let id = ComputeKernelID(self.kernel_count);
        self.kernels.insert(id, Arc::new(kernel));
        id
    }

    
}

#[derive(Debug)]
pub struct ComputeKernel {
    pub definition: KernelDefinition,
    pub kernel_layout: KernelLayoutDefinition,
    pub pipeline: ComputePipeline,
    pub bind_group_layouts: Vec<BindGroupLayout>,

    pub global_parameter_bind_group: BindGroup,
}

fn generate_global_parameter_bind_group(
    wgpu_context: &WGPUContext,
    kernel_layout: &KernelLayoutDefinition,
    layout: &BindGroupLayout,
    global_buffers: &HashMap<ElementType, GPUScalarBuffer>,
) -> BindGroup {
    let mut bind_group_entries = Vec::new();

    for binding in kernel_layout.bind_groups[2].bindings.iter() {
        let BindingSource::GlobalParameterBuffer { parameter_type } = binding.source else {
            continue;
        };
        bind_group_entries.push(wgpu::BindGroupEntry {
            binding: binding.index,
            resource: global_buffers.get(&parameter_type).expect("Could not find global buffer!").buffer_ref().as_entire_binding(),
        });
    }

    wgpu_context.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &bind_group_entries
    })
}