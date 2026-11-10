use std::fmt::Write;

use strum::IntoEnumIterator;
use wgpu::{BindGroupLayout, BindGroupLayoutEntry, BufferUsages};

use crate::{core::wgpu_context::WGPUContext, kernel_definition::{ElementType, KernelDefinition, KernelParameter, ParameterScope, ResourceAccess}};

pub struct KernelLayoutDefinition {
    pub bind_groups: Vec<KernelBindGroup>,
}

impl KernelLayoutDefinition {
    pub fn generate_wgpu_layout(&self, wgpu_context: &WGPUContext) -> Vec<BindGroupLayout> {
        self.bind_groups.iter()
            .map(|bind_group| bind_group.generate_wgpu_layout(wgpu_context))
            .collect()
    }

    pub fn generate_local_parameter_buffers(&self, wgpu_context: &WGPUContext) -> Vec<(u32, wgpu::Buffer)> {
        self.bind_groups.iter()
            .flat_map(|bind_group| bind_group.generate_local_parameter_buffers(wgpu_context))
            .collect()
    }

    pub fn generate_global_index_buffer(&self, wgpu_context: &WGPUContext) -> Option<(u32, wgpu::Buffer)> {
        for bind_group in self.bind_groups.iter() {
            if let Some((binding, buffer)) = bind_group.get_index_buffer() {
                return Some((
                    binding,
                    wgpu_context.device.create_buffer(&wgpu::BufferDescriptor{
                        label: None,
                        size: (std::mem::size_of::<u32>() * buffer.len()) as u64,
                        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                ))
            }
        }
        return None;
    }
}

impl std::fmt::Debug for KernelLayoutDefinition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("\nKernelLayoutDefinition:\n")?;
        for b in self.bind_groups.iter() {
            f.write_str(&format!(" | {:?}\n", b))?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct KernelBindGroup {
    pub index: u32,
    pub bindings: Vec<KernelBinding>,
}

impl KernelBindGroup {
    pub fn generate_wgpu_layout(&self, wgpu_context: &WGPUContext) -> BindGroupLayout {
        let entries = self.bindings.iter()
            .map(|binding| binding.generate_wgpu_bind_group_entry())
            .collect::<Vec<BindGroupLayoutEntry>>();

        wgpu_context.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        })
    }

    pub fn generate_local_parameter_buffers(&self, wgpu_context: &WGPUContext) -> Vec<(u32, wgpu::Buffer)> {
        let mut buffers = Vec::new();
        for bind in &self.bindings {
            let BindingSource::LocalParameterBuffer { parameter_type, parameters: _, size } = &bind.source else {
                continue;
            };
            buffers.push((
                bind.index,
                wgpu_context.device.create_buffer(&wgpu::BufferDescriptor{
                    label: None,
                    size: parameter_type.size_of() as u64 * size,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            ));
        }
        buffers
    }

    pub fn get_index_buffer(&self) -> Option<(u32, &[ParameterOffset])> {
        for bind in self.bindings.iter() {
            if let BindingSource::GlobalParameterIndexBuffer { parameters } = &bind.source {
                return Some((
                    bind.index,
                    parameters
                ));
            }
        }
        None
    }
}

#[derive(Debug)]
pub struct KernelBinding {
    pub index: u32,
    pub source: BindingSource,
}

impl KernelBinding {
    pub fn generate_wgpu_bind_group_entry(&self) -> BindGroupLayoutEntry {
        if let BindingSource::LocalParameterIndexUniform { element_type: _ } = &self.source {
            return wgpu::BindGroupLayoutEntry {
                binding: self.index,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }
        };
        let read_only = self.source.get_access() == ResourceAccess::ReadOnly;

        wgpu::BindGroupLayoutEntry {
            binding: self.index,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }
}

#[derive(Debug)]
pub enum BindingSource {
    StorageResource {
        name: &'static str,
        access: ResourceAccess,
        element_type: ElementType,
    },

    LocalParameterBuffer {
        parameter_type: ElementType,
        parameters: Vec<ParameterOffset>,
        size: u64,
    },

    GlobalParameterIndexBuffer {
        parameters: Vec<ParameterOffset>,
    },

    LocalParameterIndexUniform {
        element_type: ElementType,
    },

    GlobalParameterBuffer {
        parameter_type: ElementType,
    },
}

impl BindingSource {
    pub fn get_access(&self) -> ResourceAccess {
        match self {
            BindingSource::GlobalParameterBuffer { parameter_type: _ } => ResourceAccess::ReadWrite,
            BindingSource::GlobalParameterIndexBuffer { parameters: _ } => ResourceAccess::ReadOnly,
            BindingSource::LocalParameterBuffer { parameter_type: _, parameters: _, size: _ } => ResourceAccess::ReadOnly,
            BindingSource::StorageResource { name: _, access, element_type: _ } => *access,
            BindingSource::LocalParameterIndexUniform { element_type: _ } => ResourceAccess::ReadOnly,
        }
    }
}

#[derive(Debug)]
pub struct ParameterOffset {
    pub name: &'static str,
    pub offset: u64,
}



pub fn compile_kernel_layout(kernel_definition: &KernelDefinition) -> KernelLayoutDefinition {
    // First bind group => Resources
    let resource_bindings = kernel_definition.interface.resources.iter().enumerate()
        .map(|(index, resource)| {
            KernelBinding {
                index: index as u32,
                source: BindingSource::StorageResource {
                    name: resource.name,
                    access: resource.access,
                    element_type: resource.element_type,
                }
            }
        }).collect();

    // Second bind group => Parameter buffers
    let scope = ParameterScope::Local;
    let mut parameter_bindings = Vec::new();
    for el_type in ElementType::iter() {
        let params = kernel_definition.interface.parameters.iter()
            .filter(|param| param.scope == scope && param.ty == el_type)
            .into_iter();
        if params.clone().count() == 0 {
            continue;
        }
        // Actual storage buffer
        parameter_bindings.push(
            create_binding(
                parameter_bindings.len() as u32,
                scope,
                el_type,
                params
            )
        );
        // Index offset uniform
        parameter_bindings.push(KernelBinding {
            index: parameter_bindings.len() as u32,
            source: BindingSource::LocalParameterIndexUniform { element_type: el_type },
        });
    }

    // Additional: Parameter index buffer for global parameters
    let global_params: Vec<ParameterOffset> = kernel_definition.interface.parameters.iter()
                .filter(|param| param.scope == ParameterScope::Global)
                .enumerate()
                .map(|(index, param)| ParameterOffset{offset: index as u64, name: param.name})
                .collect();
    
    if global_params.len() != 0 {
        parameter_bindings.push(KernelBinding {
            index: parameter_bindings.len() as u32,
            source: BindingSource::GlobalParameterIndexBuffer {
                parameters: global_params
            },
        });
    }

    // Third bind group => Global parameter buffers
    // The actual bind group is static over all dispatches, as the global buffer will not change
    let scope = ParameterScope::Global;
    let mut global_parameters = Vec::new();
    for el_type in ElementType::iter() {
        let params = kernel_definition.interface.parameters.iter()
            .filter(|param| param.scope == scope && param.ty == el_type)
            .into_iter();
        if params.clone().count() == 0 {
            continue;
        }
        global_parameters.push(
            create_binding(
                global_parameters.len() as u32,
                scope,
                el_type,
                params
            )
        )
    }

    KernelLayoutDefinition {
        bind_groups: vec![
            KernelBindGroup {
                index: 0,
                bindings: resource_bindings
            },
            KernelBindGroup {
                index: 1,
                bindings: parameter_bindings
            },
            KernelBindGroup {
                index: 2,
                bindings: global_parameters
            },
        ]
    }

}

fn create_binding<'a>(index: u32, scope_filter: ParameterScope, par_type: ElementType, params: impl Iterator<Item = &'a KernelParameter>) -> KernelBinding {
    let offsets: Vec<ParameterOffset> = params.enumerate()
        .map(|(idx, p)| {
            ParameterOffset{name: p.name, offset: idx as u64}
        }).collect();

    let size = offsets.len() as u64;

    let source = match scope_filter {
        ParameterScope::Local => {
            BindingSource::LocalParameterBuffer {
                parameter_type: par_type,
                parameters: offsets,
                size
            }
        },
        ParameterScope::Global => {
            BindingSource::GlobalParameterBuffer {
                parameter_type: par_type
            }
        }
    };

    KernelBinding {
        index,
        source
    }
}