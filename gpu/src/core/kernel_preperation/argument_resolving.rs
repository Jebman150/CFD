use std::collections::HashMap;

use crate::{GPUResource, KernelArguments, core::{compiler::layout_compiler::BindingSource, compute_shader_manager::ComputeKernel}, kernel_definition::ElementType, resources::GPUScalarBuffer};

#[derive(Debug)]
pub struct ResolvedArguments {
    pub resources: Vec<ResolvedResource>,
    pub local_parameters: Vec<ResolvedParameter>,
    pub global_indices: ResolvedGlobalParameter,
}

#[derive(Debug)]
pub struct ResolvedResource {
    pub group: u32,
    pub binding: u32,
    pub buffer: wgpu::Buffer,
}

#[derive(Debug)]
pub struct ResolvedParameter {
    pub element_type: ElementType,
    pub data: Vec<u8>
}

#[derive(Debug)]
pub struct ResolvedGlobalParameter {
    pub data: Vec<u8>
}

pub fn resolve_arguments(args: &KernelArguments, kernel: &ComputeKernel) -> ResolvedArguments {
    let resources = resolve_resources(args, kernel);
    let local_parameters = resolve_local_params(args, kernel);
    let global_indices = resolve_global_indices(args, kernel);


    ResolvedArguments {
        resources,
        local_parameters,
        global_indices
    }
}

pub fn resolve_global_buffers(global_scalars: &HashMap<ElementType, GPUScalarBuffer>, kernel: &ComputeKernel) -> Vec<ResolvedResource> {
    let mut result = Vec::new();
    for bind_group in kernel.kernel_layout.bind_groups.iter() {
        for binding in bind_group.bindings.iter() {
            let BindingSource::GlobalParameterBuffer { parameter_type } = &binding.source else {
                continue;
            };
            
            let source = global_scalars.get(parameter_type).expect(&format!("Missing global scalar buffer of type {:?} for kernel {}.", parameter_type, kernel.definition.name));
            result.push(ResolvedResource {
                group: bind_group.index,
                binding: binding.index,
                buffer: source.buffer_ref().clone()
            });
        }
    }
    result
}

fn resolve_global_indices(args: &KernelArguments, kernel: &ComputeKernel) -> ResolvedGlobalParameter {
    let mut data = Vec::new();
    for bind_group in kernel.kernel_layout.bind_groups.iter() {
        for binding in bind_group.bindings.iter() {
            let BindingSource::GlobalParameterIndexBuffer { parameters } = &binding.source else {
                continue;
            };

            for param in parameters.iter() {
                let source = args.globals.iter()
                    .find(|p| p.name == param.name)
                    .expect(&format!("Missing parameter {} for kernel {}.", param.name, kernel.definition.name));

                data.extend_from_slice(bytemuck::bytes_of(&source.indexable.get_index()));
            }
        }
    }
    ResolvedGlobalParameter {
        data,
    }
}

fn resolve_local_params(args: &KernelArguments, kernel: &ComputeKernel) -> Vec<ResolvedParameter> {
    let mut resolved_parameters = Vec::new();
    for bind_group in kernel.kernel_layout.bind_groups.iter() {
        for binding in bind_group.bindings.iter() {
            let BindingSource::LocalParameterBuffer { parameter_type, parameters, size: _ } = &binding.source else {
                continue;
            };

            let mut data = Vec::new();

            for (idx, param) in parameters.iter().enumerate() {
                let source = args.parameters.iter()
                    .find(|p| p.name == param.name)
                    .expect(&format!("Missing parameter {} for kernel {}.", param.name, kernel.definition.name));

                if idx != param.offset as usize {
                    panic!("Parameter {} was resolved for index {} but was registered at offset {}", param.name, idx, param.offset);
                }

                if let Ok(bytes) = parameter_type.matches(&source.value) {
                    data.extend_from_slice(bytes);
                    tracing::debug!("Found parameter for {} and bound to group {}, binding {}, offset {}", param.name, bind_group.index, binding.index, param.offset);
                }
            }

            resolved_parameters.push(
                ResolvedParameter {
                    element_type: *parameter_type,
                    data
                }
            );
        }
    }
    resolved_parameters
}

fn resolve_resources(args: &KernelArguments, kernel: &ComputeKernel) -> Vec<ResolvedResource> {
    let mut resolved_resources = Vec::new();
    for bind_group in kernel.kernel_layout.bind_groups.iter() {
        for binding in bind_group.bindings.iter() {
            let BindingSource::StorageResource { name, access: _, element_type: _ } = binding.source else {
                continue;
            };

            let source = args.resources.iter()
                .find(|res| res.name == name)
                .expect(&format!("Missing resource {} for kernel {}.", name, kernel.definition.name));

            resolved_resources.push(
                ResolvedResource {
                    group: bind_group.index,
                    binding: binding.index,
                    buffer: source.resource.buffer_ref().clone()
                }
            );
            tracing::debug!("Found resource for {} and bound to group {}, binding {}", name, bind_group.index, binding.index);
        }
    }
    resolved_resources
}