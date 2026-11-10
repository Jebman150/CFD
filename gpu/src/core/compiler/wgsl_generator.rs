use crate::{core::compiler::layout_compiler::{BindingSource, KernelBindGroup, KernelBinding, KernelLayoutDefinition}, kernel_definition::{ElementType, KernelDefinition, ParameterScope}};



pub fn generate_wgsl(kernel_definition: &KernelDefinition, layout_definition: &KernelLayoutDefinition) -> String {
    let bindings_wgsl: String = layout_definition.bind_groups.iter()
        .map(|bind_group| generate_bindings_wgsl(bind_group))
        .collect();

    format!("{}{}", bindings_wgsl, kernel_definition.function)
}

fn generate_bindings_wgsl(bind_group: &KernelBindGroup) -> String {
    bind_group.bindings.iter()
        .map(|binding| generate_binding_wgsl(bind_group.index, binding))
        .collect()
}

fn generate_binding_wgsl(group_index: u32, binding: &KernelBinding) -> String {
    let bind_index = binding.index;
    let (name, var_description, var_type) = match &binding.source {
        BindingSource::StorageResource{name, access, element_type} => {
            (name.to_string(), format!("storage, {}", access.to_wgsl()), format!("array<{}>", element_type.to_wgsl()))
        },
        BindingSource::LocalParameterBuffer { parameter_type, parameters: _, size: _ } => {
            (generated_name(*parameter_type, ParameterScope::Local), "storage, read".to_owned(), format!("array<{}>", parameter_type.to_wgsl()))
        },
        BindingSource::GlobalParameterBuffer { parameter_type } => {
            (generated_name(*parameter_type, ParameterScope::Global), "storage, read_write".to_owned(), format!("array<{}>", parameter_type.to_wgsl()))
        },
        BindingSource::GlobalParameterIndexBuffer { parameters: _ } => {
            ("scalar_indices".to_owned(), "storage, read".to_owned(), format!("array<{}>", ElementType::U32.to_wgsl()))
        },
        BindingSource::LocalParameterIndexUniform {element_type } => {
            (format!("{}local_index_offset", element_type.to_wgsl()), "uniform".to_owned(), ElementType::U32.to_wgsl().to_owned())
        }
    };

    format!("@group({}) @binding({})\nvar<{}> {}: {};\n\n",
        group_index,
        bind_index,
        var_description,
        name,
        var_type
    )
}

fn generated_name(element_type: ElementType, scope: ParameterScope) -> String {
    let name_prefix = element_type.to_wgsl();
    let name_suffix = match scope {
        ParameterScope::Global => "state",
        ParameterScope::Local => "param"
    };
    format!("{}{}", name_prefix, name_suffix)
}