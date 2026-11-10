use crate::BufferArgument;

use quote::quote;

pub fn get_resource_descriptions(buffer_list: &[BufferArgument]) -> proc_macro2::TokenStream {
    buffer_list.iter()
        .map(|buffer_arg| {
            generate_resource_description(buffer_arg)
        })
        .collect()
}

fn generate_resource_description(buffer: &BufferArgument) -> proc_macro2::TokenStream {
    let name_str = buffer.name.to_string();

    let storage_access = if buffer.is_mutable {
        quote! {ResourceAccess::ReadWrite}
    } else {
        quote! {ResourceAccess::ReadOnly}
    };

    let element_type = &buffer.element_type;

    let from_literal = syn::LitInt::new(
        &format!("0{}", quote!(#element_type)),
        proc_macro2::Span::call_site(),
    );

    quote! {
        KernelResource {
            name: #name_str,
            access: #storage_access,
            element_type: ElementType::from(#from_literal),
        },
    }
}