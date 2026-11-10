use std::collections::HashMap;

use crate::{ParameterArgument, ParameterBuffer};

use quote::quote;
use syn::Type;

pub fn generate_parameter_buffers(parameter: &[ParameterArgument]) -> Vec<ParameterBuffer> {
    let mut parameter_collection: HashMap<(Type, bool), (u32, Vec<ParameterArgument>)> = HashMap::new();
    let mut binding = 0;

    for arg in parameter {
        if let Some((_, params)) = parameter_collection.get_mut(&(arg.ty.clone(), arg.is_mutable)) {
            params.push(arg.clone());
        } else {
            parameter_collection.insert((arg.ty.clone(), arg.is_mutable), (binding, vec![arg.clone()]));
        }
        binding += 1;
    }

    parameter_collection.into_iter()
        .map(|((_, _), (_, params))|  {
            ParameterBuffer {
                params
            }
        })
        .collect()
}

pub fn get_parameter_descriptions(parameter_list: &[ParameterArgument]) -> proc_macro2::TokenStream {
    parameter_list.iter()
        .map(|parameter| {
            gen_parameter_description(parameter)
        })
        .collect()
}

fn gen_parameter_description(parameter: &ParameterArgument) -> proc_macro2::TokenStream {
    let name_str = parameter.name.to_string();
    let ty = &parameter.ty;
    let scope = match parameter.is_mutable {
        true => quote! { ParameterScope::Global },
        false => quote! { ParameterScope::Local }
    };

    let from_literal = syn::LitInt::new(
        &format!("0{}", quote!(#ty)),
        proc_macro2::Span::call_site(),
    );

    quote! {
        KernelParameter {
            name: #name_str,
            ty: ElementType::from(#from_literal),
            scope: #scope,
        },
    }
}