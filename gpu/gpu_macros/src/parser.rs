use std::collections::HashMap;

use syn::{Result, FnArg, GenericArgument, Pat, PatIdent, PatType, PathArguments, Type, punctuated::Punctuated};

use crate::{BufferArgument, Cache, IDArgument, ParameterArgument};
use quote::quote;

pub fn parse_arguments(
    arguments: &Punctuated<FnArg, syn::token::Comma>
) -> (Vec<BufferArgument>, Vec<ParameterArgument>, Vec<IDArgument>, Vec<Cache>) {
    let mut buffer_args = Vec::new();
    let mut param_args = Vec::new();
    let mut id_args = Vec::new();
    let mut caches = Vec::new();

    let mut global_parameter_counter = 0;
    let mut local_parameter_counter = HashMap::new();
    for arg in arguments.iter() {
        let syn::FnArg::Typed(pat_type) = arg else {
            panic!("Self is not allowed in compute shaders!");
        };
        let attr = &pat_type.attrs;
        let ty = &pat_type.ty;

        let (name, is_mutable) = extract_name_and_mutability(pat_type).unwrap();
        let array_element_type = extract_array_element_type(ty);

        let is_global_id = attr.iter().any(|attr| {
            attr.path().is_ident("global_id")
        });
        let is_local_id = attr.iter().any(|attr| {
            attr.path().is_ident("local_id")
        });
        let is_group_id = attr.iter().any(|attr| {
            attr.path().is_ident("workgroup_id")
        });
        let is_workgroup_cache = attr.iter().any(|attr| {
            attr.path().is_ident("cache")
        });

        if is_global_id {
            id_args.push(IDArgument {
                name,
                wgsl_name: quote! {global_invocation_id}
            });
        } else if is_local_id {
            id_args.push(IDArgument {
                name,
                wgsl_name: quote! {local_invocation_id}
            });
        } else if is_group_id {
            id_args.push(IDArgument {
                name,
                wgsl_name: quote! {workgroup_id}
            });
        } else if is_workgroup_cache {
            if let Some(element_type) = array_element_type {
                caches.push(Cache {
                    name,
                    element_type,
                });
            }
        } else if let Some(element_type) = array_element_type {
            buffer_args.push(BufferArgument{
                name,
                element_type,
                is_mutable,
            });
        } else {
            if is_mutable {
                param_args.push(ParameterArgument{
                    name,
                    ty: *(ty).clone(),
                    is_mutable,
                    index_in_buffer: global_parameter_counter,
                });
                global_parameter_counter += 1;
            } else {
                let counter = local_parameter_counter.entry(ty).or_insert(0);
                param_args.push(ParameterArgument{
                    name,
                    ty: *(ty).clone(),
                    is_mutable,
                    index_in_buffer: *counter,
                });
                *counter += 1;
            }
        };
    }
    (buffer_args, param_args, id_args, caches)
}

fn extract_name_and_mutability(
    arg: &PatType,
) -> Result<(syn::Ident, bool)> {
    let Pat::Ident(PatIdent {
        ident,
        mutability,
        by_ref,
        subpat,
        ..
    }) = arg.pat.as_ref() else {
        return Err(syn::Error::new_spanned(
            &arg.pat,
            "Expected a simple named argument",
        ));
    };

    if by_ref.is_some() || subpat.is_some() {
        return Err(syn::Error::new_spanned(
            &arg.pat,
            "ref and @ patterns are not supported",
        ));
    }

    Ok((ident.clone(), mutability.is_some()))
}

fn extract_array_element_type(ty: &Type) -> Option<Type> {
    let Type::Path(type_path) = ty else {
        return None;
    };

    if type_path.qself.is_some()
        || type_path.path.segments.len() != 1
    {
        return None;
    }

    let segment = type_path.path.segments.first()?;

    if segment.ident != "Array" {
        return None;
    }

    let PathArguments::AngleBracketed(args) =
        &segment.arguments
    else {
        return None;
    };

    if args.args.len() != 1 {
        return None;
    }

    match args.args.first()? {
        GenericArgument::Type(element_type) => {
            Some(element_type.clone())
        }
        _ => None,
    }
}