use std::collections::HashMap;

use proc_macro2::{TokenStream, TokenTree};
use quote::quote;
use syn::{Expr, Ident, ItemFn, Lit, Result, Token, Type, parse::{Parse, ParseStream}, parse_macro_input, visit_mut::{self, VisitMut}};

use crate::parser::parse_arguments;

mod parser;

mod resources;
mod parameters;

struct BufferArgument {
    pub name: Ident,
    pub element_type: Type,
    pub is_mutable: bool,
}

#[derive(Clone)]
struct ParameterArgument {
    pub name: Ident,
    pub ty: Type,
    pub is_mutable: bool,
    pub index_in_buffer: u32,
}

impl ParameterArgument {
    fn wgsl_access(&self) -> String {
        let element_type = &self.ty;
        let name_prefix = format!("{}", quote! {#element_type});

        let (index_source, name_suffix) = if self.is_mutable {
            (&format!("scalar_indices[{}]", self.index_in_buffer), "state")
        } else {
            (&format!("{}local_index_offset + {}", name_prefix, self.index_in_buffer), "param")
        };

        format!("{}{}[{}]", name_prefix, name_suffix, index_source)
    }
}

struct ParameterBuffer {
    pub params: Vec<ParameterArgument>,
}

struct IDArgument {
    pub name: Ident,
    pub wgsl_name: proc_macro2::TokenStream,
}

struct Cache {
    pub name: Ident,
    pub element_type: Type
}

impl Cache {
    pub fn to_wgsl(&self, total_group_size: u32) -> String {
        let el_ty = &self.element_type;

        format!("var<workgroup> {}: array<{}, {}>;\n", self.name, quote! {#el_ty}, total_group_size)
    }
}

struct ComputeArgs {
    workgroup_size: Expr,
}

impl Parse for ComputeArgs {
    fn parse(input: ParseStream) -> Result<Self> {
        let ident: Ident = input.parse()?;
        input.parse::<Token![=]>()?;

        if ident != "workgroup_size" {
            return Err(syn::Error::new(
                ident.span(),
                "Expected workgroup_size",
            ));
        }

        let workgroup_size: Expr = input.parse()?;

        Ok(Self { workgroup_size })
    }
}

struct ParameterReplacer {
    parameters: HashMap<String, ParameterArgument>,
}

impl VisitMut for ParameterReplacer {
    fn visit_expr_mut(&mut self, node: &mut Expr) {
        if let Expr::Path(expr_path) = node {
            if expr_path.qself.is_none()
                && expr_path.path.segments.len() == 1
            {
                let ident = expr_path.path.segments[0].ident.to_string();

                if let Some(param) = self.parameters.get(&ident) {
                    let replacement = param.wgsl_access();

                    *node = syn::parse_str::<Expr>(&replacement)
                        .expect("Invalid generated expression");

                    return;
                }
            }
        }

        visit_mut::visit_expr_mut(self, node);
    }
}

#[proc_macro_attribute]
pub fn compute_kernel(
    attr: proc_macro::TokenStream,
    item: proc_macro::TokenStream,
) -> proc_macro::TokenStream {
    let mut input = parse_macro_input!(item as ItemFn);

    let function_name = &input.sig.ident;
    let arguments = &input.sig.inputs;

    let compute_args = parse_macro_input!(attr as ComputeArgs);
    let (resource_buffers, parameters, ids, caches) = parse_arguments(arguments);

    let workgroup_size = compute_args.workgroup_size;

    let parameter_buffers = parameters::generate_parameter_buffers(&parameters);

    let param_map = parameter_buffers.iter()
            .flat_map(|buf| buf.params
                .iter()
                .map(|param| (param.name.to_string(), param.clone()))
            ).collect();

    let mut replacer = ParameterReplacer {
        parameters: param_map,
    };
    replacer.visit_block_mut(&mut input.block);
    let body = &input.block;
    let body = quote! { #body };
    let body = replace_let_mut(body);

    let wgsl_arguments: String = ids.iter()
        .map(|id| {
            format! ("@builtin({}) {}: vec3<u32>,\n",
                id.wgsl_name,
                id.name,
            )
        })
        .collect();

    let total_workgroup_size = tuple_product(&workgroup_size).unwrap();
    let caches_str: String = caches.iter().map(|c| c.to_wgsl(total_workgroup_size as u32)).collect();
    let function_head = format! ("@compute @workgroup_size {}\nfn main(\n{})", quote! {#workgroup_size}, wgsl_arguments);

    let function_def = format!("{}{}{}", caches_str, function_head, body.to_string());

    let resource_desc = resources::get_resource_descriptions(&resource_buffers);
    let parameter_desc = parameters::get_parameter_descriptions(&parameters);

    let function_name_str = function_name.to_string();

    let output = quote! {
        pub fn #function_name() -> KernelDefinition {
            KernelDefinition {
                name: #function_name_str,
                entry: "main",
                workgroup_size: #workgroup_size,
                interface: KernelInterface {
                    resources: vec![#resource_desc],
                    parameters: vec![#parameter_desc]
                },
                function: #function_def
            }
        }
    };

    proc_macro::TokenStream::from(output)
}

fn tuple_product(expr: &Expr) -> syn::Result<u64> {
    let tuple = match expr {
        Expr::Tuple(tuple) => tuple,
        _ => return Err(syn::Error::new_spanned(
            expr,
            "Expected a tuple",
        )),
    };

    let mut product = 1u64;

    for elem in &tuple.elems {
        match elem {
            Expr::Lit(syn::PatLit {
                lit: Lit::Int(lit),
                ..
            }) => {
                product *= lit.base10_parse::<u64>()?;
            }
            _ => {
                return Err(syn::Error::new_spanned(
                    elem,
                    "Expected an integer literal",
                ));
            }
        }
    }

    Ok(product)
}

fn replace_let_mut(stream: TokenStream) -> TokenStream {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut output = TokenStream::new();

    let mut i = 0;

    while i < tokens.len() {
        if let TokenTree::Ident(ident) = &tokens[i] {
            if ident == "let"
                && i + 1 < tokens.len()
                && matches!(&tokens[i + 1], TokenTree::Ident(next) if next == "mut")
            {
                output.extend([TokenTree::Ident(
                    Ident::new("var", ident.span())
                )]);

                i += 2;
                continue;
            }
        }

        match &tokens[i] {
            TokenTree::Group(group) => {
                let replaced = replace_let_mut(group.stream());

                let mut new_group = proc_macro2::Group::new(
                    group.delimiter(),
                    replaced,
                );

                new_group.set_span(group.span());

                output.extend([TokenTree::Group(new_group)]);
            }
            token => output.extend([token.clone()]),
        }

        i += 1;
    }

    output
}