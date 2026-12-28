//! Kernels and shaders.

use crate::attributes::{KernelAttributes, Marker};
use crate::body::{Return, Translator};
use crate::types::Types;
use proc_macro2::{Ident, Span, TokenStream};
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Error, FnArg, ItemFn, Pat, Result, ReturnType, Type};

#[derive(Clone, Copy, PartialEq)]
pub enum Stage {
    Compute,
    Vertex,
    Fragment,
}

/// A kernel or shader: becomes a function that takes the arguments on the host
/// and gives an `Invocation`.
pub struct Entry {
    stage: Stage,
    attributes: KernelAttributes,
    function: ItemFn,
}

impl Entry {
    pub fn new(stage: Stage, attributes: KernelAttributes, function: ItemFn) -> Result<Self> {
        let signature = &function.sig;
        if signature.asyncness.is_some()
            || signature.constness.is_some()
            || !matches!(signature.safety, syn::Safety::Default)
            || signature.abi.is_some()
        {
            return Err(Error::new(signature.span(), "a kernel is a plain function"));
        }
        if stage == Stage::Compute && !matches!(signature.output, ReturnType::Default) {
            return Err(Error::new(
                signature.output.span(),
                "a kernel gives its results through `&mut [T]` parameters",
            ));
        }
        if stage == Stage::Vertex && matches!(signature.output, ReturnType::Default) {
            return Err(Error::new(signature.span(), "a vertex shader gives a position"));
        }
        Ok(Self { stage, attributes, function })
    }

    pub fn expand(self) -> Result<TokenStream> {
        let ItemFn { attrs, vis, sig, block, .. } = &self.function;
        let name = &sig.ident;
        // Names of the user must not meet it.
        let invocation = Ident::new("invocation", Span::mixed_site());
        let (mut arguments, mut buffers) = (0usize, 0usize);
        let mut parameters = TokenStream::new();
        let mut keys = TokenStream::new();
        let mut bindings = TokenStream::new();
        let mut declarations = TokenStream::new();
        let returns = if self.stage == Stage::Compute { Return::Kernel } else { Return::Shader };
        let mut translator = Translator::new(returns);
        // The type of the body's closure tells apart what types and constants
        // the kernel is generic over, so they are no part of the key's text.
        if let Some(lifetime) = sig.generics.lifetimes().next() {
            return Err(Error::new(lifetime.span(), "a kernel has no lifetimes"));
        }
        for input in &sig.inputs {
            let FnArg::Typed(input) = input else {
                return Err(Error::new(input.span(), "a kernel is not a method"));
            };
            let Pat::Ident(pattern) = &*input.pat else {
                return Err(Error::new(input.pat.span(), "a parameter of a kernel needs a plain name"));
            };
            let (ident, ty) = (&pattern.ident, Types::plain(&input.ty));
            let span = input.span();
            Marker::check(&input.attrs)?;
            if Marker::has(&input.attrs, "constant") {
                parameters.extend(quote!(#ident: #ty,));
                keys.extend(quote!(#invocation.constant(&#ident);));
                // The body may run again, for another device.
                declarations.extend(quote! {
                    #[allow(unused_variables)]
                    let #ident = ::core::clone::Clone::clone(&#ident);
                });
                continue;
            }
            if Marker::has(&input.attrs, "input") {
                if self.stage != Stage::Fragment {
                    return Err(Error::new(span, "only a fragment shader has an `#[input]`"));
                }
                declarations.extend(quote!(let #ident = ::mibri::kernel::Shader::input::<#ty>();));
                continue;
            }
            arguments += 1;
            if let Type::Reference(reference) = ty {
                buffers += 1;
                let Type::Slice(slice) = &*reference.elem else {
                    return Err(Error::new(ty.span(), "a parameter is a `&[T]`, a `&mut [T]` or a plain value"));
                };
                let element = &slice.elem;
                let access = if reference.mutability.is_some() { quote!(ReadWrite) } else { quote!(Read) };
                parameters.extend(quote_spanned!(span=> #ident: &::mibri::Buffer<#element>,));
                bindings.extend(quote!(#invocation.buffer(#ident, ::mibri::ir::Access::#access);));
                if reference.mutability.is_none() {
                    translator.declare_read_only(ident);
                }
                declarations.extend(
                    quote!(let #ident = ::mibri::kernel::View::<#element>::parameter(::mibri::ir::Access::#access);),
                );
            } else {
                parameters.extend(quote_spanned!(span=> #ident: <#ty as ::mibri::kernel::Argument>::Host<'_>,));
                bindings.extend(quote!(<#ty as ::mibri::kernel::Argument>::bind(#ident, &mut #invocation);));
                declarations.extend(quote!(let #ident = ::mibri::kernel::Shader::argument::<#ty>();));
            }
            if pattern.mutability.is_some() {
                translator.declare_variable(ident);
                declarations.extend(quote!(let #ident = ::mibri::kernel::Flow::variable(#ident);));
            }
        }
        let body = translator.block(block)?;
        let finish = match (&self.stage, &sig.output) {
            (Stage::Vertex, ReturnType::Type(_, ty)) => {
                let ty = Types::value(ty);
                quote!(let __output: #ty = { #body }; ::mibri::kernel::VertexOutput::finish(__output);)
            }
            (Stage::Fragment, ReturnType::Type(_, ty)) => {
                let ty = Types::value(ty);
                quote!(let __output: #ty = { #body }; ::mibri::kernel::Colors::finish(__output);)
            }
            _ => quote!(let () = { #body };),
        };
        let stage = match self.stage {
            Stage::Compute => quote!(Compute),
            Stage::Vertex => quote!(Vertex),
            Stage::Fragment => quote!(Fragment),
        };
        let workgroup = match &self.attributes.workgroup {
            Some(size) => quote!(#invocation.workgroup(#size);),
            None => TokenStream::new(),
        };
        let generics = &sig.generics;
        let (_, _, conditions) = generics.split_for_impl();
        let text = name.to_string();
        let describe = if keys.is_empty() {
            quote!(#invocation.static_body(&move || { #declarations #finish });)
        } else {
            quote!(#invocation.body(move || { #declarations #finish });)
        };
        let lints = quote!(clippy::let_unit_value, clippy::redundant_locals, clippy::clone_on_copy, unused_braces);
        Ok(quote! {
            #(#attrs)*
            #[allow(#lints, unused_parens, clippy::too_many_arguments)]
            #vis fn #name #generics(#parameters) -> ::mibri::Invocation #conditions {
                let mut #invocation = ::mibri::Invocation::with_arguments(
                    ::mibri::ir::Stage::#stage,
                    #text,
                    concat!(module_path!(), " ", file!(), ":", line!(), ":", column!()),
                    #arguments,
                    #buffers,
                );
                #keys
                #workgroup
                #bindings
                #describe
                #invocation
            }
        })
    }
}
