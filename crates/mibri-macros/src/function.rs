//! Functions that kernels call.

use crate::attributes::Marker;
use crate::body::{Return, Translator};
use crate::types::Types;
use proc_macro2::TokenStream;
use quote::quote;
use syn::spanned::Spanned;
use syn::{Error, FnArg, ImplItemFn, Pat, Result, ReturnType, Type};

/// A function that kernels, shaders and other such functions can call.
pub struct Function(pub ImplItemFn);

impl Function {
    pub fn expand(self) -> Result<TokenStream> {
        let ImplItemFn { attrs, vis, sig, block, .. } = &self.0;
        if sig.asyncness.is_some() || sig.constness.is_some() || sig.abi.is_some() {
            return Err(Error::new(sig.span(), "a function of a kernel is a plain or `unsafe` function"));
        }
        let safety = &sig.safety;
        let result = Translator::result();
        let has_result = matches!(sig.output, ReturnType::Type(..));
        let mut translator = Translator::new(if has_result { Return::Function } else { Return::Procedure });
        let mut parameters = TokenStream::new();
        let mut declarations = TokenStream::new();
        for input in &sig.inputs {
            let FnArg::Typed(input) = input else {
                parameters.extend(quote!(#input,));
                continue;
            };
            let (pattern, ty) = (&input.pat, Types::plain(&input.ty));
            Marker::check(&input.attrs)?;
            if Marker::has(&input.attrs, "input") {
                return Err(Error::new(input.span(), "only a fragment shader has an `#[input]`"));
            }
            let Pat::Ident(name) = &**pattern else {
                return Err(Error::new(pattern.span(), "a parameter needs a plain name"));
            };
            let ident = &name.ident;
            if Marker::has(&input.attrs, "constant") || matches!(ty, Type::ImplTrait(_)) {
                parameters.extend(quote!(#ident: #ty,));
                continue;
            }
            match ty {
                Type::Reference(reference) => match (&*reference.elem, reference.mutability.is_some()) {
                    (Type::Slice(slice), is_mutable) => {
                        let element = &slice.elem;
                        parameters.extend(quote!(#ident: ::mibri::kernel::View<#element>,));
                        if !is_mutable {
                            translator.declare_read_only(ident);
                        }
                    }
                    (ty, true) => {
                        parameters.extend(quote!(#ident: <#ty as ::mibri::kernel::KernelType>::Place,));
                        translator.declare_variable(ident);
                    }
                    (ty, false) => {
                        let ty = Types::value(ty);
                        parameters.extend(quote!(#ident: #ty,));
                    }
                },
                Type::Tuple(_) => {
                    let ty = Types::value(ty);
                    parameters.extend(quote!(#ident: #ty,));
                }
                ty => {
                    parameters.extend(quote!(#ident: impl ::mibri::kernel::IntoValue<#ty>,));
                    declarations.extend(quote!(let #ident = ::mibri::kernel::IntoValue::<#ty>::into_value(#ident);));
                }
            }
            if name.mutability.is_some() {
                translator.declare_variable(ident);
                declarations.extend(quote!(let #ident = ::mibri::kernel::Flow::variable(#ident);));
            }
        }
        let body = translator.block(block)?;
        let leaves = Translator::block_leaves(block);
        let (output, body) = match &sig.output {
            ReturnType::Default if translator.returned => {
                (TokenStream::new(), quote!(::mibri::kernel::Flow::procedure(|| { #body });))
            }
            ReturnType::Default => (TokenStream::new(), quote!(let () = { #body };)),
            ReturnType::Type(_, ty) => {
                let value = Types::value(ty);
                let is_tuple = matches!(&**ty, Type::Tuple(_));
                if is_tuple && translator.returned {
                    return Err(Error::new(ty.span(), "a function with `return` in it gives one value, not a tuple"));
                }
                let body = if is_tuple {
                    quote!({ #body })
                } else if leaves && translator.returned {
                    // `return` set the result, so the one at the end is not used.
                    quote!(::mibri::kernel::Flow::function::<#ty>(|#result| {
                        let () = { #body };
                        ::mibri::kernel::Variable::get(&#result)
                    }))
                } else if translator.returned {
                    quote!(::mibri::kernel::Flow::function::<#ty>(|#result| {
                        ::mibri::kernel::IntoValue::<#ty>::into_value({ #body })
                    }))
                } else {
                    quote!(::mibri::kernel::IntoValue::<#ty>::into_value({ #body }))
                };
                (quote!(-> #value), body)
            }
        };
        let (name, generics) = (&sig.ident, &sig.generics);
        let (_, _, conditions) = generics.split_for_impl();
        Ok(quote! {
            #(#attrs)*
            #[allow(clippy::let_unit_value, clippy::redundant_locals, unused_braces, unused_parens, clippy::too_many_arguments)]
            #vis #safety fn #name #generics(#parameters) #output #conditions {
                let _entered = ::mibri::kernel::Flow::enter();
                #declarations
                #body
            }
        })
    }
}
