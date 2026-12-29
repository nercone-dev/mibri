//! Functions that kernels call.

use crate::body::{Name, Return, Translator};
use crate::parameter::Parameter;
use crate::types::Types;
use proc_macro2::{Ident, Span, TokenStream};
use quote::quote;
use syn::spanned::Spanned;
use syn::{Error, FnArg, ImplItemFn, Result, ReturnType, Type};

/// A function that kernels, shaders and other such functions can call. It becomes one that
/// takes and gives values of the kernel, and records its body wherever it is called.
pub struct Function(pub ImplItemFn);

impl Function {
    pub fn expand(self) -> Result<TokenStream> {
        let ImplItemFn { attrs, vis, sig, block, .. } = &self.0;
        if sig.asyncness.is_some() || sig.constness.is_some() || sig.abi.is_some() {
            return Err(Error::new(sig.span(), "a function of a kernel is a plain or `unsafe` function"));
        }
        let returns = match sig.output {
            ReturnType::Default => Return::Procedure,
            ReturnType::Type(..) => Return::Function,
        };
        let mut translator = Translator::new(returns);
        let mut parameters = Vec::new();
        let mut declarations = TokenStream::new();
        for input in &sig.inputs {
            let FnArg::Typed(input) = input else {
                parameters.push(quote!(#input));
                continue;
            };
            let parameter = Parameter::new(input, "a parameter needs a plain name")?;
            let (ty, declaration) = Self::parameter(&parameter, &mut translator)?;
            let name = parameter.name;
            parameters.push(quote!(#name: #ty));
            declarations.extend(declaration);
        }
        let body = translator.block(block)?;
        let (output, body) = self.result(body, translator.returned)?;
        let (safety, name, generics) = (&sig.safety, &sig.ident, &sig.generics);
        let conditions = &generics.where_clause;
        let entered = Ident::new("_entered", Span::mixed_site());
        Ok(quote! {
            #(#attrs)*
            #[allow(clippy::let_unit_value, clippy::redundant_locals, unused_braces, unused_parens, clippy::too_many_arguments)]
            #vis #safety fn #name #generics(#(#parameters,)*) #output #conditions {
                let #entered = ::mibri::support::Support::enter();
                #declarations
                #body
            }
        })
    }

    /// The type that a parameter gets, and what the body does with it first.
    fn parameter(parameter: &Parameter, translator: &mut Translator) -> Result<(TokenStream, TokenStream)> {
        let Parameter { name, ty, .. } = parameter;
        if parameter.is_input {
            return Err(Error::new(parameter.span, "only a fragment shader has an `#[input]`"));
        }
        if parameter.is_constant || matches!(ty, Type::ImplTrait(_)) {
            return Ok((quote!(#ty), TokenStream::new()));
        }
        let mut declaration = TokenStream::new();
        let ty = match ty {
            Type::Reference(reference) => match (&*reference.elem, reference.mutability) {
                (Type::Slice(slice), mutability) => {
                    if mutability.is_none() {
                        translator.declare(name, Name::ReadOnly);
                    }
                    let element = &slice.elem;
                    quote!(::mibri::support::View<#element>)
                }
                (ty, Some(_)) => {
                    translator.declare(name, Name::Variable);
                    quote!(<#ty as ::mibri::support::KernelType>::Place)
                }
                (ty, None) => Types::value(ty),
            },
            Type::Tuple(_) => Types::value(ty),
            ty => {
                declaration.extend(quote!(let #name = ::mibri::support::IntoValue::<#ty>::into_value(#name);));
                quote!(impl ::mibri::support::IntoValue<#ty>)
            }
        };
        declaration.extend(parameter.variable(translator));
        Ok((ty, declaration))
    }

    /// The type of the result with its arrow, and the body that gives one. `returned` says
    /// whether there is a `return` in it.
    fn result(&self, body: TokenStream, returned: bool) -> Result<(TokenStream, TokenStream)> {
        let ReturnType::Type(_, ty) = &self.0.sig.output else {
            let body = if returned {
                quote!(::mibri::support::Support::procedure(|| { #body });)
            } else {
                quote!(let () = { #body };)
            };
            return Ok((TokenStream::new(), body));
        };
        let is_tuple = matches!(&**ty, Type::Tuple(_));
        let body = match (is_tuple, returned) {
            (true, true) => {
                return Err(Error::new(ty.span(), "a function with `return` in it gives one value, not a tuple"));
            }
            (true, false) => quote!({ #body }),
            (false, false) => quote!(::mibri::support::IntoValue::<#ty>::into_value({ #body })),
            (false, true) => {
                let result = Translator::result();
                let last = if Translator::block_leaves(&self.0.block) {
                    // `return` set the result, so the one at the end is not used.
                    quote!(let () = { #body }; ::mibri::support::Variable::get(&#result))
                } else {
                    quote!(::mibri::support::IntoValue::<#ty>::into_value({ #body }))
                };
                quote!(::mibri::support::Support::function::<#ty>(|#result| { #last }))
            }
        };
        let value = Types::value(ty);
        Ok((quote!(-> #value), body))
    }
}
