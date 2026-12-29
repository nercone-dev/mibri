//! Parameters of kernels, shaders and functions.

use crate::body::{Name, Translator};
use crate::types::Types;
use proc_macro2::{Ident, Span, TokenStream};
use quote::quote;
use syn::spanned::Spanned;
use syn::{Attribute, Error, Pat, PatType, Result, Type};

/// `#[constant] mut name: ty`
pub struct Parameter<'a> {
    pub span: Span,
    pub name: &'a Ident,
    pub ty: &'a Type,
    pub is_mutable: bool,
    pub is_constant: bool,
    pub is_input: bool,
}

impl<'a> Parameter<'a> {
    /// `needs_name` is the error where the parameter is another pattern than a name.
    pub fn new(parameter: &'a PatType, needs_name: &str) -> Result<Self> {
        let Pat::Ident(pattern) = &*parameter.pat else {
            return Err(Error::new(parameter.pat.span(), needs_name));
        };
        Self::check(&parameter.attrs)?;
        let has = |name| parameter.attrs.iter().any(|a| a.path().is_ident(name));
        Ok(Self {
            span: parameter.span(),
            name: &pattern.ident,
            ty: Types::plain(&parameter.ty),
            is_mutable: pattern.mutability.is_some(),
            is_constant: has("constant"),
            is_input: has("input"),
        })
    }

    /// Refuses attributes that mean nothing: a mistake in `#[constant]` would be silent
    /// otherwise.
    fn check(attributes: &[Attribute]) -> Result<()> {
        for attribute in attributes {
            let is = |name: &&str| attribute.path().is_ident(name);
            if ["constant", "input"].iter().any(is) {
                attribute.meta.require_path_only()?;
            } else if !["allow", "expect"].iter().any(is) {
                return Err(Error::new(attribute.span(), "this attribute has no meaning on a parameter"));
            }
        }
        Ok(())
    }

    /// Makes a variable of a `mut` parameter, which has the value of the caller at first.
    pub fn variable(&self, translator: &mut Translator) -> TokenStream {
        if !self.is_mutable {
            return TokenStream::new();
        }
        let name = self.name;
        translator.declare(name, Name::Variable);
        quote!(let #name = ::mibri::support::Flow::variable(#name);)
    }
}
