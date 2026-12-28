//! What attributes of functions and parameters say.

use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
use syn::{Attribute, Error, Expr, Result};

/// `workgroup = ...`
#[derive(Default)]
pub struct KernelAttributes {
    pub workgroup: Option<Expr>,
}

impl Parse for KernelAttributes {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut attributes = Self::default();
        while !input.is_empty() {
            let name: syn::Ident = input.parse()?;
            if name != "workgroup" {
                return Err(Error::new(name.span(), "expected `workgroup = size`"));
            }
            input.parse::<syn::Token![=]>()?;
            if attributes.workgroup.replace(input.parse()?).is_some() {
                return Err(Error::new(name.span(), "`workgroup` is given twice"));
            }
            if !input.is_empty() {
                input.parse::<syn::Token![,]>()?;
            }
        }
        Ok(attributes)
    }
}

/// What an attribute without arguments is given.
pub struct NoArguments;

impl Parse for NoArguments {
    fn parse(input: ParseStream) -> Result<Self> {
        if input.is_empty() { Ok(Self) } else { Err(input.error("this attribute takes no arguments")) }
    }
}

/// The attributes of parameters.
pub struct Marker;

impl Marker {
    pub fn has(attributes: &[Attribute], name: &str) -> bool {
        attributes.iter().any(|a| a.path().is_ident(name))
    }

    /// Refuses the attributes of a parameter that mean nothing: a mistake in
    /// `#[constant]` would be silent otherwise.
    pub fn check(attributes: &[Attribute]) -> Result<()> {
        let known = |a: &&Attribute| ["constant", "input", "allow", "expect"].iter().any(|n| a.path().is_ident(n));
        if let Some(unknown) = attributes.iter().find(|a| !known(a)) {
            return Err(Error::new(unknown.span(), "this attribute has no meaning on a parameter"));
        }
        let marks = attributes.iter().filter(|a| a.path().is_ident("constant") || a.path().is_ident("input"));
        marks.into_iter().try_for_each(|mark| mark.meta.require_path_only().map(|_| ()))
    }
}
