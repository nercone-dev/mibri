//! `let`.

use super::{Name, Translator};
use crate::types::Types;
use proc_macro2::{Ident, TokenStream};
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Attribute, Error, Expr, ExprRepeat, Local, Pat, Result, Type};

impl Translator {
    pub(super) const NO_COPIES: &str =
        "an array cannot be copied in a kernel; borrow it with `&mut`, or copy its elements";

    pub(super) fn local(&mut self, local: &Local) -> Result<TokenStream> {
        let conditions = self.local_conditions(&local.attrs, &local.pat)?;
        let declarations = self.declarations(local)?;
        Ok(quote!(#(#conditions #declarations)*))
    }

    /// The `cfg`s of a `let`. The macro cannot know whether they hold, so the name has to
    /// stand for the same either way.
    fn local_conditions(&self, attributes: &[Attribute], pattern: &Pat) -> Result<TokenStream> {
        let conditions = Self::conditions(attributes)?;
        if let Pat::Ident(name) = Self::split_annotation(pattern).0
            && !conditions.is_empty()
        {
            let kind = if name.mutability.is_some() { Name::Variable } else { Name::Value };
            if self.kind(&name.ident).is_some_and(|before| before != kind) {
                let message = "with `cfg` a name can only be declared again if both or none are `mut`";
                return Err(Error::new(name.span(), message));
            }
        }
        Ok(conditions)
    }

    /// The `let`s that one becomes: one more for each `mut` in a tuple.
    fn declarations(&mut self, local: &Local) -> Result<Vec<TokenStream>> {
        let (pattern, annotation) = Self::split_annotation(&local.pat);
        let Some(init) = &local.init else {
            let (Pat::Ident(name), Some(ty)) = (pattern, annotation) else {
                return Err(Error::new(local.span(), "a variable without a value needs a type: `let x: f32;`"));
            };
            let name = &name.ident;
            self.declare(name, Name::Variable);
            return Ok(vec![quote!(let #name = ::mibri::support::Support::uninitialized::<#ty>();)]);
        };
        if init.diverge.is_some() {
            return Err(Error::new(local.span(), "`let ... else` cannot be used in a kernel"));
        }
        if self.is_name(&init.expr, Name::Array) {
            return Err(Error::new(init.expr.span(), Self::NO_COPIES));
        }
        let variable = Self::variable(pattern);
        // `[T; N]` is the type of a variable and not of a value, so it is none that kernels know.
        if let (Some(name), Expr::Repeat(repeat)) = (variable, &*init.expr)
            && annotation.is_none_or(|ty| Types::is_kernel(ty) || matches!(ty, Type::Array(_)))
        {
            return Ok(vec![self.array(name, annotation, repeat)?]);
        }
        if let Some(ty) = annotation
            && !Types::is_kernel(ty)
        {
            if variable.is_some() {
                return Err(Error::new(local.span(), "a value of the host cannot change in a kernel"));
            }
            let value = self.value(&init.expr)?;
            self.declare_pattern(pattern);
            return Ok(vec![quote!(let #pattern: #ty = #value;)]);
        }
        let mut value = self.staged(&init.expr)?;
        if let Some(ty) = annotation {
            value = quote_spanned!(init.expr.span()=> ::mibri::support::IntoValue::<#ty>::into_value(#value));
        }
        Ok(self.bind(pattern, value))
    }

    /// Gives the value to the names in the pattern. Those that are `mut` become variables.
    fn bind(&mut self, pattern: &Pat, value: TokenStream) -> Vec<TokenStream> {
        if let Some(name) = Self::variable(pattern) {
            self.declare(name, Name::Variable);
            return vec![quote!(let #name = ::mibri::support::Flow::variable(#value);)];
        }
        let Pat::Tuple(tuple) = pattern else {
            self.declare_pattern(pattern);
            return vec![quote!(let #pattern = #value;)];
        };
        let mut variables = Vec::new();
        let mut elements = Vec::new();
        for element in &tuple.elems {
            if let Some(name) = Self::variable(element) {
                elements.push(quote!(#name));
                variables.extend(self.bind(element, quote!(#name)));
            } else {
                self.declare_pattern(element);
                elements.push(quote!(#element));
            }
        }
        variables.insert(0, quote!(let (#(#elements,)*) = #value;));
        variables
    }

    /// `let mut name = [value; length];`
    fn array(&mut self, name: &Ident, annotation: Option<&Type>, repeat: &ExprRepeat) -> Result<TokenStream> {
        let (mut value, length) = (self.staged(&repeat.expr)?, self.value(&repeat.len)?);
        if let Some(Type::Array(array)) = annotation {
            let ty = &array.elem;
            value = quote!(::mibri::support::IntoValue::<#ty>::into_value(#value));
        }
        self.declare(name, Name::Array);
        Ok(quote!(let #name = ::mibri::support::Flow::array(
            #value,
            ::core::convert::TryInto::<u32>::try_into(#length).expect("an array of less than 2^32 elements"),
        );))
    }

    /// `name: ty` as its two parts.
    fn split_annotation(pattern: &Pat) -> (&Pat, Option<&Type>) {
        match pattern {
            Pat::Type(typed) => (&typed.pat, Some(Types::plain(&typed.ty))),
            pattern => (pattern, None),
        }
    }

    /// The name in `mut name`.
    fn variable(pattern: &Pat) -> Option<&Ident> {
        match pattern {
            Pat::Ident(name) if name.mutability.is_some() => Some(&name.ident),
            _ => None,
        }
    }
}
