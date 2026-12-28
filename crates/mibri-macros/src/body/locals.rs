//! Statements that declare something.

use super::Translator;
use super::names::Name;
use crate::types::Types;
use proc_macro2::{Span, TokenStream};
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Error, Expr, Lit, Local, Pat, Result, Type, UnOp};

impl Translator {
    pub(super) fn local(&mut self, local: &Local) -> Result<TokenStream> {
        let conditions = Self::conditions(&local.attrs)?;
        let name = match &local.pat {
            Pat::Type(typed) => &*typed.pat,
            pattern => pattern,
        };
        if let Pat::Ident(name) = name
            && !conditions.is_empty()
        {
            let kind = if name.mutability.is_some() { Name::Variable } else { Name::Value };
            if self.kind(&name.ident).is_some_and(|before| before != kind) {
                let message = "with `cfg` a name can only be declared again if both or none are `mut`";
                return Err(Error::new(name.span(), message));
            }
        }
        let (pattern, annotation) = match &local.pat {
            Pat::Type(typed) => (&*typed.pat, Some(Types::plain(&typed.ty))),
            pattern => (pattern, None),
        };
        // `[T; N]` of a variable is the type of its initial value.
        let element = match (annotation, &local.init) {
            (Some(Type::Array(array)), Some(init)) if matches!(&*init.expr, Expr::Repeat(_)) => Some(&*array.elem),
            _ => None,
        };
        let mutable = matches!(pattern, Pat::Ident(name) if name.mutability.is_some());
        let host_type = annotation.is_some_and(|ty| !Types::is_kernel(ty)) && !(mutable && element.is_some());
        let Some(init) = &local.init else {
            let (Pat::Ident(name), Some(ty)) = (pattern, annotation) else {
                return Err(Error::new(local.span(), "a variable without a value needs a type: `let x: f32;`"));
            };
            let ident = &name.ident;
            self.declare(ident.to_string(), Name::Variable);
            return Ok(quote!(#conditions let #ident = ::mibri::kernel::Flow::uninitialized::<#ty>();));
        };
        if init.diverge.is_some() {
            return Err(Error::new(local.span(), "`let ... else` cannot be used in a kernel"));
        }
        if self.names(&init.expr, Name::Array) {
            return Err(Error::new(init.expr.span(), Self::NO_COPIES));
        }
        if host_type {
            let value = self.value(&init.expr)?;
            if mutable {
                return Err(Error::new(local.span(), "a value of the host cannot change in a kernel"));
            }
            self.declare_pattern(pattern);
            return Ok(quote!(#conditions let #pattern: #annotation = #value;));
        }
        if mutable && let (Pat::Ident(name), Expr::Repeat(repeat)) = (pattern, &*init.expr) {
            let (mut value, length) = (self.staged(&repeat.expr)?, self.value(&repeat.len)?);
            if let Some(ty) = element {
                value = quote!(::mibri::kernel::IntoValue::<#ty>::into_value(#value));
            }
            let ident = &name.ident;
            self.declare(ident.to_string(), Name::Array);
            return Ok(quote!(#conditions let #ident = ::mibri::kernel::Flow::array(
                #value,
                ::core::convert::TryInto::<u32>::try_into(#length).expect("an array of less than 2^32 elements"),
            );));
        }
        let mut value = self.staged(&init.expr)?;
        if let Some(ty) = annotation {
            value = quote_spanned!(init.expr.span()=> ::mibri::kernel::IntoValue::<#ty>::into_value(#value));
        }
        match pattern {
            Pat::Ident(name) if name.mutability.is_some() => {
                let ident = &name.ident;
                self.declare(ident.to_string(), Name::Variable);
                Ok(quote!(#conditions let #ident = ::mibri::kernel::Flow::variable(#value);))
            }
            Pat::Tuple(tuple) => {
                let mut variables = TokenStream::new();
                let mut elements = Vec::new();
                for element in &tuple.elems {
                    match element {
                        Pat::Ident(name) if name.mutability.is_some() => {
                            let ident = &name.ident;
                            self.declare(ident.to_string(), Name::Variable);
                            elements.push(quote!(#ident));
                            variables.extend(quote!(#conditions let #ident = ::mibri::kernel::Flow::variable(#ident);));
                        }
                        element => {
                            self.declare_pattern(element);
                            elements.push(quote!(#element));
                        }
                    }
                }
                Ok(quote!(#conditions let (#(#elements,)*) = #value; #variables))
            }
            pattern => {
                self.declare_pattern(pattern);
                Ok(quote!(#conditions let #pattern = #value;))
            }
        }
    }

    /// An expression whose result is kept: a literal becomes a value of the
    /// kernel whose type follows from its use.
    pub fn staged(&mut self, expr: &Expr) -> Result<TokenStream> {
        match expr {
            Expr::Lit(literal) => Ok(Self::literal(&literal.lit, false).unwrap_or_else(|| quote!(#expr))),
            Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) => {
                if let Expr::Lit(literal) = &*unary.expr
                    && let Some(tokens) = Self::literal(&literal.lit, true)
                {
                    return Ok(tokens);
                }
                self.value(expr)
            }
            Expr::Paren(paren) => self.staged(&paren.expr),
            Expr::Group(group) => self.staged(&group.expr),
            Expr::Tuple(tuple) => {
                let element = |e| Self::expect_plain(e).and_then(|()| self.staged(e));
                let elements = tuple.elems.iter().map(element).collect::<Result<Vec<_>>>()?;
                Ok(quote!((#(#elements,)*)))
            }
            _ => self.value(expr),
        }
    }

    /// An integer literal without a type, as one of the type `ty`, whose largest number is
    /// `most`.
    pub(super) fn typed_literal(expr: &Expr, ty: &str, most: u64) -> Result<Option<TokenStream>> {
        match expr {
            Expr::Lit(syn::ExprLit { lit: Lit::Int(int), .. }) if int.suffix().is_empty() => {
                // (Rust's own lint says nothing about code that a macro wrote.)
                if !int.base10_parse::<u64>().is_ok_and(|number| number <= most) {
                    return Err(Error::new(int.span(), format!("literal out of range for `{ty}`")));
                }
                let span = Span::mixed_site().located_at(int.span());
                let typed = syn::LitInt::new(&format!("{int}{ty}"), span);
                Ok(Some(quote!(#typed)))
            }
            Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) && ty.starts_with('i') => {
                // (There is one more negative number.)
                Ok(Self::typed_literal(&unary.expr, ty, most + 1)?.map(|literal| quote!((-#literal))))
            }
            Expr::Paren(paren) => Self::typed_literal(&paren.expr, ty, most),
            Expr::Group(group) => Self::typed_literal(&group.expr, ty, most),
            _ => Ok(None),
        }
    }
}
