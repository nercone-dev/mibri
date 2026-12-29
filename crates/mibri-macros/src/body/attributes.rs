//! Attributes of statements and expressions.

use super::Translator;
use proc_macro2::TokenStream;
use quote::quote;
use syn::spanned::Spanned;
use syn::{Attribute, Error, Expr, Result};

impl Translator {
    /// The `cfg`s among the attributes of a statement. Lints mean nothing in
    /// what a kernel becomes; anything else would be lost without a word.
    pub(super) fn conditions<'a>(attributes: impl IntoIterator<Item = &'a Attribute>) -> Result<TokenStream> {
        let mut out = TokenStream::new();
        for attribute in attributes {
            let path = attribute.path();
            if path.is_ident("cfg") {
                out.extend(quote!(#attribute));
            } else if !["allow", "expect", "warn", "deny", "doc"].iter().any(|name| path.is_ident(name)) {
                return Err(Error::new(attribute.span(), "this attribute has no meaning in a kernel"));
            }
        }
        Ok(out)
    }

    /// The same of an expression that is a statement.
    pub(super) fn statement_conditions(expr: &Expr) -> Result<TokenStream> {
        // Loops see to `unroll` themselves.
        let is_unroll = |a: &Attribute| matches!(expr, Expr::ForLoop(_)) && a.path().is_ident("unroll");
        Self::conditions(Self::attributes(expr).iter().filter(|a| !is_unroll(a)))
    }

    /// Refuses `cfg` and other attributes where they would be left out without a
    /// word.
    pub(super) fn expect_plain(expr: &Expr) -> Result<()> {
        Self::expect_none(Self::attributes(expr))
    }

    pub(super) fn expect_none(attributes: &[Attribute]) -> Result<()> {
        match attributes.first() {
            Some(attribute) => Err(Error::new(attribute.span(), "attributes cannot be used here in a kernel")),
            None => Ok(()),
        }
    }

    fn attributes(expr: &Expr) -> &[Attribute] {
        macro_rules! of {
            ($($kind:ident)*) => {
                match expr {
                    $(Expr::$kind(expr) => &expr.attrs,)*
                    _ => &[],
                }
            };
        }
        of!(Array Assign Binary Block Break Call Cast Closure Continue Field ForLoop If Index Lit Loop Macro Match
            MethodCall Paren Path Range Reference Repeat Return Struct Tuple Unary Unsafe While)
    }
}
