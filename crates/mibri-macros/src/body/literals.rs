//! Numbers, whose type follows from their use.

use super::Translator;
use proc_macro2::{Span, TokenStream};
use quote::{quote, quote_spanned};
use syn::{Error, Expr, ExprLit, Lit, LitInt, Result, UnOp};

impl Translator {
    /// An expression whose result is kept: a literal becomes a value of the
    /// kernel whose type follows from its use.
    pub(super) fn staged(&mut self, expr: &Expr) -> Result<TokenStream> {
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

    /// The value of the kernel, or nothing for a literal that is no number of a kernel.
    fn literal(literal: &Lit, is_negative: bool) -> Option<TokenStream> {
        let sign = is_negative.then(|| quote!(-));
        let span = literal.span();
        match literal {
            Lit::Int(int) if int.suffix().is_empty() => {
                Some(quote_spanned!(span=> ::mibri::support::Support::integer(#sign #int)))
            }
            Lit::Float(float) if float.suffix().is_empty() => {
                let digits = float.base10_digits();
                if let (Ok(double), Ok(single)) = (digits.parse::<f64>(), digits.parse::<f32>())
                    && double as f32 != single
                {
                    return Some(
                        quote_spanned!(span=> ::mibri::support::Support::decimal(#sign #float, #sign #single)),
                    );
                }
                Some(quote_spanned!(span=> ::mibri::support::Support::float(#sign #float)))
            }
            // Sizes only exist on the host.
            Lit::Int(int) if matches!(int.suffix(), "usize" | "isize" | "u128" | "i128") => None,
            Lit::Int(_) | Lit::Float(_) | Lit::Bool(_) => {
                Some(quote_spanned!(span=> ::mibri::support::KernelType::constant(#sign #literal)))
            }
            _ => None,
        }
    }

    /// An integer literal without a type, as one of the type `ty`, if it is one and `ty` a type
    /// of integers.
    pub(super) fn typed_literal(expr: &Expr, ty: &str) -> Result<Option<TokenStream>> {
        let largest = match ty {
            "i8" => i8::MAX as u64,
            "u8" => u8::MAX.into(),
            "i16" => i16::MAX as u64,
            "u16" => u16::MAX.into(),
            "i32" => i32::MAX as u64,
            "u32" => u32::MAX.into(),
            "i64" => i64::MAX as u64,
            "u64" => u64::MAX,
            _ => return Ok(None),
        };
        Self::literal_up_to(expr, ty, largest)
    }

    fn literal_up_to(expr: &Expr, ty: &str, largest: u64) -> Result<Option<TokenStream>> {
        match expr {
            Expr::Lit(ExprLit { lit: Lit::Int(int), .. }) if int.suffix().is_empty() => {
                // (Rust's own lint says nothing about code that a macro wrote.)
                if !int.base10_parse::<u64>().is_ok_and(|number| number <= largest) {
                    return Err(Error::new(int.span(), format!("literal out of range for `{ty}`")));
                }
                let span = Span::mixed_site().located_at(int.span());
                let typed = LitInt::new(&format!("{int}{ty}"), span);
                Ok(Some(quote!(#typed)))
            }
            Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) && ty.starts_with('i') => {
                // (There is one more negative number.)
                Ok(Self::literal_up_to(&unary.expr, ty, largest + 1)?.map(|literal| quote!((-#literal))))
            }
            Expr::Paren(paren) => Self::literal_up_to(&paren.expr, ty, largest),
            Expr::Group(group) => Self::literal_up_to(&group.expr, ty, largest),
            _ => Ok(None),
        }
    }
}
