//! What can be read and assigned to: variables, elements, and parts of them.

use super::{Name, Translator};
use crate::types::Swizzle;
use proc_macro2::{Ident, Span, TokenStream};
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{BinOp, Error, Expr, ExprAssign, ExprBinary, Member, Result, UnOp};

impl Translator {
    /// The place an expression names, if it names one.
    pub(super) fn place(&mut self, expr: &Expr) -> Result<Option<TokenStream>> {
        Ok(match expr {
            Expr::Path(_) if self.is_name(expr, Name::Variable) => Some(quote!(#expr)),
            Expr::Index(index) => {
                let base = self.place_or_borrowed(&index.expr)?;
                let at = match Self::typed_literal(&index.index, "u32")? {
                    Some(literal) => literal,
                    None => self.value(&index.index)?,
                };
                Some(quote_spanned!(expr.span()=> (#base).at(#at)))
            }
            Expr::Field(field) => {
                let Member::Named(name) = &field.member else { return Ok(None) };
                let swizzle = Swizzle::of(name);
                if swizzle == Swizzle::Value {
                    return Ok(None);
                }
                self.place(&field.base)?.map(|base| match swizzle {
                    Swizzle::None => quote_spanned!(expr.span()=> (#base).#name),
                    _ => quote_spanned!(expr.span()=> (#base).#name()),
                })
            }
            Expr::Paren(paren) => self.place(&paren.expr)?,
            Expr::Group(group) => self.place(&group.expr)?,
            Expr::Unary(unary) if matches!(unary.op, UnOp::Deref(_)) => self.place(&unary.expr)?,
            _ => None,
        })
    }

    /// The place, or the value of what has none.
    pub(super) fn place_or_borrowed(&mut self, expr: &Expr) -> Result<TokenStream> {
        match self.place(expr)? {
            Some(place) => Ok(place),
            None => self.borrowed(expr),
        }
    }

    /// The value of an expression that may name an array, which is not copied here.
    pub(super) fn borrowed(&mut self, expr: &Expr) -> Result<TokenStream> {
        if self.is_name(expr, Name::Array) { Ok(quote!(#expr)) } else { self.value(expr) }
    }

    /// `place = value`
    pub(super) fn assignment(&mut self, assign: &ExprAssign) -> Result<TokenStream> {
        if matches!(&*assign.left, Expr::Infer(_)) {
            let right = self.value(&assign.right)?;
            return Ok(quote!(let _ = #right));
        }
        let place = self.assigned(&assign.left)?;
        let right = self.value(&assign.right)?;
        // The right side is computed first, as in Rust.
        let value = Ident::new("value", Span::mixed_site());
        Ok(quote_spanned! {assign.span()=>
            { let #value = #right; ::mibri::support::Variable::set(&#place, #value) }
        })
    }

    /// `place += value` and the like, if it is one.
    pub(super) fn compound_assignment(&mut self, binary: &ExprBinary) -> Result<Option<TokenStream>> {
        let op = match binary.op {
            BinOp::AddAssign(_) => quote!(+),
            BinOp::SubAssign(_) => quote!(-),
            BinOp::MulAssign(_) => quote!(*),
            BinOp::DivAssign(_) => quote!(/),
            BinOp::RemAssign(_) => quote!(%),
            BinOp::BitAndAssign(_) => quote!(&),
            BinOp::BitOrAssign(_) => quote!(|),
            BinOp::BitXorAssign(_) => quote!(^),
            BinOp::ShlAssign(_) => quote!(<<),
            BinOp::ShrAssign(_) => quote!(>>),
            _ => return Ok(None),
        };
        let place = self.assigned(&binary.left)?;
        let right = self.value(&binary.right)?;
        let [target, value] = ["target", "value"].map(|name| Ident::new(name, Span::mixed_site()));
        Ok(Some(quote_spanned! {binary.span()=> {
            let #value = #right;
            let #target = #place;
            ::mibri::support::Variable::set(&#target, ::mibri::support::Variable::get(&#target) #op #value)
        }}))
    }

    /// The place on the left side of an assignment.
    fn assigned(&mut self, expr: &Expr) -> Result<TokenStream> {
        if let Some(name) = Self::owner(expr).filter(|name| self.kind(name) == Some(Name::ReadOnly)) {
            let message = format!("`{name}` is a `&[T]`, which can only be read; take it as `&mut [T]`");
            return Err(Error::new(expr.span(), message));
        }
        self.place(expr)?.ok_or_else(|| {
            Error::new(expr.span(), "only `let mut` variables, elements and their fields can be assigned to")
        })
    }

    /// The name that a place is a part of.
    fn owner(expr: &Expr) -> Option<&Ident> {
        match expr {
            Expr::Path(path) => path.path.get_ident(),
            Expr::Index(index) => Self::owner(&index.expr),
            Expr::Field(field) => Self::owner(&field.base),
            Expr::Paren(paren) => Self::owner(&paren.expr),
            Expr::Group(group) => Self::owner(&group.expr),
            _ => None,
        }
    }
}
