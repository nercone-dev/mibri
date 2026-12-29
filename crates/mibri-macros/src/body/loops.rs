//! `for`, `while` and `loop`.

use super::Translator;
use proc_macro2::TokenStream;
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Error, Expr, ExprForLoop, ExprLit, ExprLoop, ExprRange, ExprWhile, Label, Lit, RangeLimits, Result};

/// What `break` and `continue` leave.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Loop {
    Kernel,
    /// Its body is repeated while the kernel is built.
    Unrolled,
    /// The body of a closure, which belongs to no loop.
    Closure,
}

impl Translator {
    /// Runs `body`, which translates what is inside of a loop.
    pub(super) fn inside<R>(&mut self, kind: Loop, body: impl FnOnce(&mut Self) -> R) -> R {
        self.loops.push(kind);
        let result = body(self);
        self.loops.pop();
        result
    }

    pub(super) fn for_loop(&mut self, for_loop: &ExprForLoop) -> Result<TokenStream> {
        let (span, pattern) = (for_loop.span(), &for_loop.pat);
        Self::expect_no_label(&for_loop.label)?;
        let unroll = for_loop.attrs.iter().find(|a| a.path().is_ident("unroll"));
        // (All rounds are written out: there is no factor.)
        unroll.map(|attribute| attribute.meta.require_path_only()).transpose()?;
        let (kind, source) = match unroll {
            Some(_) => (Loop::Unrolled, self.value(&for_loop.expr)?),
            None => (Loop::Kernel, self.range(&for_loop.expr)?),
        };
        let body = self.scoped(|this| {
            this.declare_pattern(pattern);
            this.inside(kind, |this| this.block(&for_loop.body))
        })?;
        Ok(match kind {
            Loop::Unrolled => quote_spanned!(span=> for #pattern in #source { #body }),
            _ => quote_spanned!(span=> ::mibri::support::Flow::for_each(#source, |#pattern| { #body })),
        })
    }

    /// What a loop of the kernel goes through.
    fn range(&mut self, expr: &Expr) -> Result<TokenStream> {
        let span = expr.span();
        match expr {
            Expr::Paren(paren) => self.range(&paren.expr),
            Expr::Group(group) => self.range(&group.expr),
            Expr::MethodCall(call) if call.method == "step_by" || call.method == "rev" => {
                let range = self.range(&call.receiver)?;
                let method = &call.method;
                let arguments = self.arguments(&call.args)?;
                Ok(quote_spanned!(span=> #range.#method(#(#arguments),*)))
            }
            Expr::Range(ExprRange { start: Some(start), end: Some(end), limits: RangeLimits::HalfOpen(_), .. }) => {
                // Where nothing gives a type, it is the one of indices.
                let is_untyped =
                    |e: &Expr| matches!(e, Expr::Lit(ExprLit { lit: Lit::Int(int), .. }) if int.suffix().is_empty());
                let ty = (is_untyped(start) && is_untyped(end)).then(|| quote!(::<u32>));
                let (start, end) = (self.value(start)?, self.value(end)?);
                Ok(quote_spanned!(span=> ::mibri::support::Flow::range #ty(#start, #end)))
            }
            _ => Err(Error::new(
                span,
                "a loop of a kernel goes through `a..b`, `(a..b).step_by(n)` or `(a..b).rev()`; \
                 mark it `#[unroll]` to repeat its body while the kernel is built",
            )),
        }
    }

    pub(super) fn while_loop(&mut self, while_loop: &ExprWhile) -> Result<TokenStream> {
        Self::expect_no_label(&while_loop.label)?;
        let condition = self.inside(Loop::Closure, |this| this.value(&while_loop.cond))?;
        let body = self.inside(Loop::Kernel, |this| this.block(&while_loop.body))?;
        Ok(quote_spanned!(while_loop.span()=> ::mibri::support::Flow::while_loop(|| #condition, || { #body })))
    }

    pub(super) fn endless_loop(&mut self, endless: &ExprLoop) -> Result<TokenStream> {
        Self::expect_no_label(&endless.label)?;
        let body = self.inside(Loop::Kernel, |this| this.block(&endless.body))?;
        Ok(quote_spanned!(endless.span()=> ::mibri::support::Flow::while_loop(|| true, || { #body })))
    }

    fn expect_no_label(label: &Option<Label>) -> Result<()> {
        match label {
            Some(label) => Err(Error::new(label.span(), "loops of a kernel cannot have labels")),
            None => Ok(()),
        }
    }
}
