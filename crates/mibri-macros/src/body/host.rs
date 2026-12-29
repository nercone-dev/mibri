//! What has to do with the host only, and is decided while the kernel is built.

use super::Translator;
use proc_macro2::{Group, TokenStream, TokenTree};
use quote::{ToTokens, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Expr, ExprIf, ExprMatch, Macro, Result};

impl Translator {
    /// `host!(...)` is what is inside of it, and other macros stay as they are.
    pub(super) fn macro_call(call: &Macro) -> TokenStream {
        if call.path.is_ident("host") {
            let tokens = &call.tokens;
            quote!({ #tokens })
        } else {
            quote!(#call)
        }
    }

    /// An `if let`, which stays one: patterns can only match something of the host.
    pub(super) fn conditional_of_host(&mut self, conditional: &ExprIf) -> Result<TokenStream> {
        let (condition, then) = self.scoped(|this| {
            let condition = this.host_condition(&conditional.cond);
            this.block(&conditional.then_branch).map(|then| (condition, then))
        })?;
        let otherwise = conditional.else_branch.as_ref().map(|(_, e)| self.value(e)).transpose()?;
        let otherwise = otherwise.map(|e| quote!(else { #e }));
        Ok(quote_spanned!(conditional.span()=> if #condition { #then } #otherwise))
    }

    pub(super) fn has_let(expr: &Expr) -> bool {
        match expr {
            Expr::Let(_) => true,
            Expr::Binary(binary) => Self::has_let(&binary.left) || Self::has_let(&binary.right),
            _ => false,
        }
    }

    /// A condition with `let`s, whose names are declared.
    fn host_condition(&mut self, expr: &Expr) -> TokenStream {
        match expr {
            Expr::Let(matched) => {
                let (pattern, value) = (&matched.pat, Self::without_marks(matched.expr.to_token_stream()));
                self.declare_pattern(pattern);
                quote!(let #pattern = #value)
            }
            Expr::Binary(binary) if Self::has_let(expr) => {
                let left = self.host_condition(&binary.left);
                let (op, right) = (&binary.op, self.host_condition(&binary.right));
                quote!(#left #op #right)
            }
            _ => Self::without_marks(expr.to_token_stream()),
        }
    }

    /// Takes `host!` out of an expression, all of which is of the host.
    fn without_marks(tokens: TokenStream) -> TokenStream {
        let mut out = TokenStream::new();
        let mut rest = tokens.into_iter().peekable();
        while let Some(token) = rest.next() {
            let is_mark = matches!(&token, TokenTree::Ident(word) if word == "host");
            if is_mark && rest.next_if(|next| matches!(next, TokenTree::Punct(p) if p.as_char() == '!')).is_some() {
                if let Some(TokenTree::Group(inner)) = rest.next() {
                    let inner = Self::without_marks(inner.stream());
                    out.extend(quote!((#inner)));
                }
                continue;
            }
            out.extend([match token {
                TokenTree::Group(group) => {
                    let mut inner = Group::new(group.delimiter(), Self::without_marks(group.stream()));
                    inner.set_span(group.span());
                    TokenTree::Group(inner)
                }
                token => token,
            }]);
        }
        out
    }

    /// A `match` with patterns that only the host can test.
    pub(super) fn matched_by_host(&mut self, matched: &ExprMatch, scrutinee: TokenStream) -> Result<TokenStream> {
        let mut arms = TokenStream::new();
        for arm in &matched.arms {
            let pattern = &arm.pat;
            let body = self.scoped(|this| {
                this.declare_pattern(pattern);
                this.staged(&arm.body)
            })?;
            arms.extend(quote!(#pattern => { #body }));
        }
        Ok(quote_spanned!(matched.span()=> match #scrutinee { #arms }))
    }
}
