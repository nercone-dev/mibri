//! Conditions, loops and the ways out of them.

use super::{Return, Translator};
use proc_macro2::{Ident, Span, TokenStream, TokenTree};
use quote::{ToTokens, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Attribute, Block, Error, Expr, Lit, Pat, Result, Stmt};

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
    /// The `cfg`s among the attributes of a statement. Lints mean nothing in
    /// what a kernel becomes; anything else would be lost without a word.
    pub(super) fn conditions(attributes: &[Attribute]) -> Result<TokenStream> {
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

    pub(super) fn conditional(&mut self, conditional: &syn::ExprIf) -> Result<TokenStream> {
        let span = conditional.span();
        if Self::has_let(&conditional.cond) {
            self.open_scope();
            let cond = self.lets(&conditional.cond);
            let then = self.block(&conditional.then_branch)?;
            self.close_scope();
            let otherwise = conditional.else_branch.as_ref().map(|(_, e)| self.value(e)).transpose()?;
            let otherwise = otherwise.map(|e| quote!(else { #e }));
            return Ok(quote_spanned!(span=> if #cond { #then } #otherwise));
        }
        let condition = self.value(&conditional.cond)?;
        let then = self.block(&conditional.then_branch)?;
        Ok(match &conditional.else_branch {
            None => quote_spanned!(span=> ::mibri::kernel::Flow::if_then(#condition, || { #then })),
            Some((_, otherwise)) => {
                let leaves = (Self::block_leaves(&conditional.then_branch), Self::leaves(otherwise));
                let otherwise = self.value(otherwise)?;
                Self::branches(span, condition, (then, leaves.0), (otherwise, leaves.1))
            }
        })
    }

    fn has_let(expr: &Expr) -> bool {
        match expr {
            Expr::Let(_) => true,
            Expr::Binary(binary) => Self::has_let(&binary.left) || Self::has_let(&binary.right),
            _ => false,
        }
    }

    /// A condition with `let`s, whose patterns can only match something of the host.
    fn lets(&mut self, expr: &Expr) -> TokenStream {
        match expr {
            Expr::Let(matched) => {
                let (pattern, value) = (&matched.pat, Self::of_host(matched.expr.to_token_stream()));
                self.declare_pattern(pattern);
                quote!(let #pattern = #value)
            }
            Expr::Binary(binary) if Self::has_let(expr) => {
                let (left, op, right) = (self.lets(&binary.left), &binary.op, self.lets(&binary.right));
                quote!(#left #op #right)
            }
            _ => Self::of_host(expr.to_token_stream()),
        }
    }

    /// A `match` on integer literals becomes a chain of `if`s; any other one
    /// is decided while the kernel is built.
    pub(super) fn matched(&mut self, matched: &syn::ExprMatch) -> Result<TokenStream> {
        fn literals<'a>(pattern: &'a Pat, out: &mut Vec<&'a syn::ExprLit>) -> bool {
            match pattern {
                Pat::Lit(literal) => {
                    out.push(literal);
                    true
                }
                Pat::Or(or) => or.cases.iter().all(|case| literals(case, out)),
                _ => false,
            }
        }
        let span = matched.span();
        let mut cases = Vec::new();
        let mut fallback = None;
        let mut plain = true;
        for arm in &matched.arms {
            let mut values = Vec::new();
            if matches!(arm.pat, Pat::Wild(_)) && fallback.is_some() {
                return Err(Error::new(arm.span(), "a `_` arm before this one takes everything"));
            } else if matches!(arm.pat, Pat::Wild(_)) {
                fallback = Some(&arm.body);
            } else if literals(&arm.pat, &mut values) && fallback.is_none() {
                cases.push((values, &arm.body));
            } else {
                plain = false;
            }
        }
        let scrutinee = self.value(&matched.expr)?;
        let conditional = matched.arms.iter().find(|arm| !Self::conditions(&arm.attrs).is_ok_and(|c| c.is_empty()));
        if let Some(arm) = conditional {
            return Err(Error::new(arm.span(), "the arms of a `match` in a kernel have no attributes"));
        }
        let tested = Ident::new("tested", Span::mixed_site());
        if !plain || cases.is_empty() {
            let mut arms = TokenStream::new();
            for arm in &matched.arms {
                self.open_scope();
                self.declare_pattern(&arm.pat);
                let pattern = &arm.pat;
                let body = self.staged(&arm.body)?;
                self.close_scope();
                arms.extend(quote!(#pattern => { #body }));
            }
            return Ok(quote_spanned!(span=> match #scrutinee { #arms }));
        }
        let Some(fallback) = fallback else {
            return Err(Error::new(span, "a `match` in a kernel needs a `_` arm at the end"));
        };
        let mut chain = (self.staged(fallback)?, Self::leaves(fallback));
        for (values, body) in cases.into_iter().rev() {
            let body = (self.staged(body)?, Self::leaves(body));
            let leaves = body.1 && chain.1;
            let mut tests = values.iter().map(|v| quote!(::mibri::kernel::Language::eq(#tested, #v)));
            let first = tests.next();
            let test = tests.fold(quote!(#first), |all, test| quote!(::mibri::kernel::Condition::or(#all, || #test)));
            chain = (Self::branches(span, test, body, chain), leaves);
        }
        let chain = chain.0;
        Ok(quote_spanned!(span=> { let #tested = #scrutinee; #chain }))
    }

    /// An expression that only has to do with the host stays as it is, but for `host!`, which
    /// may mark it as such.
    fn of_host(tokens: TokenStream) -> TokenStream {
        let mut out = TokenStream::new();
        let mut rest = tokens.into_iter().peekable();
        while let Some(token) = rest.next() {
            let is_mark = matches!(&token, TokenTree::Ident(word) if word == "host");
            if is_mark && rest.next_if(|next| matches!(next, TokenTree::Punct(p) if p.as_char() == '!')).is_some() {
                if let Some(TokenTree::Group(inner)) = rest.next() {
                    let inner = Self::of_host(inner.stream());
                    out.extend(quote!((#inner)));
                }
                continue;
            }
            out.extend([match token {
                TokenTree::Group(group) => {
                    let mut inner = proc_macro2::Group::new(group.delimiter(), Self::of_host(group.stream()));
                    inner.set_span(group.span());
                    TokenTree::Group(inner)
                }
                token => token,
            }]);
        }
        out
    }

    pub(super) fn for_loop(&mut self, for_loop: &syn::ExprForLoop) -> Result<TokenStream> {
        let span = for_loop.span();
        Self::no_label(&for_loop.label)?;
        let unroll = for_loop.attrs.iter().find(|a| a.path().is_ident("unroll"));
        // (All rounds are written out: there is no factor.)
        unroll.map(|attribute| attribute.meta.require_path_only()).transpose()?;
        let unroll = unroll.is_some();
        let source = if unroll { self.value(&for_loop.expr)? } else { self.range(&for_loop.expr)? };
        self.open_scope();
        self.declare_pattern(&for_loop.pat);
        let kind = if unroll { Loop::Unrolled } else { Loop::Kernel };
        let body = self.inside(kind, |this| this.block(&for_loop.body))?;
        self.close_scope();
        let pattern = &for_loop.pat;
        Ok(if unroll {
            quote_spanned!(span=> for #pattern in #source { #body })
        } else {
            quote_spanned!(span=> ::mibri::kernel::Flow::for_each(#source, |#pattern| { #body }))
        })
    }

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
            Expr::Range(syn::ExprRange {
                start: Some(start),
                end: Some(end),
                limits: syn::RangeLimits::HalfOpen(_),
                ..
            }) => {
                let plain =
                    |e: &Expr| matches!(e, Expr::Lit(l) if matches!(&l.lit, Lit::Int(i) if i.suffix().is_empty()));
                let turbofish = (plain(start) && plain(end)).then(|| quote!(::<u32>));
                let (start, end) = (self.value(start)?, self.value(end)?);
                Ok(quote_spanned!(span=> ::mibri::kernel::Flow::range #turbofish(#start, #end)))
            }
            _ => Err(Error::new(
                span,
                "a loop of a kernel goes through `a..b`, `(a..b).step_by(n)` or `(a..b).rev()`; \
                 mark it `#[unroll]` to repeat its body while the kernel is built",
            )),
        }
    }

    pub(super) fn exit(&mut self, exit: &syn::ExprReturn) -> Result<TokenStream> {
        let span = exit.span();
        self.returned = true;
        let leave = quote_spanned!(span=> ::mibri::kernel::Flow::return_kernel());
        match (self.returns, &exit.expr) {
            (Return::Closure, _) => Err(Error::new(
                span,
                "a closure in a kernel gives its result as the last expression, not with `return`",
            )),
            (Return::Shader, _) => {
                Err(Error::new(span, "a shader gives its result as the last expression, not with `return`"))
            }
            (Return::Function, None) => Err(Error::new(span, "this function has a result, which `return` gives")),
            (Return::Procedure, Some(_)) => Err(Error::new(span, "this function has no result")),
            (Return::Kernel | Return::Procedure, None) => Ok(leave),
            (Return::Kernel, Some(_)) => Err(Error::new(span, "a kernel has no result")),
            (Return::Function, Some(value)) => {
                let value = self.value(value)?;
                let result = Self::result();
                Ok(quote_spanned!(span=> { ::mibri::kernel::Variable::set(&#result, #value); #leave }))
            }
        }
    }

    pub(super) fn no_label(label: &Option<syn::Label>) -> Result<()> {
        match label {
            Some(label) => Err(Error::new(label.span(), "loops of a kernel cannot have labels")),
            None => Ok(()),
        }
    }

    pub(super) fn no_target(has_target: bool, span: Span) -> Result<()> {
        if has_target {
            return Err(Error::new(span, "loops of a kernel can only be left one at a time and without a value"));
        }
        Ok(())
    }

    /// Whether control always leaves an expression by `return`, `break` or
    /// `continue`, so that it has no value.
    fn leaves(expr: &Expr) -> bool {
        match expr {
            Expr::Return(_) | Expr::Break(_) | Expr::Continue(_) => true,
            Expr::Paren(paren) => Self::leaves(&paren.expr),
            Expr::Group(group) => Self::leaves(&group.expr),
            Expr::Block(block) => Self::block_leaves(&block.block),
            Expr::Unsafe(block) => Self::block_leaves(&block.block),
            Expr::If(conditional) => {
                let otherwise = conditional.else_branch.as_ref().is_some_and(|(_, e)| Self::leaves(e));
                otherwise && Self::block_leaves(&conditional.then_branch)
            }
            // Not even an inner loop has a `break`, so nothing comes after it.
            Expr::Loop(endless) => !Self::mentions(endless.body.to_token_stream(), &|word| word == "break"),
            Expr::Match(matched) => !matched.arms.is_empty() && matched.arms.iter().all(|arm| Self::leaves(&arm.body)),
            _ => false,
        }
    }

    /// The same of a block, by its last statement.
    pub fn block_leaves(block: &Block) -> bool {
        matches!(block.stmts.last(), Some(Stmt::Expr(expr, _)) if Self::leaves(expr))
    }

    /// An `if` with both branches. One that leaves takes no part in the type
    /// of the result.
    fn branches(span: Span, test: TokenStream, then: (TokenStream, bool), other: (TokenStream, bool)) -> TokenStream {
        let ((then, then_leaves), (otherwise, other_leaves)) = (then, other);
        if then_leaves == other_leaves {
            return quote_spanned!(span=> ::mibri::kernel::Flow::if_else(#test, || { #then }, || { #otherwise }));
        }
        let (leave, value) = if then_leaves { (then, otherwise) } else { (otherwise, then) };
        quote_spanned!(span=>
            ::mibri::kernel::Flow::if_else_leaving(#test, #then_leaves, || { #leave }, || { #value })
        )
    }
}
