//! `if` and `match`.

use super::Translator;
use proc_macro2::{Ident, Span, TokenStream};
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Error, Expr, ExprIf, ExprLit, ExprMatch, Pat, Result};

/// One way of an `if`.
struct Branch {
    code: TokenStream,
    /// Whether control always leaves it, so that it gives nothing.
    leaves: bool,
}

impl Branch {
    /// An `if` with both branches. One that leaves takes no part in the type
    /// of the result.
    fn choose(span: Span, test: TokenStream, then: Self, otherwise: Self) -> Self {
        let leaves = then.leaves && otherwise.leaves;
        let then_leaves = then.leaves;
        let code = if then.leaves == otherwise.leaves {
            let (then, otherwise) = (then.code, otherwise.code);
            quote_spanned!(span=> ::mibri::support::Flow::if_else(#test, || { #then }, || { #otherwise }))
        } else {
            let (leaving, giving) = if then_leaves { (then.code, otherwise.code) } else { (otherwise.code, then.code) };
            quote_spanned!(span=>
                ::mibri::support::Support::if_else_leaving(#test, #then_leaves, || { #leaving }, || { #giving })
            )
        };
        Self { code, leaves }
    }
}

/// The arms of a `match` whose patterns are literals, with a `_` at the end.
struct LiteralArms<'a> {
    cases: Vec<(Vec<&'a ExprLit>, &'a Expr)>,
    fallback: Option<&'a Expr>,
}

impl<'a> LiteralArms<'a> {
    /// Nothing if there are other patterns, or no literals at all.
    fn new(matched: &'a ExprMatch) -> Result<Option<Self>> {
        let mut arms = Self { cases: Vec::new(), fallback: None };
        let mut is_plain = true;
        for arm in &matched.arms {
            let mut values = Vec::new();
            if matches!(arm.pat, Pat::Wild(_)) {
                if arms.fallback.replace(&*arm.body).is_some() {
                    return Err(Error::new(arm.span(), "a `_` arm before this one takes everything"));
                }
            } else if Self::literals(&arm.pat, &mut values) && arms.fallback.is_none() {
                arms.cases.push((values, &arm.body));
            } else {
                is_plain = false;
            }
        }
        Ok((is_plain && !arms.cases.is_empty()).then_some(arms))
    }

    /// Whether the pattern is `1 | 2 | 3`. Adds the numbers to `out`.
    fn literals(pattern: &'a Pat, out: &mut Vec<&'a ExprLit>) -> bool {
        match pattern {
            Pat::Lit(literal) => {
                out.push(literal);
                true
            }
            Pat::Or(or) => or.cases.iter().all(|case| Self::literals(case, out)),
            _ => false,
        }
    }
}

impl Translator {
    pub(super) fn conditional(&mut self, conditional: &ExprIf) -> Result<TokenStream> {
        if Self::has_let(&conditional.cond) {
            return self.conditional_of_host(conditional);
        }
        let span = conditional.span();
        let test = self.value(&conditional.cond)?;
        let then = self.block(&conditional.then_branch)?;
        let Some((_, otherwise)) = &conditional.else_branch else {
            return Ok(quote_spanned!(span=> ::mibri::support::Flow::if_then(#test, || { #then })));
        };
        let then = Branch { code: then, leaves: Self::block_leaves(&conditional.then_branch) };
        let otherwise = Branch { code: self.value(otherwise)?, leaves: Self::leaves(otherwise) };
        Ok(Branch::choose(span, test, then, otherwise).code)
    }

    /// A `match` on literals becomes a chain of `if`s; any other one
    /// is decided while the kernel is built.
    pub(super) fn matched(&mut self, matched: &ExprMatch) -> Result<TokenStream> {
        let span = matched.span();
        let literal_arms = LiteralArms::new(matched)?;
        let scrutinee = self.value(&matched.expr)?;
        let has_conditions = |attributes| !Self::conditions(attributes).is_ok_and(|conditions| conditions.is_empty());
        if let Some(arm) = matched.arms.iter().find(|arm| has_conditions(&arm.attrs)) {
            return Err(Error::new(arm.span(), "the arms of a `match` in a kernel have no attributes"));
        }
        let Some(LiteralArms { cases, fallback }) = literal_arms else {
            return self.matched_by_host(matched, scrutinee);
        };
        let Some(fallback) = fallback else {
            return Err(Error::new(span, "a `match` in a kernel needs a `_` arm at the end"));
        };
        let tested = Ident::new("tested", Span::mixed_site());
        let mut chain = self.arm(fallback)?;
        for (values, body) in cases.into_iter().rev() {
            let tests = values.iter().map(|value| quote!(::mibri::support::Language::eq(#tested, #value)));
            let test = tests.reduce(|any, test| quote!(::mibri::support::Condition::or(#any, || #test)));
            chain = Branch::choose(span, test.unwrap_or_default(), self.arm(body)?, chain);
        }
        let chain = chain.code;
        Ok(quote_spanned!(span=> { let #tested = #scrutinee; #chain }))
    }

    fn arm(&mut self, body: &Expr) -> Result<Branch> {
        Ok(Branch { code: self.staged(body)?, leaves: Self::leaves(body) })
    }
}
