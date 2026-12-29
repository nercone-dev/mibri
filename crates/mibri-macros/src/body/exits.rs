//! `return`, `break` and `continue`, and what always ends in one of them.

use super::Translator;
use super::loops::Loop;
use proc_macro2::{Ident, Span, TokenStream};
use quote::{ToTokens, quote_spanned};
use syn::spanned::Spanned;
use syn::{Block, Error, Expr, ExprBreak, ExprContinue, ExprReturn, Result, Stmt};

/// What `return` means where it stands.
#[derive(Clone, Copy, PartialEq)]
pub enum Return {
    /// In a compute kernel it ends the invocation.
    Kernel,
    /// In a function without a result it leaves the function.
    Procedure,
    /// In a function with a result it gives that.
    Function,
    /// Shaders give their result as the last expression.
    Shader,
    /// A closure runs as a part of the kernel around it.
    Closure,
}

impl Translator {
    /// The variable `return` writes the result of a function to.
    pub fn result() -> Ident {
        Ident::new("result", Span::mixed_site())
    }

    pub(super) fn return_exit(&mut self, exit: &ExprReturn) -> Result<TokenStream> {
        let span = exit.span();
        self.returned = true;
        let leave = quote_spanned!(span=> ::mibri::support::Flow::return_kernel());
        let message = match (self.returns, &exit.expr) {
            (Return::Kernel | Return::Procedure, None) => return Ok(leave),
            (Return::Function, Some(value)) => {
                let (result, value) = (Self::result(), self.value(value)?);
                return Ok(quote_spanned!(span=> { ::mibri::support::Variable::set(&#result, #value); #leave }));
            }
            (Return::Kernel, Some(_)) => "a kernel has no result",
            (Return::Procedure, Some(_)) => "this function has no result",
            (Return::Function, None) => "this function has a result, which `return` gives",
            (Return::Shader, _) => "a shader gives its result as the last expression, not with `return`",
            (Return::Closure, _) => "a closure in a kernel gives its result as the last expression, not with `return`",
        };
        Err(Error::new(span, message))
    }

    pub(super) fn break_exit(&self, exit: &ExprBreak) -> Result<TokenStream> {
        let span = exit.span();
        self.expect_loop(exit.label.is_some() || exit.expr.is_some(), span)?;
        Ok(quote_spanned!(span=> ::mibri::support::Flow::break_loop()))
    }

    pub(super) fn continue_exit(&self, exit: &ExprContinue) -> Result<TokenStream> {
        let span = exit.span();
        self.expect_loop(exit.label.is_some(), span)?;
        Ok(quote_spanned!(span=> ::mibri::support::Flow::continue_loop()))
    }

    /// Refuses an exit with a label or value, and one where there is no loop of the kernel.
    fn expect_loop(&self, has_target: bool, span: Span) -> Result<()> {
        let message = match self.loops.last() {
            _ if has_target => "loops of a kernel can only be left one at a time and without a value",
            Some(Loop::Kernel) => return Ok(()),
            Some(Loop::Unrolled) => "an unrolled loop cannot be left: its body is repeated while the kernel is built",
            Some(Loop::Closure) | None => "there is no loop here to leave",
        };
        Err(Error::new(span, message))
    }

    /// Whether control always leaves an expression by `return`, `break` or
    /// `continue`, so that it has no value.
    pub(super) fn leaves(expr: &Expr) -> bool {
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
}
