//! What names stand for, where they are visible.

use super::Translator;
use super::control::Loop;
use proc_macro2::{Ident, Span, TokenStream, TokenTree};
use std::collections::HashMap;
use syn::{Error, Expr, Pat, Result, Stmt};

/// What a name of the kernel stands for.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Name {
    /// A value, or something of the host.
    Value,
    /// A variable: reading it is an operation of its own.
    Variable,
    /// An array, whose name stands for the one array wherever it goes.
    Array,
    /// A parameter `&[T]`, whose elements cannot be written.
    ReadOnly,
}

impl Translator {
    /// Names that are declared from now on are gone with [`close_scope`](Self::close_scope).
    pub(super) fn open_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    pub(super) fn close_scope(&mut self) {
        self.scopes.pop();
    }

    pub(super) fn inside<R>(&mut self, kind: Loop, body: impl FnOnce(&mut Self) -> R) -> R {
        self.loops.push(kind);
        let result = body(self);
        self.loops.pop();
        result
    }

    pub(super) fn leave(&self, span: Span) -> Result<()> {
        match self.loops.last() {
            Some(Loop::Kernel) => Ok(()),
            Some(Loop::Unrolled) => {
                Err(Error::new(span, "an unrolled loop cannot be left: its body is repeated while the kernel is built"))
            }
            Some(Loop::Closure) | None => Err(Error::new(span, "there is no loop here to leave")),
        }
    }

    pub fn declare_variable(&mut self, name: &syn::Ident) {
        self.declare(name.to_string(), Name::Variable);
    }

    pub fn declare_read_only(&mut self, name: &syn::Ident) {
        self.declare(name.to_string(), Name::ReadOnly);
    }

    pub(super) fn declare(&mut self, name: String, kind: Name) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, kind);
        }
    }

    pub(super) fn kind(&self, name: &Ident) -> Option<Name> {
        let name = name.to_string();
        self.scopes.iter().rev().find_map(|scope| scope.get(&name)).copied()
    }

    pub(super) fn names(&self, expr: &Expr, kind: Name) -> bool {
        match expr {
            Expr::Path(path) => path.path.get_ident().is_some_and(|name| self.kind(name) == Some(kind)),
            Expr::Paren(paren) => self.names(&paren.expr, kind),
            Expr::Group(group) => self.names(&group.expr, kind),
            Expr::Block(block) => matches!(block.block.stmts.last(), Some(Stmt::Expr(e, None)) if self.names(e, kind)),
            _ => false,
        }
    }

    /// Whether `test` holds for a word anywhere in the tokens.
    pub(super) fn mentions(tokens: TokenStream, test: &dyn Fn(&Ident) -> bool) -> bool {
        tokens.into_iter().any(|token| match token {
            TokenTree::Ident(ident) => test(&ident),
            TokenTree::Group(group) => Self::mentions(group.stream(), test),
            _ => false,
        })
    }

    pub(super) fn declare_pattern(&mut self, pattern: &Pat) {
        match pattern {
            Pat::Ident(p) => {
                self.declare(p.ident.to_string(), Name::Value);
                p.subpat.iter().for_each(|(_, p)| self.declare_pattern(p));
            }
            Pat::Or(p) => p.cases.iter().for_each(|p| self.declare_pattern(p)),
            Pat::Paren(p) => self.declare_pattern(&p.pat),
            Pat::Tuple(p) => p.elems.iter().for_each(|p| self.declare_pattern(p)),
            Pat::TupleStruct(p) => p.elems.iter().for_each(|p| self.declare_pattern(p)),
            Pat::Slice(p) => p.elems.iter().for_each(|p| self.declare_pattern(p)),
            Pat::Struct(p) => p.fields.iter().for_each(|f| self.declare_pattern(&f.pat)),
            Pat::Type(p) => self.declare_pattern(&p.pat),
            Pat::Reference(p) => self.declare_pattern(&p.pat),
            Pat::Guard(p) => self.declare_pattern(&p.pat),
            _ => {}
        }
    }
}
