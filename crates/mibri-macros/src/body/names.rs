//! What names stand for, where they are visible.

use super::Translator;
use proc_macro2::{Ident, TokenStream, TokenTree};
use std::collections::HashMap;
use syn::{Expr, Pat, Stmt};

/// What a name of the kernel stands for.
#[derive(Clone, Copy, PartialEq)]
pub enum Name {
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
    /// Runs `body`. Names that are declared in it are gone afterwards.
    pub(super) fn scoped<R>(&mut self, body: impl FnOnce(&mut Self) -> R) -> R {
        self.scopes.push(HashMap::new());
        let result = body(self);
        self.scopes.pop();
        result
    }

    pub fn declare(&mut self, name: &Ident, kind: Name) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), kind);
        }
    }

    /// Declares every name in a pattern as a value.
    pub(super) fn declare_pattern(&mut self, pattern: &Pat) {
        match pattern {
            Pat::Ident(p) => {
                self.declare(&p.ident, Name::Value);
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

    pub(super) fn kind(&self, name: &Ident) -> Option<Name> {
        let name = name.to_string();
        self.scopes.iter().rev().find_map(|scope| scope.get(&name)).copied()
    }

    /// Whether an expression is nothing but a name of this kind.
    pub(super) fn is_name(&self, expr: &Expr, kind: Name) -> bool {
        match expr {
            Expr::Path(path) => path.path.get_ident().is_some_and(|name| self.kind(name) == Some(kind)),
            Expr::Paren(paren) => self.is_name(&paren.expr, kind),
            Expr::Group(group) => self.is_name(&group.expr, kind),
            Expr::Block(block) => {
                matches!(block.block.stmts.last(), Some(Stmt::Expr(e, None)) if self.is_name(e, kind))
            }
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
}
