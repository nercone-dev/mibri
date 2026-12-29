//! The translation of bodies: what a function does becomes calls that record it.
//!
//! [`Translator::block`] goes through the statements and [`Translator::value`] through
//! expressions. Each kind of syntax has its file:
//!
//! | | |
//! |---|---|
//! | `declarations` | `let` |
//! | `expressions` | The choice by the kind of an expression, operators, `as`, calls, closures and structures |
//! | `literals` | Numbers, whose type follows from their use |
//! | `places` | What can be assigned to, `=` and `+=` |
//! | `branches` | `if` and `match` |
//! | `loops` | `for`, `while` and `loop` |
//! | `exits` | `return`, `break` and `continue` |
//! | `host` | What stays as it is: `host!` and the conditions of `if let` |
//! | `names` | What the names in scope stand for |
//! | `attributes` | `#[cfg]` and others |

mod attributes;
mod branches;
mod declarations;
mod exits;
mod expressions;
mod host;
mod literals;
mod loops;
mod names;
mod places;

pub use exits::Return;
pub use names::Name;

use loops::Loop;
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::HashMap;
use syn::{Block, Result, Stmt};

/// Turns the body of a kernel into code that records it.
pub struct Translator {
    /// What names stand for, the innermost scope last.
    scopes: Vec<HashMap<String, Name>>,
    /// The loops around the current expression, the innermost last.
    loops: Vec<Loop>,
    returns: Return,
    /// Whether the body has a `return`.
    pub returned: bool,
}

impl Translator {
    pub fn new(returns: Return) -> Self {
        Self { scopes: vec![HashMap::new()], loops: Vec::new(), returns, returned: false }
    }

    /// The statements of a block, without braces.
    pub fn block(&mut self, block: &Block) -> Result<TokenStream> {
        self.scoped(|this| {
            let mut out = TokenStream::new();
            for (index, statement) in block.stmts.iter().enumerate() {
                out.extend(this.statement(statement, index + 1 == block.stmts.len())?);
            }
            Ok(out)
        })
    }

    fn statement(&mut self, statement: &Stmt, is_last: bool) -> Result<TokenStream> {
        match statement {
            Stmt::Local(local) => self.local(local),
            Stmt::Item(item) => Ok(quote!(#item)),
            Stmt::Expr(expr, semicolon) => {
                let conditions = Self::statement_conditions(expr)?;
                if !conditions.is_empty() {
                    // It may be gone, so it gives nothing.
                    let expr = self.value(expr)?;
                    return Ok(quote!(#conditions { let () = #expr; }));
                }
                if is_last && semicolon.is_none() {
                    return self.staged(expr);
                }
                let expr = self.value(expr)?;
                Ok(quote!(#expr;))
            }
            Stmt::Macro(call) => {
                let conditions = Self::conditions(&call.attrs)?;
                let expr = Self::macro_call(&call.mac);
                let is_result = is_last && call.semi_token.is_none() && conditions.is_empty();
                Ok(if is_result { expr } else { quote!(#conditions { #expr; }) })
            }
        }
    }
}
