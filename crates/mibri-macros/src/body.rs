//! What functions do, as calls that record it.

mod control;
mod locals;
mod names;
mod values;

use control::Loop;
use names::Name;
use proc_macro2::{Ident, Span, TokenStream};
use quote::quote;
use std::collections::HashMap;
use syn::{Attribute, Block, Expr, Result, Stmt};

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

/// Turns the body of a kernel into code that records it.
pub struct Translator {
    scopes: Vec<HashMap<String, Name>>,
    loops: Vec<Loop>,
    returns: Return,
    /// Whether the body has a `return`.
    pub returned: bool,
}

impl Translator {
    pub fn new(returns: Return) -> Self {
        Self { scopes: vec![HashMap::new()], loops: Vec::new(), returns, returned: false }
    }

    /// The variable `return` writes the result of a function to.
    pub fn result() -> Ident {
        Ident::new("result", Span::mixed_site())
    }

    fn attributes(expr: &Expr) -> &[Attribute] {
        macro_rules! of {
            ($($kind:ident)*) => {
                match expr {
                    $(Expr::$kind(expr) => &expr.attrs,)*
                    _ => &[],
                }
            };
        }
        of!(Array Assign Binary Block Break Call Cast Closure Continue Field ForLoop If Index Lit Loop Macro Match
            MethodCall Paren Path Range Reference Repeat Return Struct Tuple Unary Unsafe While)
    }

    const NO_COPIES: &str = "an array cannot be copied in a kernel; borrow it with `&mut`, or copy its elements";

    /// The statements of a block, without braces.
    pub fn block(&mut self, block: &Block) -> Result<TokenStream> {
        self.open_scope();
        let mut out = TokenStream::new();
        for (index, statement) in block.stmts.iter().enumerate() {
            let last = index + 1 == block.stmts.len();
            out.extend(self.statement(statement, last)?);
        }
        self.close_scope();
        Ok(out)
    }

    fn statement(&mut self, statement: &Stmt, last: bool) -> Result<TokenStream> {
        match statement {
            Stmt::Local(local) => self.local(local),
            Stmt::Item(item) => Ok(quote!(#item)),
            Stmt::Expr(expr, end) => {
                let attributes = Self::attributes(expr).iter();
                // Loops see to `unroll` themselves.
                let is_unroll = |a: &&Attribute| matches!(expr, Expr::ForLoop(_)) && a.path().is_ident("unroll");
                let attributes: Vec<_> = attributes.filter(|a| !is_unroll(a)).cloned().collect();
                let conditions = Self::conditions(&attributes)?;
                if !conditions.is_empty() {
                    // It may be gone, so it gives nothing.
                    let expr = self.value(expr)?;
                    return Ok(quote!(#conditions { let () = #expr; }));
                }
                if last && end.is_none() {
                    return self.staged(expr);
                }
                let expr = self.value(expr)?;
                Ok(quote!(#expr;))
            }
            Stmt::Macro(m) => {
                let conditions = Self::conditions(&m.attrs)?;
                let inner = &m.mac;
                let expr = self.macro_call(inner);
                // (With `cfg` it may be gone, so it gives nothing.)
                let is_result = last && m.semi_token.is_none() && conditions.is_empty();
                Ok(if is_result { expr } else { quote!(#conditions { #expr; }) })
            }
        }
    }
}
