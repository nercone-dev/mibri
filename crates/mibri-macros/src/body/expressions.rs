//! Expressions, by their kind.

use super::loops::Loop;
use super::{Name, Return, Translator};
use crate::derive::Structure;
use crate::types::Swizzle;
use proc_macro2::{Ident, Span, TokenStream};
use quote::{ToTokens, quote, quote_spanned};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{BinOp, Error, Expr, ExprBinary, ExprCast, ExprClosure, ExprStruct, Member, Result, Token, Type, UnOp};

impl Translator {
    /// An expression as an operand: literals stay as they are.
    pub(super) fn value(&mut self, expr: &Expr) -> Result<TokenStream> {
        let span = expr.span();
        if matches!(expr, Expr::Path(_)) && self.is_name(expr, Name::Array) {
            return Err(Error::new(span, Self::NO_COPIES));
        }
        if let Some(place) = self.place(expr)? {
            return Ok(quote_spanned!(span=> ::mibri::support::Variable::get(&#place)));
        }
        Ok(match expr {
            Expr::Lit(_) | Expr::Path(_) | Expr::Const(_) => quote!(#expr),
            Expr::Macro(call) => Self::macro_call(&call.mac),
            Expr::Paren(paren) => {
                let inner = self.value(&paren.expr)?;
                quote_spanned!(span=> (#inner))
            }
            Expr::Group(group) => self.value(&group.expr)?,
            Expr::Reference(reference) if reference.mutability.is_some() => self.place_or_borrowed(&reference.expr)?,
            Expr::Reference(reference) => self.borrowed(&reference.expr)?,
            Expr::Unary(unary) => {
                let inner = self.value(&unary.expr)?;
                match unary.op {
                    UnOp::Deref(_) => inner,
                    op => quote_spanned!(span=> (#op #inner)),
                }
            }
            Expr::Binary(binary) => self.binary(binary)?,
            Expr::Cast(cast) => self.cast(cast)?,
            Expr::Assign(assign) => self.assignment(assign)?,
            Expr::Field(field) => {
                let base = self.value(&field.base)?;
                match &field.member {
                    Member::Named(name) if Swizzle::of(name) != Swizzle::None => quote_spanned!(span=> (#base).#name()),
                    member => quote_spanned!(span=> (#base).#member),
                }
            }
            Expr::Call(call) => {
                let (function, arguments) = (&call.func, self.arguments(&call.args)?);
                quote_spanned!(span=> #function(#(#arguments),*))
            }
            Expr::MethodCall(call) => {
                let (method, turbofish) = (&call.method, &call.turbofish);
                let is_atomic = method.to_string().starts_with("atomic_");
                let receiver =
                    if is_atomic { self.place_or_borrowed(&call.receiver)? } else { self.borrowed(&call.receiver)? };
                let arguments = self.arguments(&call.args)?;
                quote_spanned!(span=> (#receiver).#method #turbofish(#(#arguments),*))
            }
            Expr::Closure(closure) => self.closure(closure)?,
            Expr::If(conditional) => self.conditional(conditional)?,
            Expr::Match(matched) => self.matched(matched)?,
            Expr::ForLoop(for_loop) => self.for_loop(for_loop)?,
            Expr::While(while_loop) => self.while_loop(while_loop)?,
            Expr::Loop(endless) => self.endless_loop(endless)?,
            Expr::Break(exit) => self.break_exit(exit)?,
            Expr::Continue(exit) => self.continue_exit(exit)?,
            Expr::Return(exit) => self.return_exit(exit)?,
            Expr::Block(block) => {
                let body = self.block(&block.block)?;
                quote_spanned!(span=> { #body })
            }
            Expr::Unsafe(block) => {
                let body = self.block(&block.block)?;
                quote_spanned!(span=> unsafe { #body })
            }
            Expr::Struct(structure) => self.structure(structure)?,
            Expr::Tuple(tuple) => {
                let elements = self.arguments(&tuple.elems)?;
                quote_spanned!(span=> (#(#elements,)*))
            }
            Expr::Array(array) => {
                let elements = self.arguments(&array.elems)?;
                quote_spanned!(span=> [#(#elements),*])
            }
            Expr::Repeat(repeat) => {
                let (value, length) = (self.value(&repeat.expr)?, &repeat.len);
                quote_spanned!(span=> [#value; #length])
            }
            Expr::Range(range) => {
                let start = range.start.as_ref().map(|e| self.value(e)).transpose()?;
                let end = range.end.as_ref().map(|e| self.value(e)).transpose()?;
                let limits = &range.limits;
                quote_spanned!(span=> (#start #limits #end))
            }
            Expr::Let(_) => return Err(Error::new(span, "`let` conditions cannot be tested by a kernel")),
            _ => return Err(Error::new(span, "this expression cannot be used in a kernel")),
        })
    }

    pub(super) fn arguments(&mut self, arguments: &Punctuated<Expr, Token![,]>) -> Result<Vec<TokenStream>> {
        let argument = |argument| Self::expect_plain(argument).and_then(|()| self.value(argument));
        arguments.iter().map(argument).collect()
    }

    fn binary(&mut self, binary: &ExprBinary) -> Result<TokenStream> {
        if let Some(assignment) = self.compound_assignment(binary)? {
            return Ok(assignment);
        }
        let span = binary.span();
        let (left, right) = (self.value(&binary.left)?, self.value(&binary.right)?);
        let compare = |name: &str| {
            let name = Ident::new(name, span);
            quote_spanned!(span=> ::mibri::support::Language::#name(#left, #right))
        };
        Ok(match binary.op {
            BinOp::Eq(_) => compare("eq"),
            BinOp::Ne(_) => compare("ne"),
            BinOp::Lt(_) => compare("lt"),
            BinOp::Le(_) => compare("le"),
            BinOp::Gt(_) => compare("gt"),
            BinOp::Ge(_) => compare("ge"),
            BinOp::And(_) => quote_spanned!(span=> ::mibri::support::Condition::and(#left, || #right)),
            BinOp::Or(_) => quote_spanned!(span=> ::mibri::support::Condition::or(#left, || #right)),
            op => quote_spanned!(span=> (#left #op #right)),
        })
    }

    fn cast(&mut self, cast: &ExprCast) -> Result<TokenStream> {
        let ty = &cast.ty;
        // A literal has the type that it is cast to, as in Rust.
        if let Type::Path(path) = &**ty
            && let Some(name) = path.path.get_ident()
            && let Some(literal) = Self::typed_literal(&cast.expr, &name.to_string())?
        {
            return Ok(literal);
        }
        let inner = self.value(&cast.expr)?;
        Ok(quote_spanned!(cast.span()=> ::mibri::support::Language::cast::<#ty, _>(#inner)))
    }

    fn closure(&mut self, closure: &ExprClosure) -> Result<TokenStream> {
        let (movement, inputs) = (&closure.capture, &closure.inputs);
        let is_variable = |word: &Ident| self.kind(word) == Some(Name::Variable);
        if let Some(movement) = movement
            && Self::mentions(closure.body.to_token_stream(), &is_variable)
        {
            let message = "a closure in a kernel uses the variables themselves, not copies; leave out `move`";
            return Err(Error::new(movement.span(), message));
        }
        let returns = std::mem::replace(&mut self.returns, Return::Closure);
        let body = self.scoped(|this| {
            inputs.iter().for_each(|input| this.declare_pattern(input));
            this.inside(Loop::Closure, |this| this.staged(&closure.body))
        })?;
        self.returns = returns;
        Ok(quote_spanned!(closure.span()=> #movement |#inputs| #body))
    }

    /// `Type { field: value }` makes the kernel's counterpart of the type.
    fn structure(&mut self, structure: &ExprStruct) -> Result<TokenStream> {
        let (span, path) = (structure.span(), &structure.path);
        if path.is_ident("Self") {
            return Err(Error::new(span, "a kernel needs the name of the structure here, not `Self`"));
        }
        let mut fields = TokenStream::new();
        for field in &structure.fields {
            Self::expect_none(&field.attrs)?;
            let value = self.value(&field.expr)?;
            let Member::Named(name) = &field.member else {
                return Err(Error::new(span, "a structure of a kernel has named fields"));
            };
            let mut convert = Structure::converter(name);
            convert.set_span(name.span());
            fields.extend(quote_spanned!(field.span()=> #name: #path::#convert(#value),));
        }
        let rest = structure.rest.as_ref().map(|rest| self.value(rest)).transpose()?.map(|rest| quote!(..#rest));
        // (An expression cannot name the counterpart by the type alone. Names of types are not
        // kept apart from the user's, so this is one that nobody has.)
        let counterpart = Ident::new("__MibriCounterpart", Span::mixed_site());
        Ok(quote_spanned!(span=> {
            type #counterpart = <#path as ::mibri::support::KernelType>::Value;
            #counterpart { #fields #rest }
        }))
    }
}
