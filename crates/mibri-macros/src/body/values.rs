//! Expressions.

use super::control::Loop;
use super::names::Name;
use super::{Return, Translator};
use crate::types::Swizzle;
use proc_macro2::{Ident, Span, TokenStream};
use quote::{ToTokens, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{BinOp, Error, Expr, Lit, Member, Result, Type, UnOp};

impl Translator {
    /// An expression as an operand: literals stay as they are.
    pub fn value(&mut self, expr: &Expr) -> Result<TokenStream> {
        let span = expr.span();
        if matches!(expr, Expr::Path(_)) && self.names(expr, Name::Array) {
            return Err(Error::new(span, Self::NO_COPIES));
        }
        if let Some(place) = self.place(expr)? {
            return Ok(quote_spanned!(span=> ::mibri::kernel::Variable::get(&#place)));
        }
        Ok(match expr {
            Expr::Lit(_) | Expr::Path(_) | Expr::Const(_) => quote!(#expr),
            Expr::Paren(paren) => {
                let inner = self.value(&paren.expr)?;
                quote_spanned!(span=> (#inner))
            }
            Expr::Group(group) => self.value(&group.expr)?,
            Expr::Reference(reference) if reference.mutability.is_some() => match self.place(&reference.expr)? {
                Some(place) => place,
                None => self.borrowed(&reference.expr)?,
            },
            Expr::Reference(reference) => self.borrowed(&reference.expr)?,
            Expr::Binary(binary) => self.binary(binary)?,
            Expr::Unary(unary) => {
                let inner = self.value(&unary.expr)?;
                match unary.op {
                    UnOp::Deref(_) => inner,
                    op => quote_spanned!(span=> (#op #inner)),
                }
            }
            Expr::Assign(assign) => {
                if matches!(&*assign.left, Expr::Infer(_)) {
                    let right = self.value(&assign.right)?;
                    return Ok(quote!(let _ = #right));
                }
                let place = self.assigned(&assign.left)?;
                let right = self.value(&assign.right)?;
                // The right side is computed first, as in Rust.
                let value = Ident::new("value", Span::mixed_site());
                quote_spanned!(span=> { let #value = #right; ::mibri::kernel::Variable::set(&#place, #value) })
            }
            Expr::Cast(cast) => {
                let ty = &cast.ty;
                // The literal has the type that it is cast to, as in Rust.
                let integers = [
                    ("i8", i8::MAX as u64),
                    ("u8", u8::MAX.into()),
                    ("i16", i16::MAX as u64),
                    ("u16", u16::MAX.into()),
                    ("i32", i32::MAX as u64),
                    ("u32", u32::MAX.into()),
                    ("i64", i64::MAX as u64),
                    ("u64", u64::MAX),
                ];
                let is_type = |(name, _): &(&str, u64)| matches!(&**ty, Type::Path(p) if p.path.is_ident(name));
                if let Some((ty, most)) = integers.into_iter().find(is_type)
                    && let Some(literal) = Self::typed_literal(&cast.expr, ty, most)?
                {
                    return Ok(literal);
                }
                let inner = self.value(&cast.expr)?;
                quote_spanned!(span=> ::mibri::kernel::Language::cast::<#ty, _>(#inner))
            }
            Expr::Field(field) => {
                let base = self.value(&field.base)?;
                match &field.member {
                    Member::Named(name) if Swizzle::of(name) != Swizzle::None => quote_spanned!(span=> (#base).#name()),
                    member => quote_spanned!(span=> (#base).#member),
                }
            }
            Expr::Call(call) => {
                let function = &call.func;
                let arguments = self.arguments(&call.args)?;
                quote_spanned!(span=> #function(#(#arguments),*))
            }
            Expr::MethodCall(call) => {
                let (method, turbofish) = (&call.method, &call.turbofish);
                let atomic = method.to_string().starts_with("atomic_");
                let place = if atomic { self.place(&call.receiver)? } else { None };
                let receiver = match place {
                    Some(place) => place,
                    None => self.borrowed(&call.receiver)?,
                };
                let arguments = self.arguments(&call.args)?;
                quote_spanned!(span=> (#receiver).#method #turbofish(#(#arguments),*))
            }
            Expr::If(conditional) => self.conditional(conditional)?,
            Expr::Match(matched) => self.matched(matched)?,
            Expr::ForLoop(for_loop) => self.for_loop(for_loop)?,
            Expr::While(while_loop) => {
                Self::no_label(&while_loop.label)?;
                let condition = self.inside(Loop::Closure, |this| this.value(&while_loop.cond))?;
                let body = self.inside(Loop::Kernel, |this| this.block(&while_loop.body))?;
                quote_spanned!(span=> ::mibri::kernel::Flow::while_loop(|| #condition, || { #body }))
            }
            Expr::Loop(endless) => {
                Self::no_label(&endless.label)?;
                let body = self.inside(Loop::Kernel, |this| this.block(&endless.body))?;
                quote_spanned!(span=> ::mibri::kernel::Flow::while_loop(|| true, || { #body }))
            }
            Expr::Break(exit) => {
                Self::no_target(exit.label.is_some() || exit.expr.is_some(), span)?;
                self.leave(span)?;
                quote_spanned!(span=> ::mibri::kernel::Flow::break_loop())
            }
            Expr::Continue(exit) => {
                Self::no_target(exit.label.is_some(), span)?;
                self.leave(span)?;
                quote_spanned!(span=> ::mibri::kernel::Flow::continue_loop())
            }
            Expr::Return(exit) => self.exit(exit)?,
            Expr::Block(block) => {
                let body = self.block(&block.block)?;
                quote_spanned!(span=> { #body })
            }
            Expr::Unsafe(block) => {
                let body = self.block(&block.block)?;
                quote_spanned!(span=> unsafe { #body })
            }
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
            Expr::Struct(structure) => self.structure(structure)?,
            Expr::Closure(closure) => {
                let copies = |word: &Ident| self.kind(word) == Some(Name::Variable);
                if let Some(movement) = &closure.capture
                    && Self::mentions(closure.body.to_token_stream(), &copies)
                {
                    let message = "a closure in a kernel uses the variables themselves, not copies; leave out `move`";
                    return Err(Error::new(movement.span(), message));
                }
                self.open_scope();
                closure.inputs.iter().for_each(|input| self.declare_pattern(input));
                let returns = std::mem::replace(&mut self.returns, Return::Closure);
                let body = self.inside(Loop::Closure, |this| this.staged(&closure.body))?;
                self.returns = returns;
                self.close_scope();
                let (movement, inputs) = (&closure.capture, &closure.inputs);
                quote_spanned!(span=> #movement |#inputs| #body)
            }
            Expr::Range(range) => {
                let start = range.start.as_ref().map(|e| self.value(e)).transpose()?;
                let end = range.end.as_ref().map(|e| self.value(e)).transpose()?;
                let limits = &range.limits;
                quote_spanned!(span=> (#start #limits #end))
            }
            Expr::Macro(call) => self.macro_call(&call.mac),
            Expr::Let(_) => return Err(Error::new(span, "`let` conditions cannot be tested by a kernel")),
            _ => return Err(Error::new(span, "this expression cannot be used in a kernel")),
        })
    }

    pub(super) fn arguments(
        &mut self,
        arguments: &syn::punctuated::Punctuated<Expr, syn::Token![,]>,
    ) -> Result<Vec<TokenStream>> {
        let argument = |argument| Self::expect_plain(argument).and_then(|()| self.value(argument));
        arguments.iter().map(argument).collect()
    }

    pub(super) fn literal(literal: &Lit, negative: bool) -> Option<TokenStream> {
        let sign = negative.then(|| quote!(-));
        let span = literal.span();
        match literal {
            Lit::Int(int) if int.suffix().is_empty() => {
                Some(quote_spanned!(span=> ::mibri::kernel::Language::integer(#sign #int)))
            }
            Lit::Float(float) if float.suffix().is_empty() => {
                let digits = float.base10_digits();
                if let (Ok(double), Ok(single)) = (digits.parse::<f64>(), digits.parse::<f32>())
                    && double as f32 != single
                {
                    return Some(
                        quote_spanned!(span=> ::mibri::kernel::Language::decimal(#sign #float, #sign #single)),
                    );
                }
                Some(quote_spanned!(span=> ::mibri::kernel::Language::float(#sign #float)))
            }
            // Sizes only exist on the host.
            Lit::Int(int) if matches!(int.suffix(), "usize" | "isize" | "u128" | "i128") => None,
            Lit::Int(_) | Lit::Float(_) | Lit::Bool(_) => {
                Some(quote_spanned!(span=> ::mibri::kernel::KernelType::constant(#sign #literal)))
            }
            _ => None,
        }
    }

    /// The place an expression names, if it names one.
    fn place(&mut self, expr: &Expr) -> Result<Option<TokenStream>> {
        Ok(match expr {
            Expr::Path(_) if self.names(expr, Name::Variable) => Some(quote!(#expr)),
            Expr::Index(index) => {
                let base = match self.place(&index.expr)? {
                    Some(place) => place,
                    None => self.borrowed(&index.expr)?,
                };
                let at = match Self::typed_literal(&index.index, "u32", u32::MAX.into())? {
                    Some(literal) => literal,
                    None => self.value(&index.index)?,
                };
                Some(quote_spanned!(expr.span()=> (#base).at(#at)))
            }
            Expr::Field(field) => {
                let Member::Named(name) = &field.member else { return Ok(None) };
                let swizzle = Swizzle::of(name);
                if swizzle == Swizzle::Value {
                    return Ok(None);
                }
                self.place(&field.base)?.map(|base| match swizzle {
                    Swizzle::None => quote_spanned!(expr.span()=> (#base).#name),
                    _ => quote_spanned!(expr.span()=> (#base).#name()),
                })
            }
            Expr::Paren(paren) => self.place(&paren.expr)?,
            Expr::Group(group) => self.place(&group.expr)?,
            Expr::Unary(unary) if matches!(unary.op, UnOp::Deref(_)) => self.place(&unary.expr)?,
            _ => None,
        })
    }

    /// An expression that may name an array, which is not copied here.
    fn borrowed(&mut self, expr: &Expr) -> Result<TokenStream> {
        if self.names(expr, Name::Array) { Ok(quote!(#expr)) } else { self.value(expr) }
    }

    /// Refuses `cfg` and other attributes where they would be left out without a
    /// word.
    pub(super) fn expect_plain(expr: &Expr) -> Result<()> {
        match Self::attributes(expr).first() {
            Some(attribute) => Err(Error::new(attribute.span(), "attributes cannot be used here in a kernel")),
            None => Ok(()),
        }
    }

    /// The name that a place is a part of.
    fn owner(expr: &Expr) -> Option<&Ident> {
        match expr {
            Expr::Path(path) => path.path.get_ident(),
            Expr::Index(index) => Self::owner(&index.expr),
            Expr::Field(field) => Self::owner(&field.base),
            Expr::Paren(paren) => Self::owner(&paren.expr),
            Expr::Group(group) => Self::owner(&group.expr),
            _ => None,
        }
    }

    fn assigned(&mut self, expr: &Expr) -> Result<TokenStream> {
        if let Some(name) = Self::owner(expr).filter(|name| self.kind(name) == Some(Name::ReadOnly)) {
            let message = format!("`{name}` is a `&[T]`, which can only be read; take it as `&mut [T]`");
            return Err(Error::new(expr.span(), message));
        }
        self.place(expr)?.ok_or_else(|| {
            Error::new(expr.span(), "only `let mut` variables, elements and their fields can be assigned to")
        })
    }

    fn binary(&mut self, binary: &syn::ExprBinary) -> Result<TokenStream> {
        let span = binary.span();
        let compound = match binary.op {
            BinOp::AddAssign(_) => Some(quote!(+)),
            BinOp::SubAssign(_) => Some(quote!(-)),
            BinOp::MulAssign(_) => Some(quote!(*)),
            BinOp::DivAssign(_) => Some(quote!(/)),
            BinOp::RemAssign(_) => Some(quote!(%)),
            BinOp::BitAndAssign(_) => Some(quote!(&)),
            BinOp::BitOrAssign(_) => Some(quote!(|)),
            BinOp::BitXorAssign(_) => Some(quote!(^)),
            BinOp::ShlAssign(_) => Some(quote!(<<)),
            BinOp::ShrAssign(_) => Some(quote!(>>)),
            _ => None,
        };
        if let Some(op) = compound {
            let place = self.assigned(&binary.left)?;
            let right = self.value(&binary.right)?;
            let [target, value] = ["target", "value"].map(|name| Ident::new(name, Span::mixed_site()));
            return Ok(quote_spanned!(span=> {
                let #value = #right;
                let #target = #place;
                ::mibri::kernel::Variable::set(&#target, ::mibri::kernel::Variable::get(&#target) #op #value)
            }));
        }
        let left = self.value(&binary.left)?;
        let right = self.value(&binary.right)?;
        let compare = |name: &str| {
            let name = syn::Ident::new(name, span);
            quote_spanned!(span=> ::mibri::kernel::Language::#name(#left, #right))
        };
        Ok(match binary.op {
            BinOp::Eq(_) => compare("eq"),
            BinOp::Ne(_) => compare("ne"),
            BinOp::Lt(_) => compare("lt"),
            BinOp::Le(_) => compare("le"),
            BinOp::Gt(_) => compare("gt"),
            BinOp::Ge(_) => compare("ge"),
            BinOp::And(_) => quote_spanned!(span=> ::mibri::kernel::Condition::and(#left, || #right)),
            BinOp::Or(_) => quote_spanned!(span=> ::mibri::kernel::Condition::or(#left, || #right)),
            op => quote_spanned!(span=> (#left #op #right)),
        })
    }

    /// `Type { field: value }` makes the kernel's counterpart of the type.
    fn structure(&mut self, structure: &syn::ExprStruct) -> Result<TokenStream> {
        let span = structure.span();
        let path = &structure.path;
        if path.is_ident("Self") {
            return Err(Error::new(span, "a kernel needs the name of the structure here, not `Self`"));
        }
        let mut fields = TokenStream::new();
        for field in &structure.fields {
            if let Some(attribute) = field.attrs.first() {
                return Err(Error::new(attribute.span(), "attributes cannot be used here in a kernel"));
            }
            let (member, value) = (&field.member, self.value(&field.expr)?);
            let Member::Named(name) = member else {
                return Err(Error::new(span, "a structure of a kernel has named fields"));
            };
            let convert = quote::format_ident!("__value_{}", name);
            fields.extend(quote_spanned!(field.span()=> #name: #path::#convert(#value),));
        }
        let rest = structure.rest.as_ref().map(|rest| self.value(rest)).transpose()?.map(|rest| quote!(..#rest));
        // (An expression cannot name the counterpart by the type alone. Names of types are not
        // kept apart from the user's, so this is one that nobody has.)
        let counterpart = Ident::new("__MibriCounterpart", Span::mixed_site());
        Ok(quote_spanned!(span=> {
            type #counterpart = <#path as ::mibri::kernel::KernelType>::Value;
            #counterpart { #fields #rest }
        }))
    }

    pub(super) fn macro_call(&self, call: &syn::Macro) -> TokenStream {
        if call.path.is_ident("host") {
            let tokens = &call.tokens;
            quote!({ #tokens })
        } else {
            quote!(#call)
        }
    }
}
