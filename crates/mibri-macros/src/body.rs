use proc_macro2::{Ident, Span, TokenStream, TokenTree};
use quote::{ToTokens, quote, quote_spanned};
use std::collections::HashMap;
use syn::spanned::Spanned;
use syn::{Attribute, BinOp, Block, Error, Expr, Lit, Local, Member, Pat, Result, Stmt, Type, UnOp};

/// What a name of the kernel stands for.
#[derive(Clone, Copy, PartialEq)]
enum Name {
    /// A value, or something of the host.
    Value,
    /// A variable: reading it is an operation of its own.
    Variable,
    /// An array, whose name stands for the one array wherever it goes.
    Array,
    /// A parameter `&[T]`, whose elements cannot be written.
    ReadOnly,
}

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

/// What `break` and `continue` leave.
#[derive(Clone, Copy, PartialEq)]
enum Loop {
    Kernel,
    /// Its body is repeated while the kernel is built.
    Unrolled,
    /// The body of a closure, which belongs to no loop.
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

    /// The `cfg`s among the attributes of a statement. Lints mean nothing in
    /// what a kernel becomes; anything else would be lost without a word.
    fn conditions(attributes: &[Attribute]) -> Result<TokenStream> {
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

    fn inside<R>(&mut self, kind: Loop, body: impl FnOnce(&mut Self) -> R) -> R {
        self.loops.push(kind);
        let result = body(self);
        self.loops.pop();
        result
    }

    fn leave(&self, span: Span) -> Result<()> {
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

    fn declare(&mut self, name: String, kind: Name) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, kind);
        }
    }

    fn kind(&self, name: &Ident) -> Option<Name> {
        let name = name.to_string();
        self.scopes.iter().rev().find_map(|scope| scope.get(&name)).copied()
    }

    fn names(&self, expr: &Expr, kind: Name) -> bool {
        match expr {
            Expr::Path(path) => path.path.get_ident().is_some_and(|name| self.kind(name) == Some(kind)),
            Expr::Paren(paren) => self.names(&paren.expr, kind),
            Expr::Group(group) => self.names(&group.expr, kind),
            Expr::Block(block) => matches!(block.block.stmts.last(), Some(Stmt::Expr(e, None)) if self.names(e, kind)),
            _ => false,
        }
    }

    /// Whether `test` holds for a word anywhere in the tokens.
    fn mentions(tokens: TokenStream, test: &dyn Fn(&Ident) -> bool) -> bool {
        tokens.into_iter().any(|token| match token {
            TokenTree::Ident(ident) => test(&ident),
            TokenTree::Group(group) => Self::mentions(group.stream(), test),
            _ => false,
        })
    }

    fn declare_pattern(&mut self, pattern: &Pat) {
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

    const NO_COPIES: &str = "an array cannot be copied in a kernel; borrow it with `&mut`, or copy its elements";

    /// The statements of a block, without braces.
    pub fn block(&mut self, block: &Block) -> Result<TokenStream> {
        self.scopes.push(HashMap::new());
        let mut out = TokenStream::new();
        for (index, statement) in block.stmts.iter().enumerate() {
            let last = index + 1 == block.stmts.len();
            out.extend(self.statement(statement, last)?);
        }
        self.scopes.pop();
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

    fn macro_call(&self, call: &syn::Macro) -> TokenStream {
        if call.path.is_ident("host") {
            let tokens = &call.tokens;
            quote!({ #tokens })
        } else {
            quote!(#call)
        }
    }

    fn local(&mut self, local: &Local) -> Result<TokenStream> {
        let conditions = Self::conditions(&local.attrs)?;
        let name = match &local.pat {
            Pat::Type(typed) => &*typed.pat,
            pattern => pattern,
        };
        if let Pat::Ident(name) = name
            && !conditions.is_empty()
        {
            let kind = if name.mutability.is_some() { Name::Variable } else { Name::Value };
            if self.kind(&name.ident).is_some_and(|before| before != kind) {
                let message = "with `cfg` a name can only be declared again if both or none are `mut`";
                return Err(Error::new(name.span(), message));
            }
        }
        let (pattern, annotation) = match &local.pat {
            Pat::Type(typed) => (&*typed.pat, Some(Types::plain(&typed.ty))),
            pattern => (pattern, None),
        };
        // `[T; N]` of a variable is the type of its initial value.
        let element = match (annotation, &local.init) {
            (Some(Type::Array(array)), Some(init)) if matches!(&*init.expr, Expr::Repeat(_)) => Some(&*array.elem),
            _ => None,
        };
        let mutable = matches!(pattern, Pat::Ident(name) if name.mutability.is_some());
        let host_type = annotation.is_some_and(|ty| !Types::is_kernel(ty)) && !(mutable && element.is_some());
        let Some(init) = &local.init else {
            let (Pat::Ident(name), Some(ty)) = (pattern, annotation) else {
                return Err(Error::new(local.span(), "a variable without a value needs a type: `let x: f32;`"));
            };
            let ident = &name.ident;
            self.declare(ident.to_string(), Name::Variable);
            return Ok(quote!(#conditions let #ident = ::mibri::kernel::Flow::uninitialized::<#ty>();));
        };
        if init.diverge.is_some() {
            return Err(Error::new(local.span(), "`let ... else` cannot be used in a kernel"));
        }
        if self.names(&init.expr, Name::Array) {
            return Err(Error::new(init.expr.span(), Self::NO_COPIES));
        }
        if host_type {
            let value = self.value(&init.expr)?;
            if mutable {
                return Err(Error::new(local.span(), "a value of the host cannot change in a kernel"));
            }
            self.declare_pattern(pattern);
            return Ok(quote!(#conditions let #pattern: #annotation = #value;));
        }
        if mutable && let (Pat::Ident(name), Expr::Repeat(repeat)) = (pattern, &*init.expr) {
            let (mut value, length) = (self.staged(&repeat.expr)?, self.value(&repeat.len)?);
            if let Some(ty) = element {
                value = quote!(::mibri::kernel::IntoValue::<#ty>::into_value(#value));
            }
            let ident = &name.ident;
            self.declare(ident.to_string(), Name::Array);
            return Ok(quote!(#conditions let #ident = ::mibri::kernel::Flow::array(
                #value,
                ::core::convert::TryInto::<u32>::try_into(#length).expect("an array of less than 2^32 elements"),
            );));
        }
        let mut value = self.staged(&init.expr)?;
        if let Some(ty) = annotation {
            value = quote_spanned!(init.expr.span()=> ::mibri::kernel::IntoValue::<#ty>::into_value(#value));
        }
        match pattern {
            Pat::Ident(name) if name.mutability.is_some() => {
                let ident = &name.ident;
                self.declare(ident.to_string(), Name::Variable);
                Ok(quote!(#conditions let #ident = ::mibri::kernel::Flow::variable(#value);))
            }
            Pat::Tuple(tuple) => {
                let mut variables = TokenStream::new();
                let mut elements = Vec::new();
                for element in &tuple.elems {
                    match element {
                        Pat::Ident(name) if name.mutability.is_some() => {
                            let ident = &name.ident;
                            self.declare(ident.to_string(), Name::Variable);
                            elements.push(quote!(#ident));
                            variables.extend(quote!(#conditions let #ident = ::mibri::kernel::Flow::variable(#ident);));
                        }
                        element => {
                            self.declare_pattern(element);
                            elements.push(quote!(#element));
                        }
                    }
                }
                Ok(quote!(#conditions let (#(#elements,)*) = #value; #variables))
            }
            pattern => {
                self.declare_pattern(pattern);
                Ok(quote!(#conditions let #pattern = #value;))
            }
        }
    }

    /// An expression whose result is kept: a literal becomes a value of the
    /// kernel whose type follows from its use.
    pub fn staged(&mut self, expr: &Expr) -> Result<TokenStream> {
        match expr {
            Expr::Lit(literal) => Ok(Self::literal(&literal.lit, false).unwrap_or_else(|| quote!(#expr))),
            Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) => {
                if let Expr::Lit(literal) = &*unary.expr
                    && let Some(tokens) = Self::literal(&literal.lit, true)
                {
                    return Ok(tokens);
                }
                self.value(expr)
            }
            Expr::Paren(paren) => self.staged(&paren.expr),
            Expr::Group(group) => self.staged(&group.expr),
            Expr::Tuple(tuple) => {
                let element = |e| Self::expect_plain(e).and_then(|()| self.staged(e));
                let elements = tuple.elems.iter().map(element).collect::<Result<Vec<_>>>()?;
                Ok(quote!((#(#elements,)*)))
            }
            _ => self.value(expr),
        }
    }

    fn literal(literal: &Lit, negative: bool) -> Option<TokenStream> {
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

    /// An integer literal without a type, as one of the type `ty`, whose largest number is
    /// `most`.
    fn typed_literal(expr: &Expr, ty: &str, most: u64) -> Result<Option<TokenStream>> {
        match expr {
            Expr::Lit(syn::ExprLit { lit: Lit::Int(int), .. }) if int.suffix().is_empty() => {
                // (Rust's own lint says nothing about code that a macro wrote.)
                if !int.base10_parse::<u64>().is_ok_and(|number| number <= most) {
                    return Err(Error::new(int.span(), format!("literal out of range for `{ty}`")));
                }
                let span = Span::mixed_site().located_at(int.span());
                let typed = syn::LitInt::new(&format!("{int}{ty}"), span);
                Ok(Some(quote!(#typed)))
            }
            Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) && ty.starts_with('i') => {
                // (There is one more negative number.)
                Ok(Self::typed_literal(&unary.expr, ty, most + 1)?.map(|literal| quote!((-#literal))))
            }
            Expr::Paren(paren) => Self::typed_literal(&paren.expr, ty, most),
            Expr::Group(group) => Self::typed_literal(&group.expr, ty, most),
            _ => Ok(None),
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

    /// An expression that may name an array, which is not copied here.
    fn borrowed(&mut self, expr: &Expr) -> Result<TokenStream> {
        if self.names(expr, Name::Array) { Ok(quote!(#expr)) } else { self.value(expr) }
    }

    /// Refuses `cfg` and other attributes where they would be left out without a
    /// word.
    fn expect_plain(expr: &Expr) -> Result<()> {
        match Self::attributes(expr).first() {
            Some(attribute) => Err(Error::new(attribute.span(), "attributes cannot be used here in a kernel")),
            None => Ok(()),
        }
    }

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
                self.scopes.push(HashMap::new());
                closure.inputs.iter().for_each(|input| self.declare_pattern(input));
                let returns = std::mem::replace(&mut self.returns, Return::Closure);
                let body = self.inside(Loop::Closure, |this| this.staged(&closure.body))?;
                self.returns = returns;
                self.scopes.pop();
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

    fn arguments(&mut self, arguments: &syn::punctuated::Punctuated<Expr, syn::Token![,]>) -> Result<Vec<TokenStream>> {
        let argument = |argument| Self::expect_plain(argument).and_then(|()| self.value(argument));
        arguments.iter().map(argument).collect()
    }

    fn no_label(label: &Option<syn::Label>) -> Result<()> {
        match label {
            Some(label) => Err(Error::new(label.span(), "loops of a kernel cannot have labels")),
            None => Ok(()),
        }
    }

    fn no_target(has_target: bool, span: Span) -> Result<()> {
        if has_target {
            return Err(Error::new(span, "loops of a kernel can only be left one at a time and without a value"));
        }
        Ok(())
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

    fn conditional(&mut self, conditional: &syn::ExprIf) -> Result<TokenStream> {
        let span = conditional.span();
        if Self::has_let(&conditional.cond) {
            self.scopes.push(HashMap::new());
            let cond = self.lets(&conditional.cond);
            let then = self.block(&conditional.then_branch)?;
            self.scopes.pop();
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

    /// A `match` on integer literals becomes a chain of `if`s; any other one
    /// is decided while the kernel is built.
    fn matched(&mut self, matched: &syn::ExprMatch) -> Result<TokenStream> {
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
                self.scopes.push(HashMap::new());
                self.declare_pattern(&arm.pat);
                let pattern = &arm.pat;
                let body = self.staged(&arm.body)?;
                self.scopes.pop();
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

    fn for_loop(&mut self, for_loop: &syn::ExprForLoop) -> Result<TokenStream> {
        let span = for_loop.span();
        Self::no_label(&for_loop.label)?;
        let unroll = for_loop.attrs.iter().find(|a| a.path().is_ident("unroll"));
        // (All rounds are written out: there is no factor.)
        unroll.map(|attribute| attribute.meta.require_path_only()).transpose()?;
        let unroll = unroll.is_some();
        let source = if unroll { self.value(&for_loop.expr)? } else { self.range(&for_loop.expr)? };
        self.scopes.push(HashMap::new());
        self.declare_pattern(&for_loop.pat);
        let kind = if unroll { Loop::Unrolled } else { Loop::Kernel };
        let body = self.inside(kind, |this| this.block(&for_loop.body))?;
        self.scopes.pop();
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

    fn exit(&mut self, exit: &syn::ExprReturn) -> Result<TokenStream> {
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
}

/// Whether a field name selects components of a vector.
#[derive(PartialEq)]
pub enum Swizzle {
    None,
    /// Consecutive components, which can be assigned to.
    Place,
    Value,
}

impl Swizzle {
    /// The methods of `Vector` that choose components, besides consecutive
    /// ones. Other combinations of these letters are ordinary names.
    const VALUES: [&str; 24] = [
        "xz", "xw", "yw", "yx", "xx", "yy", "zx", "zy", "wz", "xzy", "yxz", "yzx", "zxy", "zyx", "xxx", "yyy", "zzz",
        "www", "xyzw", "wzyx", "zwxy", "bgr", "rgba", "bgra",
    ];

    pub fn of(name: &syn::Ident) -> Self {
        let name = name.to_string();
        if ["xyzw", "rgba"].iter().any(|all| name.len() < 4 && !name.is_empty() && all.contains(&name)) {
            Self::Place
        } else if Self::VALUES.contains(&&*name) {
            Self::Value
        } else {
            Self::None
        }
    }
}

/// The types of parameters and results.
pub struct Types;

impl Types {
    /// A type without what does not change it: parentheses, and the marks that
    /// `macro_rules!` leaves around a `$type:ty`.
    pub fn plain(ty: &Type) -> &Type {
        match ty {
            Type::Paren(paren) => Self::plain(&paren.elem),
            Type::Group(group) => Self::plain(&group.elem),
            ty => ty,
        }
    }

    /// Whether an annotation is about a value of the kernel.
    fn is_kernel(ty: &Type) -> bool {
        match Self::plain(ty) {
            Type::Path(path) => !path
                .path
                .segments
                .last()
                .is_some_and(|s| ["usize", "isize", "String", "Vec", "Option"].iter().any(|n| s.ident == n)),
            _ => false,
        }
    }

    /// What a value of the type is inside a kernel.
    pub fn value(ty: &Type) -> TokenStream {
        match Self::plain(ty) {
            Type::Tuple(tuple) => {
                let elements = tuple.elems.iter().map(Self::value);
                quote!((#(#elements,)*))
            }
            ty => quote!(<#ty as ::mibri::kernel::KernelType>::Value),
        }
    }
}
