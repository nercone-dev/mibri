//! Functions and structures: what `#[kernel]`, `#[function]` and
//! `#[derive(KernelType)]` stand on.

use crate::body::{Kind, Translator};
use crate::tokens::{Code, Cursor, Error, Result};
use proc_macro::{Delimiter, Group, Ident, Span, TokenStream, TokenTree};

/// What a parameter takes.
enum Takes {
    /// A value of this type.
    Value(TokenStream),
    /// `&[T]` or `&mut [T]`: a buffer of this element.
    Buffer { element: TokenStream, writable: bool },
    /// `&T` or `&mut T`.
    Reference { to: TokenStream, mutable: bool },
}

struct Parameter {
    name: Ident,
    mutable: bool,
    /// Whether it has `#[constant]`: a value of the host, which is compiled into
    /// the kernel.
    constant: bool,
    /// The type as it was written.
    kind: TokenStream,
    takes: Takes,
}

/// A function as the macros see it.
pub struct Function {
    attributes: TokenStream,
    visibility: TokenStream,
    name: Ident,
    /// What stands between `<` and `>`.
    generics: TokenStream,
    parameters: Vec<Parameter>,
    output: Option<TokenStream>,
    where_clause: TokenStream,
    body: Group,
}

impl Function {
    const USES: &'static str = "#[allow(unused_imports)] use ::mibri::support::{Element as _, SetElement as _};";
    /// Lints that what is written here would set off. (`unused_mut`: elements of an
    /// array are set through a handle.)
    const ALLOWS: &'static str = "#[allow(unused_mut, unused_parens, unused_braces, unreachable_code, clippy::let_unit_value, \
        clippy::unit_arg, clippy::needless_return, clippy::redundant_closure_call, clippy::useless_conversion, \
        clippy::blocks_in_conditions, clippy::double_parens, clippy::needless_borrows_for_generic_args)]";

    pub fn parse(item: TokenStream) -> Result<Self> {
        let mut cursor = Cursor::new(item, Span::call_site());
        let start = cursor.at;
        while cursor.eat("#") {
            cursor.expect_group(Delimiter::Bracket, "an attribute")?;
        }
        let attributes = cursor.since(start);
        let start = cursor.at;
        if cursor.eat_ident("pub") && cursor.group(Delimiter::Parenthesis).is_some() {
            cursor.at += 1;
        }
        let visibility = cursor.since(start);
        if !cursor.eat_ident("fn") {
            return cursor.error("expected a plain function: `fn name(...)`");
        }
        let Some(TokenTree::Ident(name)) = cursor.next() else {
            return cursor.error("expected the name of the function");
        };

        let mut generics = TokenStream::new();
        if cursor.is_operator("<") {
            let start = cursor.at + 1;
            cursor.skip_generics()?;
            // (Lifetimes come first.)
            if matches!(&cursor.tokens[start], TokenTree::Punct(punct) if punct.as_char() == '\'') {
                return Err(Error::new(cursor.tokens[start].span(), "kernels and their functions take no lifetimes"));
            }
            generics = cursor.tokens[start..cursor.at - 1].iter().cloned().collect();
        }

        let parameters = cursor.expect_group(Delimiter::Parenthesis, "the parameters")?;
        let parameters = Self::parameters(&parameters)?;
        let output = match cursor.eat("->") {
            true => Some(cursor.take_type()?),
            false => None,
        };
        let start = cursor.at;
        while cursor.group(Delimiter::Brace).is_none() {
            if cursor.next().is_none() {
                return cursor.error("expected the body of the function");
            }
        }
        let where_clause = cursor.since(start);
        let body = cursor.expect_group(Delimiter::Brace, "the body of the function")?;
        Ok(Self { attributes, visibility, name, generics, parameters, output, where_clause, body })
    }

    fn parameters(group: &Group) -> Result<Vec<Parameter>> {
        let mut cursor = Cursor::inside(group);
        let mut parameters = Vec::new();
        while !cursor.done() {
            let mut constant = false;
            while cursor.eat("#") {
                let attribute = cursor.expect_group(Delimiter::Bracket, "an attribute")?;
                if attribute.stream().to_string() != "constant" {
                    return Err(Error::new(attribute.span(), "parameters have one attribute: `#[constant]`"));
                }
                constant = true;
            }
            let mutable = cursor.eat_ident("mut");
            let Some(TokenTree::Ident(name)) = cursor.next() else {
                return cursor.error("expected the name of a parameter");
            };
            if name.to_string() == "self" {
                return Err(Error::new(name.span(), "kernels and their functions are no methods"));
            }
            if !cursor.eat(":") {
                return cursor.error("expected `:`");
            }
            let start = cursor.at;
            let mut depth = 0usize;
            while !cursor.done() && !(depth == 0 && cursor.is_operator(",")) {
                match cursor.operator().as_deref() {
                    Some("<") => depth += 1,
                    // (The first of two that close: the second one is met alone.)
                    Some(">" | ">>") => depth = depth.saturating_sub(1),
                    Some("->") => cursor.at += 1,
                    _ => {}
                }
                cursor.at += 1;
            }
            let takes = Self::takes(&cursor.tokens[start..cursor.at]);
            let kind = cursor.since(start);
            cursor.eat(",");
            parameters.push(Parameter { name, mutable, constant, kind, takes });
        }
        Ok(parameters)
    }

    fn takes(tokens: &[TokenTree]) -> Takes {
        let stream = |tokens: &[TokenTree]| tokens.iter().cloned().collect::<TokenStream>();
        let reference = matches!(tokens.first(), Some(TokenTree::Punct(punct)) if punct.as_char() == '&');
        if !reference {
            return Takes::Value(stream(tokens));
        }
        let mutable = matches!(tokens.get(1), Some(TokenTree::Ident(ident)) if ident.to_string() == "mut");
        let rest = &tokens[1 + mutable as usize..];
        match rest {
            [TokenTree::Group(group)] if group.delimiter() == Delimiter::Bracket => {
                Takes::Buffer { element: group.stream(), writable: mutable }
            }
            _ => Takes::Reference { to: stream(rest), mutable },
        }
    }

    fn name(parameter: &Parameter) -> TokenStream {
        TokenTree::Ident(parameter.name.clone()).into()
    }

    /// `<T, const N: usize>`, or nothing.
    fn generic_parameters(&self) -> TokenStream {
        match self.generics.is_empty() {
            true => TokenStream::new(),
            false => Code::with("<$0>", &[&self.generics]),
        }
    }

    /// `#[kernel]`: a function that gives the kernel with its arguments.
    pub fn kernel(self) -> Result<TokenStream> {
        if self.output.is_some() {
            return Err(Error::new(self.name.span(), "a kernel gives nothing; it writes to buffers"));
        }
        let mut translator = Translator::new(Kind::Kernel);
        let (mut parameters, mut arguments, mut declarations) = (Vec::new(), TokenStream::new(), TokenStream::new());
        for parameter in &self.parameters {
            let name = Self::name(parameter);
            let variable = if parameter.mutable { Code::with("mut $0", &[&name]) } else { name.clone() };
            let support = Code::of("::mibri::support::Support");
            match &parameter.takes {
                _ if parameter.constant && parameter.mutable => {
                    return Err(Error::new(
                        parameter.name.span(),
                        "a constant is a value of the host, and stays what it is",
                    ));
                }
                _ if parameter.constant => {
                    parameters.push(Code::with("$0: $1", &[&name, &parameter.kind]));
                    arguments.extend(Code::with(".constant(&$0)", &[&name]));
                }
                Takes::Value(value) => {
                    parameters.push(Code::with("$0: $1", &[&name, value]));
                    arguments.extend(Code::with(".value($0)", &[&name]));
                    declarations.extend(Code::with("let $0 = $1::value::<$2>();", &[&variable, &support, value]));
                }
                Takes::Buffer { element, writable } => {
                    let (method, view) = if *writable { ("write", "view_mut") } else { ("read", "view") };
                    parameters.push(Code::with("$0: &::mibri::Buffer<$1>", &[&name, element]));
                    arguments.extend(Code::with(&format!(".{method}($0)"), &[&name]));
                    declarations
                        .extend(Code::with(&format!("let $0 = $1::{view}::<$2>();"), &[&variable, &support, element]));
                }
                Takes::Reference { to, mutable } => {
                    // Something else of the device, as an image.
                    let method = if *mutable { "exclusive" } else { "shared" };
                    parameters.push(Code::with("$0: &$1", &[&name, to]));
                    arguments.extend(Code::with(&format!(".{method}($0)"), &[&name]));
                    declarations
                        .extend(Code::with(&format!("let $0 = $1::{method}::<$2>();"), &[&variable, &support, to]));
                }
            }
            translator.bind(parameter.name.to_string(), parameter.mutable && !parameter.constant);
        }
        let body = translator.body(&self.body)?;

        let template = "$0 $1 $2 fn $3 $4 ($5) -> ::mibri::Invocation $6 {
            ::mibri::Invocation::new::<()>() $7 .body(move || {
                $8
                $9
                let () = $10;
            })
        }";
        let parts = [
            &self.attributes,
            &Code::of(Self::ALLOWS),
            &self.visibility,
            &TokenTree::Ident(self.name.clone()).into(),
            &self.generic_parameters(),
            &Code::list(parameters),
            &self.where_clause,
            &arguments,
            &Code::of(Self::USES),
            &declarations,
            &body,
        ];
        Ok(Code::with(template, &parts))
    }

    /// `#[function]`: a function that kernels call, which records its body where it
    /// is called.
    pub fn function(self) -> Result<TokenStream> {
        let mut translator = Translator::new(Kind::Function);
        let (mut parameters, mut declarations) = (Vec::new(), TokenStream::new());
        let kernel = |host: &TokenStream| Code::with("<$0 as ::mibri::kernel::Lift>::Kernel", &[host]);
        for parameter in &self.parameters {
            let name = Self::name(parameter);
            let variable = if parameter.mutable { Code::with("mut $0", &[&name]) } else { name.clone() };
            let mut reference = false;
            match &parameter.takes {
                _ if parameter.constant => parameters.push(Code::with("$0: $1", &[&name, &parameter.kind])),
                Takes::Value(value) => {
                    let value = kernel(value);
                    parameters.push(Code::with("$0: impl ::core::convert::Into<$1>", &[&name, &value]));
                    let template = "let $0: $1 = ::core::convert::Into::into($2);";
                    declarations.extend(Code::with(template, &[&variable, &value, &name]));
                }
                Takes::Buffer { element, writable } => {
                    let view = if *writable { "ViewMut" } else { "View" };
                    parameters.push(Code::with(&format!("$0: ::mibri::kernel::{view}<$1>"), &[&name, element]));
                }
                Takes::Reference { to, mutable } => {
                    let template = if *mutable { "$0: &mut $1" } else { "$0: &$1" };
                    parameters.push(Code::with(template, &[&name, &kernel(to)]));
                    reference = *mutable;
                }
            }
            match reference {
                true => translator.bind_reference(parameter.name.to_string()),
                false => translator.bind(parameter.name.to_string(), parameter.mutable && !parameter.constant),
            }
        }
        let body = translator.body(&self.body)?;
        let (output, result) = match &self.output {
            Some(output) => {
                let output = kernel(output);
                let template = "let mibri_result: $0 = ::core::convert::Into::into($1); mibri_result";
                (Code::with("-> $0", &[&output]), Code::with(template, &[&output, &body]))
            }
            None => (TokenStream::new(), Code::with("let () = $0;", &[&body])),
        };
        let template = "$0 $1 $2 fn $3 $4 ($5) $6 $7 { $8 $9 $10 }";
        let parts = [
            &self.attributes,
            &Code::of(Self::ALLOWS),
            &self.visibility,
            &TokenTree::Ident(self.name.clone()).into(),
            &self.generic_parameters(),
            &Code::list(parameters),
            &output,
            &self.where_clause,
            &Code::of(Self::USES),
            &declarations,
            &result,
        ];
        Ok(Code::with(template, &parts))
    }
}

/// A structure with `#[derive(KernelType)]`.
pub struct Structure {
    name: Ident,
    fields: Vec<(Ident, TokenStream)>,
}

impl Structure {
    pub fn parse(item: TokenStream) -> Result<Self> {
        let mut cursor = Cursor::new(item, Span::call_site());
        let mut laid_out = false;
        while cursor.eat("#") {
            let attribute = cursor.expect_group(Delimiter::Bracket, "an attribute")?;
            let text: String = attribute.stream().to_string().split_whitespace().collect();
            laid_out |= text == "repr(C)";
        }
        if cursor.eat_ident("pub") && cursor.group(Delimiter::Parenthesis).is_some() {
            cursor.at += 1;
        }
        if !cursor.eat_ident("struct") {
            return cursor.error("`KernelType` is derived for structures");
        }
        let Some(TokenTree::Ident(name)) = cursor.next() else {
            return cursor.error("expected the name of the structure");
        };
        if !laid_out {
            let message =
                "a structure for kernels has `#[repr(C)]`: devices have to find its fields where the host put them";
            return Err(Error::new(name.span(), message));
        }
        if cursor.is_operator("<") {
            return cursor.error("structures for kernels have no generic parameters");
        }
        let body = cursor.expect_group(Delimiter::Brace, "fields with names")?;

        let mut cursor = Cursor::inside(&body);
        let mut fields = Vec::new();
        while !cursor.done() {
            while cursor.eat("#") {
                cursor.expect_group(Delimiter::Bracket, "an attribute")?;
            }
            if cursor.eat_ident("pub") && cursor.group(Delimiter::Parenthesis).is_some() {
                cursor.at += 1;
            }
            let Some(TokenTree::Ident(field)) = cursor.next() else {
                return cursor.error("expected the name of a field");
            };
            if !cursor.eat(":") {
                return cursor.error("expected `:`");
            }
            let start = cursor.at;
            let mut depth = 0usize;
            while !cursor.done() && !(depth == 0 && cursor.is_operator(",")) {
                match cursor.operator().as_deref() {
                    Some("<") => depth += 1,
                    // (The first of two that close: the second one is met alone.)
                    Some(">" | ">>") => depth = depth.saturating_sub(1),
                    _ => {}
                }
                cursor.at += 1;
            }
            fields.push((field, cursor.since(start)));
            cursor.eat(",");
        }
        if fields.is_empty() {
            return Err(Error::new(name.span(), "a structure for kernels has at least one field"));
        }
        Ok(Self { name, fields })
    }

    /// The structure that the type is inside of kernels, and what ties the two
    /// together.
    pub fn derive(self) -> TokenStream {
        let name = TokenStream::from(TokenTree::Ident(self.name.clone()));
        let value = Code::ident(&format!("{}Value", self.name));
        let kernel_type = Code::of("::mibri::kernel::KernelType");
        let field = |field: &Ident| TokenStream::from(TokenTree::Ident(field.clone()));
        let each = |template: &str| -> TokenStream {
            let fields = self.fields.iter();
            fields
                .flat_map(|(field_name, kind)| Code::with(template, &[&field(field_name), kind, &kernel_type, &name]))
                .collect()
        };
        let template = "const _: () = {
            #[derive(Clone, Copy, Debug)]
            pub struct $1 { $3 }

            impl ::mibri::kernel::Merge for $1 {
                fn each(&mut self, visit: &mut dyn FnMut(&mut ::mibri::ir::Value)) {
                    $4
                }

                fn dead() -> Self {
                    Self { $5 }
                }
            }

            impl ::mibri::kernel::Lift for $1 {
                type Kernel = Self;

                fn lift(self) -> Self {
                    self
                }
            }

            impl ::mibri::support::Join<$1> for $1 {
                fn join(other: $1) -> $1 {
                    other
                }
            }

            impl ::mibri::support::Join<$2> for $1 {
                fn join(other: $2) -> $1 {
                    ::mibri::kernel::Lift::lift(other)
                }
            }

            impl ::mibri::support::Join<$1> for $2 {
                fn join(other: $1) -> $1 {
                    other
                }
            }

            impl ::mibri::support::Join<$2> for $2 {
                fn join(other: $2) -> $1 {
                    ::mibri::kernel::Lift::lift(other)
                }
            }

            impl ::core::convert::From<$2> for $1 {
                fn from(value: $2) -> Self {
                    ::mibri::kernel::Lift::lift(value)
                }
            }

            // SAFETY: the fields are kernel types, which take every pattern of bits,
            // and the assertion below shows that there is nothing between them.
            unsafe impl $9 for $2 {
                type Value = $1;

                fn layout(offset: u32, visit: &mut dyn FnMut(u32, ::mibri::ir::Scalar)) {
                    $6
                }
            }

            assert!(
                ::core::mem::size_of::<$2>() == 0 $7,
                \"a structure for kernels has no padding: order the fields by size, or add fields where the gaps are\"
            );
            assert!(::core::mem::size_of::<$2>() <= u32::MAX as usize);
            $8
        };";
        let parts = [
            &TokenStream::new(),
            &value,
            &name,
            &each("pub $0: <$1 as $2>::Value,"),
            &each("::mibri::kernel::Merge::each(&mut self.$0, visit);"),
            &each("$0: ::mibri::kernel::Merge::dead(),"),
            &each("<$1 as $2>::layout(offset + ::core::mem::offset_of!($3, $0) as u32, visit);"),
            &each("+ ::core::mem::size_of::<$1>()"),
            &each(
                "assert!(::core::mem::align_of::<$3>() >= ::core::mem::align_of::<$1>(), \"a structure for kernels is not packed\");",
            ),
            &kernel_type,
        ];
        Code::with(template, &parts)
    }
}
