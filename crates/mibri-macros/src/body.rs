//! The translation of bodies: what a function does becomes calls that record it.
//!
//! Most of Rust stays as it is, since values of kernels overload its operators.
//! What cannot be overloaded is rewritten:
//!
//! | Source | Becomes |
//! |---|---|
//! | `let mut x = v` | A value of the kernel: `Support::lift(v)` |
//! | `if`, `match` on literals | `Support::branch`, which records both blocks and merges the variables |
//! | `while`, `loop`, `for` over a range | `Support::repeat` and `Support::count` |
//! | `==`, `<`, `&&`, `as` | `Support::eq`, `Support::lt`, `Support::and`, `Support::cast` |
//! | `a[i]`, `a[i] = v` | `a.element(i)`, `a.set_element(i, v)` |
//! | `S { f: v }` | The structure of the kernel that belongs to `S` |

use crate::tokens::{Code, Cursor, Error, Result};
use proc_macro::{Delimiter, Group, Span, TokenStream, TokenTree};
use std::collections::HashSet;

const SUPPORT: &str = "::mibri::support::Support";

/// What is being translated.
#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Kernel,
    Function,
}

/// A name that a `let`, a parameter or a pattern introduced.
struct Binding {
    name: String,
    /// Whether the kernel can change what the name stands for: a `let mut`, or a
    /// `&mut` to one.
    mutable: bool,
    /// Whether the name is a reference to the variable.
    reference: bool,
    /// Tells this binding from others of the same name.
    number: usize,
}

/// A variable of the kernel that is in scope: its name, the number of its binding,
/// and whether the name is a reference to it.
type Variable = (String, usize, bool);

/// What stands around the code that is being translated.
enum Context {
    /// A loop of the kernel, with the name of its handle and the variables that it
    /// carries.
    Loop {
        handle: String,
        variables: Vec<Variable>,
    },
    /// A loop that runs while the kernel is recorded.
    Unrolled,
    /// An `if` of the kernel, with the name of its handle.
    If(String),
    Closure,
}

/// Where an expression stands.
#[derive(Clone, Copy, Default)]
struct Mode {
    /// Before a block, as the condition of an `if`: a `{` ends the expression.
    restricted: bool,
    /// At the start of a statement: an expression that ends with a block is
    /// complete there.
    statement: bool,
}

impl Mode {
    const STATEMENT: Self = Self { restricted: false, statement: true };
    const RESTRICTED: Self = Self { restricted: true, statement: false };

    fn inner(self) -> Self {
        Self { statement: false, ..self }
    }
}

/// How an expression can be assigned to.
enum Place {
    /// Not at all, or as Rust does it.
    Plain,
    /// An element of a container, and the fields that follow it (`.a.b`).
    Element { container: TokenStream, index: TokenStream, fields: TokenStream },
}

/// An expression that was translated.
struct Node {
    tokens: TokenStream,
    place: Place,
    /// Whether it leaves the block instead of giving a value.
    diverges: bool,
    /// Whether it ends with a block, and needs no semicolon as a statement.
    block_like: bool,
    /// The two ends, if it is a range `a..b`.
    range: Option<(TokenStream, TokenStream)>,
}

impl Node {
    fn value(tokens: TokenStream) -> Self {
        Self { tokens, place: Place::Plain, diverges: false, block_like: false, range: None }
    }

    fn block(tokens: TokenStream, diverges: bool) -> Self {
        Self { diverges, block_like: true, ..Self::value(tokens) }
    }
}

/// Turns the body of a kernel or function into code that records it.
pub struct Translator {
    kind: Kind,
    /// The names in scope, the innermost scope last.
    scopes: Vec<Vec<Binding>>,
    contexts: Vec<Context>,
    /// Counts the handles and the bindings, so that each has a number of its own.
    numbers: usize,
    /// Whether the statement that is being translated has `#[unroll]`.
    unroll: bool,
}

impl Translator {
    pub fn new(kind: Kind) -> Self {
        Self { kind, scopes: vec![Vec::new()], contexts: Vec::new(), numbers: 0, unroll: false }
    }

    fn number(&mut self) -> usize {
        self.numbers += 1;
        self.numbers
    }

    /// Adds a name to the innermost scope.
    pub fn bind(&mut self, name: String, mutable: bool) {
        self.bind_as(name, mutable, false);
    }

    /// Adds a name that is a `&mut` to a value of the kernel.
    pub fn bind_reference(&mut self, name: String) {
        self.bind_as(name, true, true);
    }

    fn bind_as(&mut self, name: String, mutable: bool, reference: bool) {
        let number = self.number();
        let scope = self.scopes.last_mut().expect("there is always a scope");
        scope.push(Binding { name, mutable, reference, number });
    }

    /// The body of the function, as a block.
    pub fn body(&mut self, body: &Group) -> Result<TokenStream> {
        Ok(self.block(body)?.0)
    }

    /// The binding that a name stands for here.
    fn resolve(&self, name: &str) -> Option<&Binding> {
        self.scopes.iter().rev().find_map(|scope| scope.iter().rev().find(|binding| binding.name == name))
    }

    /// The variables of the kernel that can be named here.
    ///
    /// Every construct carries all of them, not only those that it names: one
    /// that is changed through a reference or a closure is then refused by the
    /// compiler (it is borrowed twice), instead of silently keeping the value of
    /// the block that was recorded last.
    fn variables(&self) -> Vec<Variable> {
        let mut seen = HashSet::new();
        let bindings = self.scopes.iter().rev().flat_map(|scope| scope.iter().rev());
        let innermost = bindings.filter(|binding| seen.insert(binding.name.as_str()));
        let mut variables: Vec<_> = innermost
            .filter(|binding| binding.mutable)
            .map(|binding| (binding.name.clone(), binding.number, binding.reference))
            .collect();
        variables.sort_by_key(|variable| variable.1);
        variables
    }

    /// `&mut [&mut a, &mut *b]`.
    fn list(variables: &[Variable]) -> TokenStream {
        let items = variables.iter().map(|(name, _, reference)| {
            Code::with(if *reference { "&mut *$0" } else { "&mut $0" }, &[&Code::ident(name)])
        });
        Code::with("&mut [$0]", &[&Code::list(items)])
    }

    /// The names that a pattern binds, and whether each is mutable.
    fn bindings(pattern: &[TokenTree], in_braces: bool, out: &mut Vec<(String, bool)>) {
        let mut mutable = false;
        for (at, tree) in pattern.iter().enumerate() {
            let next_is = |character: char| matches!(pattern.get(at + 1), Some(TokenTree::Punct(punct)) if punct.as_char() == character);
            match tree {
                TokenTree::Group(group) => {
                    let inner: Vec<_> = group.stream().into_iter().collect();
                    Self::bindings(&inner, group.delimiter() == Delimiter::Brace, out);
                }
                TokenTree::Ident(ident) => {
                    let name = ident.to_string();
                    let path = next_is(':') && !in_braces || matches!(pattern.get(at + 1), Some(TokenTree::Group(_)));
                    let after_path =
                        at > 0 && matches!(&pattern[at - 1], TokenTree::Punct(punct) if punct.as_char() == ':');
                    let field = in_braces && next_is(':');
                    if name == "mut" {
                        mutable = true;
                        continue;
                    }
                    let constant = name.starts_with(|first: char| first.is_uppercase());
                    if !matches!(name.as_str(), "ref" | "_") && !path && !after_path && !field && !constant {
                        out.push((name, mutable));
                    }
                    mutable = false;
                }
                _ => {}
            }
        }
    }

    /// A block: its statements in braces, and whether its end cannot be reached.
    fn block(&mut self, group: &Group) -> Result<(TokenStream, bool)> {
        self.scopes.push(Vec::new());
        let statements = self.statements(&mut Cursor::inside(group));
        self.scopes.pop();
        let (tokens, diverges) = statements?;
        Ok((Code::braced(tokens), diverges))
    }

    fn expect_block(&mut self, cursor: &mut Cursor) -> Result<(TokenStream, bool)> {
        let group = cursor.expect_group(Delimiter::Brace, "a block")?;
        self.block(&group)
    }

    fn statements(&mut self, cursor: &mut Cursor) -> Result<(TokenStream, bool)> {
        let mut out = TokenStream::new();
        let mut diverges = false;
        while !cursor.done() {
            if cursor.eat(";") {
                continue;
            }
            diverges = false;
            self.unroll = false;
            while cursor.is_operator("#") {
                let start = cursor.at;
                cursor.at += 1;
                let attribute = cursor.expect_group(Delimiter::Bracket, "an attribute")?;
                match attribute.stream().to_string() == "unroll" {
                    true => self.unroll = true,
                    false => out.extend(cursor.since(start)),
                }
            }
            if cursor.is_ident("let") {
                self.local(cursor, &mut out)?;
                continue;
            }
            if let Some(item) = Self::item(cursor)? {
                out.extend(item);
                continue;
            }
            let node = self.expression(cursor, Mode::STATEMENT)?;
            diverges = node.diverges;
            out.extend(node.tokens);
            if cursor.eat(";") || (diverges && cursor.done()) {
                out.extend(Code::of(";"));
            } else if !cursor.done() && !node.block_like {
                return cursor.error("expected `;`");
            }
        }
        if diverges {
            // The block is left before its end; this stands for its value.
            out.extend(Code::with("$0::never()", &[&Code::of(SUPPORT)]));
        }
        Ok((out, diverges))
    }

    /// An item inside of the body, which stays as it is.
    fn item(cursor: &mut Cursor) -> Result<Option<TokenStream>> {
        let start = cursor.at;
        let to_semicolon = match cursor.ident().as_deref() {
            Some("use" | "const" | "static" | "type") => true,
            Some("fn" | "struct" | "enum" | "impl" | "trait" | "mod" | "pub" | "extern") => false,
            Some("unsafe") if cursor.group(Delimiter::Brace).is_none() && cursor.ident_at(1).is_some() => false,
            Some("macro_rules") => false,
            _ => return Ok(None),
        };
        while let Some(tree) = cursor.next() {
            let brace = matches!(&tree, TokenTree::Group(group) if group.delimiter() == Delimiter::Brace);
            let semicolon = matches!(&tree, TokenTree::Punct(punct) if punct.as_char() == ';');
            if semicolon || (brace && !to_semicolon) {
                return Ok(Some(cursor.since(start)));
            }
        }
        cursor.error("this item does not end")
    }

    /// `let`.
    fn local(&mut self, cursor: &mut Cursor, out: &mut TokenStream) -> Result<()> {
        let span = cursor.span();
        cursor.at += 1;
        let start = cursor.at;
        let mut colon = None;
        while !cursor.done() && !cursor.is_operator("=") && !cursor.is_operator(";") {
            if cursor.is_operator(":") && colon.is_none() {
                colon = Some(cursor.at);
            }
            cursor.at += cursor.operator().map_or(1, |operator| operator.len());
        }
        let pattern_end = colon.unwrap_or(cursor.at);
        let pattern: TokenStream = cursor.tokens[start..pattern_end].iter().cloned().collect();
        let annotation: Option<TokenStream> =
            colon.map(|colon| cursor.tokens[colon + 1..cursor.at].iter().cloned().collect());
        let mut bindings = Vec::new();
        Self::bindings(&cursor.tokens[start..pattern_end], false, &mut bindings);
        let mutable = bindings.iter().any(|binding| binding.1);
        if cursor.tokens[start..pattern_end]
            .iter()
            .any(|tree| matches!(tree, TokenTree::Ident(ident) if ident.to_string() == "ref"))
        {
            return Err(Error::new(span, "`ref` is not available in kernels: write `let r = &mut x;`"));
        }

        if cursor.eat(";") {
            if mutable {
                return Err(Error::new(span, "a variable of a kernel starts with a value: `let mut x = 0.0f32;`"));
            }
            out.extend(Code::of("let"));
            out.extend(cursor.since(start));
        } else {
            cursor.at += 1;
            let reference = cursor.is_operator("&") && cursor.ident_at(1).is_some_and(|next| next == "mut");
            let value = self.expression(cursor, Mode::default())?.tokens;
            if reference && !mutable && bindings.len() == 1 {
                // A `&mut` to a variable of the kernel stands for the variable.
                let (name, _) = bindings.pop().expect("checked above");
                self.bind_reference(name);
            }
            if cursor.is_ident("else") {
                return cursor.error("`let ... else` is not available in kernels");
            }
            if !cursor.eat(";") {
                return cursor.error("expected `;`");
            }
            out.extend(match (mutable, annotation) {
                (true, Some(annotation)) => Code::with(
                    "let $0: <$1 as ::mibri::kernel::Lift>::Kernel = ::core::convert::Into::into($2);",
                    &[&pattern, &annotation, &value],
                ),
                (true, None) => Code::with("let $0 = $1::lift($2);", &[&pattern, &Code::of(SUPPORT), &value]),
                (false, Some(annotation)) => Code::with("let $0: $1 = $2;", &[&pattern, &annotation, &value]),
                (false, None) => Code::with("let $0 = $1;", &[&pattern, &value]),
            });
        }
        for (name, mutable) in bindings {
            self.bind(name, mutable);
        }
        Ok(())
    }

    /// An expression, with assignments.
    fn expression(&mut self, cursor: &mut Cursor, mode: Mode) -> Result<Node> {
        let left = self.range(cursor, mode)?;
        let assigns = |operator: &String| {
            matches!(operator.as_str(), "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "^=" | "&=" | "|=" | "<<=" | ">>=")
        };
        let Some(operator) = cursor.operator().filter(assigns) else {
            return Ok(left);
        };
        cursor.eat(&operator);
        let value = self.expression(cursor, mode.inner())?.tokens;
        let operator_tokens = Code::of(&operator);
        // A literal or a value of the host becomes one of the kernel where it is
        // assigned to a part of the kernel. (Not every value: `into` would leave
        // the type of one such as `x.cast()` open.)
        let converts = operator == "=" && Self::is_simple(&value) && self.is_variable(&left);
        let value = if converts { Code::with("::core::convert::Into::into($0)", &[&value]) } else { value };
        let tokens = match left.place {
            Place::Plain => Code::with("$0 $1 $2", &[&left.tokens, &operator_tokens, &value]),
            Place::Element { container, index, fields } => {
                let computes = Code::of(operator.trim_end_matches('='));
                let parts = [&container, &index, &value, &fields, &operator_tokens, &computes];
                match (fields.is_empty(), operator == "=") {
                    (true, true) => {
                        Code::with("{ let __mibri_value = $2; ($0).set_element($1, __mibri_value) }", &parts)
                    }
                    (true, false) => Code::with(
                        "{ let __mibri_value = $2; let __mibri_view = &($0); let __mibri_index = $1; \
                           __mibri_view.set_element(__mibri_index, __mibri_view.element(__mibri_index) $5 __mibri_value) }",
                        &parts,
                    ),
                    (false, _) => Code::with(
                        "{ let __mibri_value = $2; let __mibri_view = &($0); let __mibri_index = $1; \
                           let mut __mibri_element = __mibri_view.element(__mibri_index); \
                           __mibri_element $3 $4 __mibri_value; __mibri_view.set_element(__mibri_index, __mibri_element) }",
                        &parts,
                    ),
                }
            }
        };
        Ok(Node::value(tokens))
    }

    /// Whether an expression is a literal or a name, whose type is known.
    fn is_simple(value: &TokenStream) -> bool {
        let literal = |tree: &TokenTree| match tree {
            TokenTree::Literal(_) => true,
            TokenTree::Ident(ident) => matches!(ident.to_string().as_str(), "true" | "false"),
            _ => false,
        };
        match value.clone().into_iter().collect::<Vec<_>>().as_slice() {
            [tree] => literal(tree) || matches!(tree, TokenTree::Ident(_)),
            [TokenTree::Punct(sign), tree] => sign.as_char() == '-' && literal(tree),
            _ => false,
        }
    }

    /// Whether an assignment goes to a variable of the kernel, to a field of one, or
    /// to a field of an element. (Whole elements take values of the host anyway.)
    fn is_variable(&self, target: &Node) -> bool {
        match &target.place {
            Place::Element { fields, .. } => !fields.is_empty(),
            Place::Plain => {
                let mut trees = target.tokens.clone().into_iter();
                let first = trees.find(|tree| !matches!(tree, TokenTree::Punct(punct) if punct.as_char() == '*'));
                matches!(first, Some(TokenTree::Ident(ident)) if self.resolve(&ident.to_string()).is_some_and(|binding| binding.mutable))
            }
        }
    }

    /// `a..b` and its kin, or what stands in its place.
    fn range(&mut self, cursor: &mut Cursor, mode: Mode) -> Result<Node> {
        let dots = |cursor: &Cursor| cursor.is_operator("..") || cursor.is_operator("..=");
        let start = match dots(cursor) {
            true => None,
            false => Some(self.binary(cursor, 1, mode)?),
        };
        if !dots(cursor) {
            return Ok(start.expect("without dots there is an expression"));
        }
        let inclusive = cursor.is_operator("..=");
        let operator = if inclusive { "..=" } else { ".." };
        cursor.eat(operator);
        let closes = matches!(cursor.operator().as_deref(), Some("," | ";" | "=>" | "="));
        let ends = cursor.done() || closes || (mode.restricted && cursor.group(Delimiter::Brace).is_some());
        let end = match ends {
            true => None,
            false => Some(self.binary(cursor, 1, mode.inner())?),
        };
        let mut tokens = start.as_ref().map(|start| start.tokens.clone()).unwrap_or_default();
        tokens.extend(Code::of(operator));
        tokens.extend(end.as_ref().map(|end| end.tokens.clone()).unwrap_or_default());
        let range = match (start, end, inclusive) {
            (Some(start), Some(end), false) => Some((start.tokens, end.tokens)),
            _ => None,
        };
        Ok(Node { range, ..Node::value(tokens) })
    }

    /// How tightly an operator between two expressions binds.
    fn precedence(operator: &str) -> Option<u8> {
        Some(match operator {
            "||" => 1,
            "&&" => 2,
            "==" | "!=" | "<" | ">" | "<=" | ">=" => 3,
            "|" => 4,
            "^" => 5,
            "&" => 6,
            "<<" | ">>" => 7,
            "+" | "-" => 8,
            "*" | "/" | "%" => 9,
            _ => return None,
        })
    }

    fn binary(&mut self, cursor: &mut Cursor, minimum: u8, mode: Mode) -> Result<Node> {
        let mut left = self.unary(cursor, mode)?;
        if left.block_like && mode.statement {
            return Ok(left);
        }
        loop {
            if cursor.eat_ident("as") {
                let to = cursor.take_type()?;
                left = Node::value(Code::with("$0::cast::<$2, _>($1)", &[&Code::of(SUPPORT), &left.tokens, &to]));
                continue;
            }
            let Some(operator) = cursor.operator() else { break };
            let Some(precedence) = Self::precedence(&operator).filter(|precedence| *precedence >= minimum) else {
                break;
            };
            cursor.eat(&operator);
            // The right side of these may not run: it stands as in an `if`.
            let short = matches!(operator.as_str(), "&&" | "||").then(|| self.handle("if"));
            if let Some(handle) = &short {
                self.contexts.push(Context::If(handle.clone()));
            }
            let right = self.binary(cursor, precedence + 1, mode.inner());
            if short.is_some() {
                self.contexts.pop();
            }
            let right = right?;
            let call = match operator.as_str() {
                "==" => Some("eq"),
                "!=" => Some("ne"),
                "<" => Some("lt"),
                "<=" => Some("le"),
                ">" => Some("gt"),
                ">=" => Some("ge"),
                _ => None,
            };
            let parts = [&Code::of(SUPPORT), &left.tokens, &right.tokens, &Code::of(&operator)];
            if let Some(handle) = short.filter(|_| self.may_change(&right.tokens)) {
                // An `if`, so that a change happens only where the right side runs.
                let constant = |value: &str| (Code::braced(Code::of(value)), false);
                let right = (Code::braced(right.tokens), false);
                let (then, other) =
                    if operator == "&&" { (right, constant("false")) } else { (constant("true"), right) };
                left = Node::value(Self::branch(&handle, &self.variables(), &left.tokens, then, other).tokens);
                continue;
            }
            left = Node::value(match (call, operator.as_str()) {
                (Some(call), _) => Code::with(&format!("$0::{call}(&($1), &($2))"), &parts),
                (None, "&&") => Code::with("$0::and($1, || $2)", &parts),
                (None, "||") => Code::with("$0::or($1, || $2)", &parts),
                (None, _) => Code::with("$1 $3 $2", &parts),
            });
        }
        Ok(left)
    }

    /// Whether an expression could change a variable: it has a block, an assignment
    /// or a `&mut`, or names a reference to a variable.
    fn may_change(&self, tokens: &TokenStream) -> bool {
        tokens.clone().into_iter().any(|tree| match tree {
            TokenTree::Group(group) => group.delimiter() == Delimiter::Brace || self.may_change(&group.stream()),
            TokenTree::Ident(ident) => {
                let name = ident.to_string();
                name == "mut" || self.resolve(&name).is_some_and(|binding| binding.reference)
            }
            _ => false,
        })
    }

    fn unary(&mut self, cursor: &mut Cursor, mode: Mode) -> Result<Node> {
        let (start, span) = (cursor.at, cursor.span());
        let mut borrows = false;
        match cursor.operator().as_deref() {
            Some("-" | "!" | "*") => cursor.at += 1,
            Some("&") => {
                cursor.at += 1;
                borrows = cursor.eat_ident("mut");
            }
            Some("&&") => {
                cursor.at += 2;
                borrows = cursor.eat_ident("mut");
            }
            _ => return self.postfix(cursor, mode),
        }
        let mut tokens = cursor.since(start);
        let operand = self.unary(cursor, mode.inner())?;
        if borrows && matches!(operand.place, Place::Element { .. }) {
            // It would be a reference to a copy, and what is written there lost.
            let message = "an element has no address in kernels: change a variable, and store it in the element";
            return Err(Error::new(span, message));
        }
        tokens.extend(operand.tokens);
        Ok(Node::value(tokens))
    }

    /// Expressions with commas or semicolons between them: the arguments of a call,
    /// or the elements of an array.
    fn sequence(&mut self, group: &Group) -> Result<TokenStream> {
        let mut cursor = Cursor::inside(group);
        let mut out = TokenStream::new();
        while !cursor.done() {
            out.extend(self.expression(&mut cursor, Mode::default())?.tokens);
            match cursor.operator().as_deref() {
                Some(separator @ ("," | ";")) => {
                    out.extend(Code::of(separator));
                    cursor.at += 1;
                }
                _ if cursor.done() => {}
                _ => return cursor.error("expected `,`"),
            }
        }
        Ok(out)
    }

    fn postfix(&mut self, cursor: &mut Cursor, mode: Mode) -> Result<Node> {
        let mut node = self.primary(cursor, mode)?;
        loop {
            let complete = node.block_like && mode.statement;
            if cursor.is_operator(".") {
                cursor.at += 1;
                let member = match cursor.next() {
                    Some(TokenTree::Ident(name)) if name.to_string() == "await" => {
                        return Err(Error::new(name.span(), "kernels wait for nothing"));
                    }
                    Some(member @ (TokenTree::Ident(_) | TokenTree::Literal(_))) => member,
                    _ => return cursor.error("expected a field or a method"),
                };
                let mut member = Code::with(". $0", &[&TokenStream::from(member)]);
                if cursor.is_operator("::") {
                    let start = cursor.at;
                    cursor.at += 2;
                    cursor.skip_generics()?;
                    member.extend(cursor.since(start));
                }
                if let Some(arguments) = cursor.group(Delimiter::Parenthesis).cloned() {
                    cursor.at += 1;
                    let arguments = Code::parenthesized(self.sequence(&arguments)?);
                    node = Node::value(Code::with("$0 $1 $2", &[&node.tokens, &member, &arguments]));
                    continue;
                }
                let tokens = Code::with("$0 $1", &[&node.tokens, &member]);
                node.place = match node.place {
                    Place::Plain => Place::Plain,
                    Place::Element { container, index, mut fields } => {
                        fields.extend(member);
                        Place::Element { container, index, fields }
                    }
                };
                node = Node { tokens, place: node.place, ..Node::value(TokenStream::new()) };
            } else if cursor.eat("?") {
                node = Node::value(Code::with("$0 ?", &[&node.tokens]));
            } else if complete {
                break;
            } else if let Some(arguments) = cursor.group(Delimiter::Parenthesis).cloned() {
                cursor.at += 1;
                let arguments = Code::parenthesized(self.sequence(&arguments)?);
                node = Node::value(Code::with("$0 $1", &[&node.tokens, &arguments]));
            } else if let Some(index) = cursor.group(Delimiter::Bracket).cloned() {
                cursor.at += 1;
                let mut inner = Cursor::inside(&index);
                let index = self.expression(&mut inner, Mode::default())?.tokens;
                if !inner.done() {
                    return inner.error("expected `]`");
                }
                let tokens = Code::with("($0).element($1)", &[&node.tokens, &index]);
                let place = Place::Element { container: node.tokens, index, fields: TokenStream::new() };
                node = Node { tokens, place, ..Node::value(TokenStream::new()) };
            } else {
                break;
            }
        }
        Ok(node)
    }

    fn primary(&mut self, cursor: &mut Cursor, mode: Mode) -> Result<Node> {
        let unavailable = |cursor: &Cursor, what: &str| cursor.error(format!("{what} not available in kernels"));
        match cursor.peek().cloned() {
            None => cursor.error("expected an expression"),
            Some(TokenTree::Literal(literal)) => {
                cursor.at += 1;
                Ok(Node::value(TokenTree::Literal(literal).into()))
            }
            Some(TokenTree::Group(group)) => {
                cursor.at += 1;
                match group.delimiter() {
                    Delimiter::Brace => {
                        let (block, diverges) = self.block(&group)?;
                        Ok(Node::block(block, diverges))
                    }
                    delimiter => Ok(Node::value(Code::group(delimiter, self.sequence(&group)?))),
                }
            }
            Some(TokenTree::Punct(_)) => match cursor.operator().as_deref() {
                Some("|" | "||") => self.closure(cursor),
                Some("<" | "::") => self.path(cursor, mode),
                Some("'") => unavailable(cursor, "labels are"),
                _ => cursor.error("expected an expression"),
            },
            Some(TokenTree::Ident(ident)) => match ident.to_string().as_str() {
                "if" => self.if_(cursor),
                "match" => self.match_(cursor),
                "loop" | "while" | "for" => self.loop_(cursor),
                "unsafe" => {
                    cursor.at += 1;
                    let (block, diverges) = self.expect_block(cursor)?;
                    Ok(Node::block(Code::with("unsafe $0", &[&block]), diverges))
                }
                "return" => self.return_(cursor),
                "break" | "continue" => self.jump(cursor),
                "move" => self.closure(cursor),
                "async" | "await" | "yield" | "try" => unavailable(cursor, "this is"),
                _ => self.path(cursor, mode),
            },
        }
    }

    /// A path, and what it starts: a call of a macro, or a structure.
    fn path(&mut self, cursor: &mut Cursor, mode: Mode) -> Result<Node> {
        let start = cursor.at;
        if cursor.is_operator("<") {
            cursor.skip_generics()?;
        } else {
            cursor.eat("::");
            if cursor.ident().is_none() {
                return cursor.error("expected a name");
            }
            cursor.at += 1;
        }
        while cursor.is_operator("::") {
            cursor.at += 2;
            if cursor.is_operator("<") {
                cursor.skip_generics()?;
            } else if cursor.ident().is_some() {
                cursor.at += 1;
            } else {
                return cursor.error("expected a name");
            }
        }
        let path = cursor.since(start);
        if cursor.is_operator("!")
            && let Some(TokenTree::Group(arguments)) = cursor.peek_at(1).cloned()
        {
            cursor.at += 2;
            let braces = arguments.delimiter() == Delimiter::Brace;
            // `host!` leaves what it holds as it is.
            let tokens = match (path.to_string() == "host", braces) {
                (true, true) => Code::braced(arguments.stream()),
                (true, false) => Code::parenthesized(arguments.stream()),
                (false, _) => Code::with("$0 ! $1", &[&path, &TokenTree::Group(arguments).into()]),
            };
            return Ok(Node { block_like: braces, ..Node::value(tokens) });
        }
        if !mode.restricted
            && let Some(fields) = cursor.group(Delimiter::Brace).cloned()
        {
            cursor.at += 1;
            return self.structure(&path, &fields);
        }
        Ok(Node::value(path))
    }

    /// `S { field: value }`: the structure of the kernel that belongs to `S`.
    fn structure(&mut self, path: &TokenStream, fields: &Group) -> Result<Node> {
        let mut cursor = Cursor::inside(fields);
        let mut out = TokenStream::new();
        while !cursor.done() {
            if cursor.eat("..") {
                out.extend(Code::with(".. $0", &[&self.expression(&mut cursor, Mode::default())?.tokens]));
                break;
            }
            let Some(TokenTree::Ident(name)) = cursor.next() else {
                return cursor.error("expected a field");
            };
            let name = TokenStream::from(TokenTree::Ident(name));
            let value = match cursor.eat(":") {
                true => self.expression(&mut cursor, Mode::default())?.tokens,
                false => name.clone(),
            };
            out.extend(Code::with("$0: ::core::convert::Into::into($1),", &[&name, &value]));
            if !cursor.eat(",") && !cursor.done() {
                return cursor.error("expected `,`");
            }
        }
        let template = "{ type MibriStructure = <$0 as ::mibri::kernel::KernelType>::Value; MibriStructure { $1 } }";
        Ok(Node::value(Code::with(template, &[path, &out])))
    }

    fn closure(&mut self, cursor: &mut Cursor) -> Result<Node> {
        let start = cursor.at;
        cursor.eat_ident("move");
        let mut bindings = Vec::new();
        if !cursor.eat("||") {
            if !cursor.eat("|") {
                return cursor.error("expected a closure");
            }
            let parameters = cursor.at;
            while !cursor.is_operator("|") {
                if cursor.next().is_none() {
                    return cursor.error("expected `|`");
                }
            }
            Self::bindings(&cursor.tokens[parameters..cursor.at], false, &mut bindings);
            cursor.at += 1;
        }
        if cursor.is_operator("->") {
            cursor.at += 2;
            cursor.take_type()?;
        }
        let head = cursor.since(start);
        self.scopes.push(Vec::new());
        for (name, mutable) in bindings {
            self.bind(name, mutable);
        }
        self.contexts.push(Context::Closure);
        let body = self.expression(cursor, Mode::default());
        self.contexts.pop();
        self.scopes.pop();
        Ok(Node::value(Code::with("$0 $1", &[&head, &body?.tokens])))
    }

    fn handle(&mut self, kind: &str) -> String {
        format!("__mibri_{kind}{}", self.number())
    }

    /// The code of an `if` of the kernel, from its parts.
    fn branch(
        handle: &str,
        variables: &[Variable],
        condition: &TokenStream,
        (then, then_diverges): (TokenStream, bool),
        (other, other_diverges): (TokenStream, bool),
    ) -> Node {
        let parts = [
            &Code::ident(handle),
            condition,
            &Self::list(variables),
            &Code::ident(&format!("{handle}_then")),
            &Code::of(SUPPORT),
            &then,
            &other,
            &Code::ident(&format!("{handle}_else")),
        ];
        // A block that is left gives no value: it is only recorded.
        let first = match then_diverges {
            true => "if $0.then() { let () = $5; } let $3 = $0.otherwise($2, ::core::option::Option::<()>::None);",
            false => {
                "let $3 = if $0.then() { ::core::option::Option::Some($5) } else { ::core::option::Option::None };
                 let $3 = $0.otherwise($2, $3);"
            }
        };
        let second = match other_diverges {
            true => "if $0.other() { let () = $6; }",
            false => {
                "let $7 = if $0.other() { ::core::option::Option::Some($6) } else { ::core::option::Option::None };"
            }
        };
        let last = match (then_diverges, other_diverges) {
            (false, false) => "$0.finish($2, $3, $7)",
            (false, true) => "$0.finish_then($2, $3)",
            (true, false) => "let _ = $3; $0.finish_other($2, $7)",
            (true, true) => "let () = $0.finish_then($2, $3); $4::never()",
        };
        let template = format!("{{ let mut $0 = $4::branch($1, $2); {first} {second} {last} }}");
        Node::block(Code::with(&template, &parts), then_diverges && other_diverges)
    }

    fn if_(&mut self, cursor: &mut Cursor) -> Result<Node> {
        cursor.at += 1;
        if cursor.is_ident("let") {
            return self.if_let(cursor);
        }
        let variables = self.variables();
        let condition = self.expression(cursor, Mode::RESTRICTED)?.tokens;
        let handle = self.handle("if");
        self.contexts.push(Context::If(handle.clone()));
        let blocks = self.if_blocks(cursor);
        self.contexts.pop();
        let (then, other) = blocks?;
        Ok(Self::branch(&handle, &variables, &condition, then, other))
    }

    /// The block of an `if`, and what follows its `else`.
    fn if_blocks(&mut self, cursor: &mut Cursor) -> Result<((TokenStream, bool), (TokenStream, bool))> {
        let then = self.expect_block(cursor)?;
        let other = match cursor.eat_ident("else") {
            true if cursor.is_ident("if") => {
                let node = self.if_(cursor)?;
                (Code::braced(node.tokens), node.diverges)
            }
            true => self.expect_block(cursor)?,
            false => (Code::of("{}"), false),
        };
        Ok((then, other))
    }

    /// Passes `let pattern = value` up to the block after it, and gives it with the
    /// names that it binds.
    fn let_condition(cursor: &mut Cursor) -> Result<(TokenStream, Vec<(String, bool)>)> {
        let start = cursor.at;
        while !cursor.is_operator("=") {
            if cursor.next().is_none() {
                return cursor.error("expected `=`");
            }
        }
        let mut bindings = Vec::new();
        Self::bindings(&cursor.tokens[start + 1..cursor.at], false, &mut bindings);
        while cursor.group(Delimiter::Brace).is_none() {
            if cursor.next().is_none() {
                return cursor.error("expected a block");
            }
        }
        Ok((cursor.since(start), bindings))
    }

    /// `if let`, which matches a value of the host.
    fn if_let(&mut self, cursor: &mut Cursor) -> Result<Node> {
        let (condition, bindings) = Self::let_condition(cursor)?;
        self.scopes.push(Vec::new());
        for (name, mutable) in bindings {
            self.bind(name, mutable);
        }
        let blocks = self.if_blocks(cursor);
        self.scopes.pop();
        let ((then, then_diverges), (other, other_diverges)) = blocks?;
        let tokens = Code::with("if $0 $1 else $2", &[&condition, &then, &other]);
        Ok(Node::block(tokens, then_diverges && other_diverges))
    }

    /// Whether a pattern is made of literals, as `1 | 2`, or is `_` (`None`).
    fn literals(pattern: &[TokenTree]) -> Option<Vec<TokenStream>> {
        let mut alternatives = vec![TokenStream::new()];
        for tree in pattern {
            match tree {
                TokenTree::Punct(punct) if punct.as_char() == '|' => alternatives.push(TokenStream::new()),
                TokenTree::Punct(punct) if punct.as_char() == '-' => {}
                TokenTree::Literal(_) => {}
                TokenTree::Ident(ident) if matches!(ident.to_string().as_str(), "true" | "false") => {}
                _ => return None,
            }
            if !matches!(tree, TokenTree::Punct(punct) if punct.as_char() == '|') {
                alternatives.last_mut().expect("starts with one").extend([tree.clone()]);
            }
        }
        alternatives.iter().all(|alternative| !alternative.is_empty()).then_some(alternatives)
    }

    /// Passes what an arm of a `match` leads to. As in Rust, one that ends with a
    /// block needs no comma after it.
    fn skip_arm(cursor: &mut Cursor) -> Result<()> {
        let keyword = cursor.ident();
        let has_block = matches!(keyword.as_deref(), Some("if" | "match" | "loop" | "while" | "for" | "unsafe"));
        if has_block || cursor.group(Delimiter::Brace).is_some() {
            loop {
                while cursor.group(Delimiter::Brace).is_none() {
                    if cursor.next().is_none() {
                        return cursor.error("expected a block");
                    }
                }
                cursor.at += 1;
                if !cursor.eat_ident("else") {
                    break;
                }
            }
            if !cursor.is_operator(".") && !cursor.is_operator("?") {
                return Ok(());
            }
        }
        while !cursor.done() && !cursor.is_operator(",") {
            match cursor.is_operator("::") && cursor.operator_at(2).is_some_and(|next| next == "<") {
                true => {
                    cursor.at += 2;
                    cursor.skip_generics()?;
                }
                false => cursor.at += 1,
            }
        }
        Ok(())
    }

    fn match_(&mut self, cursor: &mut Cursor) -> Result<Node> {
        let span = cursor.span();
        cursor.at += 1;
        let scrutinee = self.expression(cursor, Mode::RESTRICTED)?.tokens;
        let group = cursor.expect_group(Delimiter::Brace, "the arms of the `match`")?;
        let variables = self.variables();

        // The arms: a pattern, and the tokens of what it leads to.
        let mut arms = Vec::new();
        let mut inner = Cursor::inside(&group);
        while !inner.done() {
            let pattern_start = inner.at;
            while !inner.is_operator("=>") {
                if inner.next().is_none() {
                    return inner.error("expected `=>`");
                }
            }
            let pattern = inner.tokens[pattern_start..inner.at].to_vec();
            inner.at += 2;
            let body_start = inner.at;
            Self::skip_arm(&mut inner)?;
            let body: TokenStream = inner.since(body_start);
            inner.eat(",");
            arms.push((pattern, body, inner.span()));
        }

        let wildcard = |pattern: &[TokenTree]| matches!(pattern, [TokenTree::Ident(ident)] if ident.to_string() == "_");
        let literal = arms.iter().all(|(pattern, ..)| wildcard(pattern) || Self::literals(pattern).is_some());
        if !literal {
            // A `match` on a value of the host, which is decided while the kernel
            // is recorded.
            let mut out = TokenStream::new();
            let mut diverges = !arms.is_empty();
            for (pattern, body, end) in arms {
                let mut bindings = Vec::new();
                Self::bindings(&pattern, false, &mut bindings);
                self.scopes.push(Vec::new());
                for (name, mutable) in bindings {
                    self.bind(name, mutable);
                }
                let node = self.arm(body, end);
                self.scopes.pop();
                let node = node?;
                diverges &= node.diverges;
                let pattern: TokenStream = pattern.into_iter().collect();
                out.extend(Code::with("$0 => $1,", &[&pattern, &Code::braced(node.tokens)]));
            }
            return Ok(Node::block(Code::with("match $0 { $1 }", &[&scrutinee, &out]), diverges));
        }
        if !arms.last().is_some_and(|(pattern, ..)| wildcard(pattern))
            || arms.iter().rev().skip(1).any(|arm| wildcard(&arm.0))
        {
            return Err(Error::new(span, "a `match` on literals ends with a `_` arm, and has no other one"));
        }
        let value = self.handle("match");
        let chain = self.chain(&Code::ident(&value), &arms, &variables)?;
        let tokens = Code::with("{ let $0 = $1; $2 }", &[&Code::ident(&value), &scrutinee, &chain.tokens]);
        Ok(Node::block(tokens, chain.diverges))
    }

    /// What an arm leads to: one expression, and nothing after it.
    fn arm(&mut self, body: TokenStream, end: Span) -> Result<Node> {
        let mut cursor = Cursor::new(body, end);
        let node = self.expression(&mut cursor, Mode::default())?;
        if !cursor.done() {
            return cursor.error("expected `,` after the arm");
        }
        Ok(node)
    }

    /// The arms of a `match` on literals as `if`s, each in the `else` of the one
    /// before.
    fn chain(
        &mut self,
        value: &TokenStream,
        arms: &[(Vec<TokenTree>, TokenStream, Span)],
        variables: &[Variable],
    ) -> Result<Node> {
        let [(pattern, body, end), rest @ ..] = arms else {
            unreachable!("a `match` on literals ends with `_`");
        };
        let translate = |this: &mut Self| -> Result<(TokenStream, bool)> {
            this.scopes.push(Vec::new());
            let node = this.arm(body.clone(), *end);
            this.scopes.pop();
            let node = node?;
            Ok((Code::braced(node.tokens), node.diverges))
        };
        if rest.is_empty() {
            let (tokens, diverges) = translate(self)?;
            return Ok(Node::block(tokens, diverges));
        }
        let literals = Self::literals(pattern).expect("checked by the caller");
        let equal = |literal: &TokenStream| Code::with("$0::eq(&$1, &($2))", &[&Code::of(SUPPORT), value, literal]);
        let mut condition = equal(&literals[0]);
        for literal in &literals[1..] {
            condition = Code::with("$0::or($1, || $2)", &[&Code::of(SUPPORT), &condition, &equal(literal)]);
        }
        let handle = self.handle("if");
        self.contexts.push(Context::If(handle.clone()));
        let blocks = translate(self).and_then(|then| Ok((then, self.chain(value, rest, variables)?)));
        self.contexts.pop();
        let (then, other) = blocks?;
        Ok(Self::branch(&handle, variables, &condition, then, (Code::braced(other.tokens), other.diverges)))
    }

    /// `loop`, `while` and `for`.
    fn loop_(&mut self, cursor: &mut Cursor) -> Result<Node> {
        let variables = self.variables();
        let unroll = std::mem::take(&mut self.unroll);
        let Some(TokenTree::Ident(keyword)) = cursor.next() else {
            unreachable!("the caller saw the keyword");
        };
        let span = keyword.span();
        let keyword = keyword.to_string();
        if unroll && keyword != "for" {
            return Err(Error::new(span, "`#[unroll]` is for `for`: how often another loop runs is not known before"));
        }

        // What comes before the body.
        let head_start = cursor.at;
        let mut pattern = TokenStream::new();
        let mut bindings = Vec::new();
        let mut host_head = None;
        let mut condition = None;
        let mut range = None;
        match keyword.as_str() {
            "while" if cursor.is_ident("let") => {
                let (head, names) = Self::let_condition(cursor)?;
                (host_head, bindings) = (Some(head), names);
            }
            "while" => condition = Some(self.expression(cursor, Mode::RESTRICTED)?.tokens),
            "for" => {
                while !cursor.is_ident("in") {
                    if cursor.next().is_none() {
                        return cursor.error("expected `in`");
                    }
                }
                pattern = cursor.since(head_start);
                Self::bindings(&cursor.tokens[head_start..cursor.at], false, &mut bindings);
                cursor.at += 1;
                let over = self.range(cursor, Mode::RESTRICTED)?;
                match (unroll, over.range) {
                    (false, Some(ends)) => range = Some(ends),
                    _ => host_head = Some(Code::with("$0 in $1", &[&pattern, &over.tokens])),
                }
            }
            _ => {}
        }
        let Some(TokenTree::Group(body)) = cursor.peek().cloned().filter(|_| cursor.group(Delimiter::Brace).is_some())
        else {
            return cursor.error("expected a block");
        };
        cursor.at += 1;

        let handle = self.handle("loop");
        self.contexts.push(match host_head {
            Some(_) => Context::Unrolled,
            None => Context::Loop { handle: handle.clone(), variables: variables.clone() },
        });
        self.scopes.push(Vec::new());
        for (name, mutable) in bindings {
            self.bind(name, mutable);
        }
        let body = self.block(&body);
        self.scopes.pop();
        self.contexts.pop();
        let (body, _) = body?;

        if let Some(head) = host_head {
            // A loop of the host: its body is recorded once for each round.
            let keyword = Code::ident(&keyword);
            return Ok(Node::block(Code::with("$0 $1 { let () = $2; }", &[&keyword, &head, &body]), false));
        }
        let list = Self::list(&variables);
        let parts = [&Code::ident(&handle), &list, &body, &Code::of(SUPPORT)];
        let tokens = match (condition, range) {
            (Some(condition), _) => Code::with(
                "{ let $0 = $3::repeat($1); $0.test($4, $1); let () = $2; $0.end($1); }",
                &[parts[0], parts[1], parts[2], parts[3], &condition],
            ),
            (None, Some((first, end))) => {
                let single =
                    matches!(pattern.clone().into_iter().collect::<Vec<_>>().as_slice(), [TokenTree::Ident(_)]);
                if !single {
                    return Err(Error::new(span, "a loop of a kernel counts with one name: `for i in a..b`"));
                }
                Code::with(
                    "{ let ($0, $4) = $3::count($5, $6, $1); let () = $2; $0.end($1); }",
                    &[parts[0], parts[1], parts[2], parts[3], &pattern, &first, &end],
                )
            }
            (None, None) => Code::with("{ let $0 = $3::repeat($1); let () = $2; $0.end($1); }", &parts),
        };
        Ok(Node::block(tokens, false))
    }

    /// `break` and `continue`.
    fn jump(&mut self, cursor: &mut Cursor) -> Result<Node> {
        let Some(TokenTree::Ident(keyword)) = cursor.next() else {
            unreachable!("the caller saw the keyword");
        };
        let span = keyword.span();
        let leaves = keyword.to_string() == "break";
        let ends = cursor.done() || matches!(cursor.operator().as_deref(), Some(";" | ","));
        if !ends {
            return Err(Error::new(span, "`break` and `continue` take neither a label nor a value in kernels"));
        }
        // The `if`s between here and the loop.
        let mut conditions = Vec::new();
        for context in self.contexts.iter().rev() {
            match context {
                Context::If(handle) => conditions.push(Code::with("&$0", &[&Code::ident(handle)])),
                Context::Closure => return Err(Error::new(span, "a closure cannot leave the loop around it")),
                Context::Unrolled => {
                    // The loop runs while the kernel is recorded, so no value of
                    // the kernel can decide how it goes on.
                    let template = "{ $0::fixed(&[$1]); $2 }";
                    let parts = [&Code::of(SUPPORT), &Code::list(conditions), &TokenTree::Ident(keyword).into()];
                    return Ok(Node { diverges: true, ..Node::value(Code::with(template, &parts)) });
                }
                Context::Loop { handle, variables } => {
                    for (name, number, _) in variables {
                        if self.resolve(name).is_none_or(|binding| binding.number != *number) {
                            let message = format!(
                                "`{name}` is another variable here than where the loop starts; give one of them another name"
                            );
                            return Err(Error::new(span, message));
                        }
                    }
                    let method = if leaves { "exit" } else { "next" };
                    let tokens =
                        Code::with(&format!("$0.{method}($1)"), &[&Code::ident(handle), &Self::list(variables)]);
                    return Ok(Node { diverges: true, ..Node::value(tokens) });
                }
            }
        }
        Err(Error::new(span, "`break` and `continue` stand in loops"))
    }

    fn return_(&mut self, cursor: &mut Cursor) -> Result<Node> {
        let span = cursor.span();
        cursor.at += 1;
        let ends = cursor.done() || matches!(cursor.operator().as_deref(), Some(";" | ","));
        if self.contexts.iter().any(|context| matches!(context, Context::Closure)) {
            return Err(Error::new(span, "a closure gives its value as its last expression, not with `return`"));
        }
        match self.kind {
            Kind::Function => {
                Err(Error::new(span, "a function gives its value as its last expression, not with `return`"))
            }
            Kind::Kernel if !ends => Err(Error::new(span, "a kernel gives nothing")),
            Kind::Kernel => {
                Ok(Node { diverges: true, ..Node::value(Code::with("$0::leave()", &[&Code::of(SUPPORT)])) })
            }
        }
    }
}
