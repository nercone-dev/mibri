use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

/// A mistake in the code that a macro was given, with the place to show it at.
pub struct Error {
    span: Span,
    message: String,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(span: Span, message: impl Into<String>) -> Self {
        Self { span, message: message.into() }
    }

    /// `compile_error!` at the place of the mistake.
    pub fn into_tokens(self) -> TokenStream {
        let spanned = |mut tree: TokenTree| {
            tree.set_span(self.span);
            tree
        };
        let message = TokenStream::from(spanned(Literal::string(&self.message).into()));
        let call = [
            spanned(Ident::new("compile_error", self.span).into()),
            spanned(Punct::new('!', Spacing::Alone).into()),
            spanned(Group::new(Delimiter::Parenthesis, message).into()),
            spanned(Punct::new(';', Spacing::Alone).into()),
        ];
        call.into_iter().collect()
    }
}

/// Makes code from text and from code that exists.
pub struct Code;

impl Code {
    /// The tokens of `text`.
    pub fn of(text: &str) -> TokenStream {
        text.parse().expect("the macros write code that can be divided into tokens")
    }

    /// The tokens of `template`, with `$0`, `$1` and so on replaced by `parts`.
    pub fn with(template: &str, parts: &[&TokenStream]) -> TokenStream {
        Self::fill(Self::of(template), parts)
    }

    fn fill(template: TokenStream, parts: &[&TokenStream]) -> TokenStream {
        let mut out = TokenStream::new();
        let mut trees = template.into_iter().peekable();
        while let Some(tree) = trees.next() {
            match tree {
                TokenTree::Punct(punct) if punct.as_char() == '$' => {
                    let number = trees.next().map(|tree| tree.to_string());
                    let part =
                        number.and_then(|number| number.parse::<usize>().ok()).and_then(|number| parts.get(number));
                    out.extend((*part.expect("a template names parts that it was given")).clone());
                }
                TokenTree::Group(group) => {
                    let mut filled = Group::new(group.delimiter(), Self::fill(group.stream(), parts));
                    filled.set_span(group.span());
                    out.extend([TokenTree::Group(filled)]);
                }
                other => out.extend([other]),
            }
        }
        out
    }

    pub fn ident(name: &str) -> TokenStream {
        let ident = match name.strip_prefix("r#") {
            Some(name) => Ident::new_raw(name, Span::call_site()),
            None => Ident::new(name, Span::call_site()),
        };
        TokenTree::Ident(ident).into()
    }

    pub fn group(delimiter: Delimiter, stream: TokenStream) -> TokenStream {
        TokenTree::Group(Group::new(delimiter, stream)).into()
    }

    pub fn parenthesized(stream: TokenStream) -> TokenStream {
        Self::group(Delimiter::Parenthesis, stream)
    }

    pub fn braced(stream: TokenStream) -> TokenStream {
        Self::group(Delimiter::Brace, stream)
    }

    /// Streams with commas between them.
    pub fn list(items: impl IntoIterator<Item = TokenStream>) -> TokenStream {
        let mut out = TokenStream::new();
        for item in items {
            out.extend(item);
            out.extend(Self::of(","));
        }
        out
    }
}

/// A place in a sequence of tokens.
pub struct Cursor {
    pub tokens: Vec<TokenTree>,
    pub at: usize,
    /// Where the sequence ends, for mistakes that are found there.
    end: Span,
}

impl Cursor {
    /// The operators of more than one character, the longest first.
    const OPERATORS: [&'static str; 24] = [
        "<<=", ">>=", "..=", "...", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "^=", "&=", "|=",
        "<<", ">>", "..", "::", "->", "=>",
    ];

    pub fn new(stream: TokenStream, end: Span) -> Self {
        Self { tokens: stream.into_iter().collect(), at: 0, end }
    }

    /// A cursor over what a group holds.
    pub fn inside(group: &Group) -> Self {
        Self::new(group.stream(), group.span_close())
    }

    pub fn done(&self) -> bool {
        self.at >= self.tokens.len()
    }

    pub fn peek(&self) -> Option<&TokenTree> {
        self.tokens.get(self.at)
    }

    pub fn peek_at(&self, ahead: usize) -> Option<&TokenTree> {
        self.tokens.get(self.at + ahead)
    }

    pub fn next(&mut self) -> Option<TokenTree> {
        let tree = self.tokens.get(self.at).cloned();
        self.at += tree.is_some() as usize;
        tree
    }

    /// The place of the next token, or of the end.
    pub fn span(&self) -> Span {
        self.peek().map_or(self.end, TokenTree::span)
    }

    pub fn error<T>(&self, message: impl Into<String>) -> Result<T> {
        Err(Error::new(self.span(), message))
    }

    /// The name of the next token, if it is an identifier.
    pub fn ident(&self) -> Option<String> {
        self.ident_at(0)
    }

    pub fn ident_at(&self, ahead: usize) -> Option<String> {
        match self.peek_at(ahead) {
            Some(TokenTree::Ident(ident)) => Some(ident.to_string()),
            _ => None,
        }
    }

    pub fn is_ident(&self, name: &str) -> bool {
        self.ident().is_some_and(|ident| ident == name)
    }

    /// Passes an identifier of this name, if it is next.
    pub fn eat_ident(&mut self, name: &str) -> bool {
        let found = self.is_ident(name);
        self.at += found as usize;
        found
    }

    /// The operator that starts here: one of [`Cursor::OPERATORS`], or one
    /// character.
    pub fn operator(&self) -> Option<String> {
        self.operator_at(0)
    }

    pub fn operator_at(&self, ahead: usize) -> Option<String> {
        let punct = |offset: usize| match self.peek_at(ahead + offset) {
            Some(TokenTree::Punct(punct)) => Some(punct),
            _ => None,
        };
        let first = punct(0)?;
        let matches = |operator: &&&str| {
            operator.chars().enumerate().all(|(offset, character)| {
                let joined = offset == 0 || punct(offset - 1).is_some_and(|before| before.spacing() == Spacing::Joint);
                joined && punct(offset).is_some_and(|punct| punct.as_char() == character)
            })
        };
        let long = Self::OPERATORS.iter().find(matches);
        Some(long.map_or_else(|| first.as_char().to_string(), |operator| (*operator).to_owned()))
    }

    pub fn is_operator(&self, operator: &str) -> bool {
        self.operator().is_some_and(|found| found == operator)
    }

    /// Passes this operator, if it is next.
    pub fn eat(&mut self, operator: &str) -> bool {
        let found = self.is_operator(operator);
        if found {
            self.at += operator.len();
        }
        found
    }

    /// The next token, if it is a group with this delimiter.
    pub fn group(&self, delimiter: Delimiter) -> Option<&Group> {
        match self.peek() {
            Some(TokenTree::Group(group)) if group.delimiter() == delimiter => Some(group),
            _ => None,
        }
    }

    /// Passes a group with this delimiter.
    pub fn expect_group(&mut self, delimiter: Delimiter, what: &str) -> Result<Group> {
        match self.group(delimiter).cloned() {
            Some(group) => {
                self.at += 1;
                Ok(group)
            }
            None => self.error(format!("expected {what}")),
        }
    }

    /// The tokens from `start` up to here.
    pub fn since(&self, start: usize) -> TokenStream {
        self.tokens[start..self.at].iter().cloned().collect()
    }

    /// Passes generic arguments, from `<` to the `>` that closes it.
    pub fn skip_generics(&mut self) -> Result<()> {
        let mut depth = 0usize;
        loop {
            let arrow = self.is_operator("->");
            match self.next() {
                Some(TokenTree::Punct(punct)) if punct.as_char() == '<' => depth += 1,
                Some(TokenTree::Punct(punct)) if punct.as_char() == '>' && !arrow => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(());
                    }
                }
                Some(TokenTree::Punct(punct)) if punct.as_char() == '-' && arrow => self.at += 1,
                Some(_) => {}
                None => return self.error("expected `>`"),
            }
        }
    }

    /// Passes a type, and gives its tokens.
    pub fn take_type(&mut self) -> Result<TokenStream> {
        let start = self.at;
        loop {
            if self.eat("&") || self.eat("&&") {
                if matches!(self.peek(), Some(TokenTree::Punct(punct)) if punct.as_char() == '\'') {
                    self.at += 2;
                }
                self.eat_ident("mut");
            } else if self.eat("*") {
                if !self.eat_ident("const") && !self.eat_ident("mut") {
                    return self.error("expected `const` or `mut`");
                }
            } else {
                break;
            }
        }
        if matches!(self.peek(), Some(TokenTree::Group(_))) {
            self.at += 1;
            return Ok(self.since(start));
        }
        while self.eat_ident("dyn") || self.eat_ident("impl") {}
        if self.is_operator("<") {
            self.skip_generics()?;
        } else {
            self.eat("::");
            if self.ident().is_none() {
                return self.error("expected a type");
            }
            self.at += 1;
        }
        loop {
            if self.is_operator("<") {
                self.skip_generics()?;
            } else if self.is_operator("::")
                && (self.ident_at(2).is_some() || self.operator_at(2).is_some_and(|next| next == "<"))
            {
                self.at += 2;
                if self.ident().is_some() {
                    self.at += 1;
                }
            } else {
                return Ok(self.since(start));
            }
        }
    }
}
