//! What the attributes are given: `#[kernel(workgroup = 64)]`.

use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Ident, Result, Token};

/// `workgroup = ...`
#[derive(Default)]
pub struct KernelArguments {
    pub workgroup: Option<Expr>,
}

impl Parse for KernelArguments {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut arguments = Self::default();
        while !input.is_empty() {
            let name: Ident = input.parse()?;
            if name != "workgroup" {
                return Err(Error::new(name.span(), "expected `workgroup = size`"));
            }
            input.parse::<Token![=]>()?;
            if arguments.workgroup.replace(input.parse()?).is_some() {
                return Err(Error::new(name.span(), "`workgroup` is given twice"));
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(arguments)
    }
}

/// Those of an attribute that takes none.
pub struct NoArguments;

impl Parse for NoArguments {
    fn parse(input: ParseStream) -> Result<Self> {
        if input.is_empty() { Ok(Self) } else { Err(input.error("this attribute takes no arguments")) }
    }
}
