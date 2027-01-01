//! The macros of Mibri. See the documentation of `mibri` for how to use them.

mod body;
mod item;
mod tokens;

use item::{Function, Structure};
use proc_macro::TokenStream;
use tokens::Error;

/// Turns a function into a kernel: calling it gives an `Invocation`, the kernel
/// with its arguments, which a device runs.
#[proc_macro_attribute]
pub fn kernel(attribute: TokenStream, item: TokenStream) -> TokenStream {
    let function = Function::parse(item).and_then(Function::kernel);
    Macros::finish(attribute, "#[kernel]", function)
}

/// Turns a function into one that kernels and other functions call.
#[proc_macro_attribute]
pub fn function(attribute: TokenStream, item: TokenStream) -> TokenStream {
    let function = Function::parse(item).and_then(Function::function);
    Macros::finish(attribute, "#[function]", function)
}

/// Makes a structure a type that buffers hold and kernels compute with.
#[proc_macro_derive(KernelType)]
pub fn kernel_type(item: TokenStream) -> TokenStream {
    Structure::parse(item).map(Structure::derive).unwrap_or_else(Error::into_tokens)
}

struct Macros;

impl Macros {
    /// The code that a macro made, or the mistake that it found.
    fn finish(attribute: TokenStream, name: &str, code: tokens::Result<TokenStream>) -> TokenStream {
        if let Some(argument) = attribute.into_iter().next() {
            return Error::new(argument.span(), format!("{name} takes no arguments")).into_tokens();
        }
        code.unwrap_or_else(Error::into_tokens)
    }
}
