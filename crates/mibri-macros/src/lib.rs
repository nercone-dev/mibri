//! The macros of [Mibri](https://github.com/nercone-dev/mibri). Use them
//! through the `mibri` crate, which exports them.

mod body;
mod derive;
mod entry;

use proc_macro::TokenStream;
use syn::{DeriveInput, ItemFn, parse_macro_input};

/// Makes a compute kernel of a function.
///
/// `#[kernel]`, `#[kernel(workgroup = 64)]` or `#[kernel(workgroup = [8, 8])]`.
/// The size may use the function's `#[constant]` parameters.
#[proc_macro_attribute]
pub fn kernel(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let attributes = parse_macro_input!(attributes as entry::KernelAttributes);
    let function = parse_macro_input!(item as ItemFn);
    entry::Entry::new(entry::Stage::Compute, attributes, function)
        .and_then(entry::Entry::expand)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// What an attribute without arguments is given.
struct NoArguments;

impl syn::parse::Parse for NoArguments {
    fn parse(input: syn::parse::ParseStream) -> syn::Result<Self> {
        if input.is_empty() { Ok(Self) } else { Err(input.error("this attribute takes no arguments")) }
    }
}

/// Makes a vertex shader of a function that gives a clip-space position
/// (`Float4`), or a tuple of one and a value for the fragment shader.
#[proc_macro_attribute]
pub fn vertex(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let NoArguments = parse_macro_input!(attributes as NoArguments);
    let function = parse_macro_input!(item as ItemFn);
    entry::Entry::new(entry::Stage::Vertex, entry::KernelAttributes::default(), function)
        .and_then(entry::Entry::expand)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Makes a fragment shader of a function that gives a colour (`Float4`), or a
/// tuple of one per target. A parameter marked `#[input]` is what the vertex
/// shader gave, interpolated.
#[proc_macro_attribute]
pub fn fragment(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let NoArguments = parse_macro_input!(attributes as NoArguments);
    let function = parse_macro_input!(item as ItemFn);
    entry::Entry::new(entry::Stage::Fragment, entry::KernelAttributes::default(), function)
        .and_then(entry::Entry::expand)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Makes a function that kernels, shaders and other such functions can call.
#[proc_macro_attribute]
pub fn function(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let NoArguments = parse_macro_input!(attributes as NoArguments);
    let function = parse_macro_input!(item as syn::ImplItemFn);
    entry::expand_function(function).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// Lets kernels compute with a structure. It must be `#[repr(C)]`, its fields
/// must have kernel types, and it must have no padding.
#[proc_macro_derive(KernelType)]
pub fn kernel_type(item: TokenStream) -> TokenStream {
    let input = parse_macro_input!(item as DeriveInput);
    derive::expand(input).unwrap_or_else(syn::Error::into_compile_error).into()
}
