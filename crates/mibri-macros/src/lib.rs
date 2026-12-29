//! The macros of [Mibri](https://github.com/nercone-dev/mibri). Use them
//! through the `mibri` crate, which exports them.
//!
//! `entry` and `function` write the functions, `parameter` and `types` what their signatures
//! become, and `body` translates what is inside of them. `derive` makes structures known to
//! kernels. All that is written names nothing but `::mibri::support`.

mod arguments;
mod body;
mod derive;
mod entry;
mod function;
mod parameter;
mod types;

use arguments::{KernelArguments, NoArguments};
use derive::Structure;
use entry::{Entry, Stage};
use function::Function;
use proc_macro::TokenStream;
use syn::{DeriveInput, Error, ImplItemFn, ItemFn, parse_macro_input};

/// Makes a compute kernel of a function.
///
/// `#[kernel]`, `#[kernel(workgroup = 64)]` or `#[kernel(workgroup = [8, 8])]`.
/// The size may use the function's `#[constant]` parameters.
#[proc_macro_attribute]
pub fn kernel(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let arguments = parse_macro_input!(attributes as KernelArguments);
    let function = parse_macro_input!(item as ItemFn);
    Entry { stage: Stage::Compute, arguments, function }.expand().unwrap_or_else(Error::into_compile_error).into()
}

/// Makes a vertex shader of a function that gives a clip-space position
/// (`Float4`), or a tuple of one and a value for the fragment shader.
#[proc_macro_attribute]
pub fn vertex(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let NoArguments = parse_macro_input!(attributes as NoArguments);
    let function = parse_macro_input!(item as ItemFn);
    let entry = Entry { stage: Stage::Vertex, arguments: KernelArguments::default(), function };
    entry.expand().unwrap_or_else(Error::into_compile_error).into()
}

/// Makes a fragment shader of a function that gives a colour (`Float4`), or a
/// tuple of one per target. A parameter marked `#[input]` is what the vertex
/// shader gave, interpolated.
#[proc_macro_attribute]
pub fn fragment(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let NoArguments = parse_macro_input!(attributes as NoArguments);
    let function = parse_macro_input!(item as ItemFn);
    let entry = Entry { stage: Stage::Fragment, arguments: KernelArguments::default(), function };
    entry.expand().unwrap_or_else(Error::into_compile_error).into()
}

/// Makes a function that kernels, shaders and other such functions can call.
#[proc_macro_attribute]
pub fn function(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let NoArguments = parse_macro_input!(attributes as NoArguments);
    let function = parse_macro_input!(item as ImplItemFn);
    Function(function).expand().unwrap_or_else(Error::into_compile_error).into()
}

/// Lets kernels compute with a structure. It must be `#[repr(C)]`, its fields
/// must have kernel types, and it must have no padding.
#[proc_macro_derive(KernelType)]
pub fn kernel_type(item: TokenStream) -> TokenStream {
    let input = parse_macro_input!(item as DeriveInput);
    let structure = Structure::new(input);
    structure.map(|structure| structure.expand()).unwrap_or_else(Error::into_compile_error).into()
}
