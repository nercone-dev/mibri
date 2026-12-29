//! Kernels and shaders: the functions that a device starts at.

use crate::arguments::KernelArguments;
use crate::body::{Name, Return, Translator};
use crate::parameter::Parameter;
use crate::types::Types;
use proc_macro2::{Ident, Span, TokenStream};
use quote::{quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Error, FnArg, ItemFn, Result, ReturnType, Safety, Signature, Type};

#[derive(Clone, Copy, PartialEq)]
pub enum Stage {
    Compute,
    Vertex,
    Fragment,
}

/// A kernel or shader. It becomes a function that takes the arguments on the host
/// and gives an `Invocation`.
pub struct Entry {
    pub stage: Stage,
    pub arguments: KernelArguments,
    pub function: ItemFn,
}

impl Entry {
    pub fn expand(self) -> Result<TokenStream> {
        let ItemFn { attrs, vis, sig, block, .. } = &self.function;
        self.check(sig)?;
        let mut translator =
            Translator::new(if self.stage == Stage::Compute { Return::Kernel } else { Return::Shader });
        let mut host = Host::new();
        for input in &sig.inputs {
            let FnArg::Typed(input) = input else {
                return Err(Error::new(input.span(), "a kernel is not a method"));
            };
            let parameter = Parameter::new(input, "a parameter of a kernel needs a plain name")?;
            host.add(&parameter, self.stage, &mut translator)?;
        }
        let body = translator.block(block)?;
        let body = self.finish(body);
        let Host { invocation, arguments, buffers, parameters, keys, bindings, declarations } = &host;
        // Without constants the body captures nothing, and no copy of it has to be kept.
        let describe = if keys.is_empty() {
            quote!(#invocation.static_body(&move || { #declarations #body });)
        } else {
            quote!(#invocation.body(move || { #declarations #body });)
        };
        let stage = match self.stage {
            Stage::Compute => quote!(Compute),
            Stage::Vertex => quote!(Vertex),
            Stage::Fragment => quote!(Fragment),
        };
        let workgroup = self.arguments.workgroup.iter();
        let (name, generics) = (&sig.ident, &sig.generics);
        let (text, conditions) = (name.to_string(), &generics.where_clause);
        let lints = quote!(clippy::let_unit_value, clippy::redundant_locals, clippy::clone_on_copy, unused_braces);
        Ok(quote! {
            #(#attrs)*
            #[allow(#lints, unused_parens, clippy::too_many_arguments)]
            #vis fn #name #generics(#parameters) -> ::mibri::support::Invocation #conditions {
                let mut #invocation = ::mibri::support::Invocation::with_arguments(
                    ::mibri::support::Stage::#stage,
                    #text,
                    concat!(module_path!(), " ", file!(), ":", line!(), ":", column!()),
                    #arguments,
                    #buffers,
                );
                #keys
                #(#invocation.workgroup(#workgroup);)*
                #bindings
                #describe
                #invocation
            }
        })
    }

    fn check(&self, signature: &Signature) -> Result<()> {
        let Signature { constness, asyncness, safety, abi, output, .. } = signature;
        if asyncness.is_some() || constness.is_some() || !matches!(safety, Safety::Default) || abi.is_some() {
            return Err(Error::new(signature.span(), "a kernel is a plain function"));
        }
        let has_result = !matches!(output, ReturnType::Default);
        if self.stage == Stage::Compute && has_result {
            return Err(Error::new(output.span(), "a kernel gives its results through `&mut [T]` parameters"));
        }
        if self.stage == Stage::Vertex && !has_result {
            return Err(Error::new(signature.span(), "a vertex shader gives a position"));
        }
        // The type of the body's closure tells apart what types and constants
        // the kernel is generic over, so they are no part of the key's text.
        match signature.generics.lifetimes().next() {
            Some(lifetime) => Err(Error::new(lifetime.span(), "a kernel has no lifetimes")),
            None => Ok(()),
        }
    }

    /// The body, whose result goes to the next step of rendering.
    fn finish(&self, body: TokenStream) -> TokenStream {
        let ReturnType::Type(_, ty) = &self.function.sig.output else { return quote!(let () = { #body };) };
        let output = if self.stage == Stage::Vertex { quote!(VertexOutput) } else { quote!(FragmentOutput) };
        let ty = Types::value(ty);
        quote!(let __output: #ty = { #body }; ::mibri::support::#output::finish(__output);)
    }
}

/// What the parameters become: the function on the host, and the first lines of the body.
struct Host {
    /// The variable of the `Invocation`, which names of the user cannot meet.
    invocation: Ident,
    /// How many arguments there are, and how many of them are buffers.
    arguments: usize,
    buffers: usize,
    parameters: TokenStream,
    /// Constants, by which kernels are told apart.
    keys: TokenStream,
    /// The arguments given to the invocation.
    bindings: TokenStream,
    /// The arguments taken again, in the body.
    declarations: TokenStream,
}

impl Host {
    fn new() -> Self {
        Self {
            invocation: Ident::new("invocation", Span::mixed_site()),
            arguments: 0,
            buffers: 0,
            parameters: TokenStream::new(),
            keys: TokenStream::new(),
            bindings: TokenStream::new(),
            declarations: TokenStream::new(),
        }
    }

    fn add(&mut self, parameter: &Parameter, stage: Stage, translator: &mut Translator) -> Result<()> {
        if parameter.is_constant {
            self.constant(parameter);
        } else if !parameter.is_input {
            self.argument(parameter, translator)?;
        } else if stage == Stage::Fragment {
            let Parameter { name, ty, .. } = parameter;
            self.declarations.extend(quote!(let #name = ::mibri::support::Shader::input::<#ty>();));
        } else {
            return Err(Error::new(parameter.span, "only a fragment shader has an `#[input]`"));
        }
        Ok(())
    }

    fn constant(&mut self, parameter: &Parameter) {
        let (invocation, Parameter { name, ty, .. }) = (&self.invocation, parameter);
        self.parameters.extend(quote!(#name: #ty,));
        self.keys.extend(quote!(#invocation.constant(&#name);));
        // The body may run again, for another device.
        self.declarations.extend(quote! {
            #[allow(unused_variables)]
            let #name = ::core::clone::Clone::clone(&#name);
        });
    }

    fn argument(&mut self, parameter: &Parameter, translator: &mut Translator) -> Result<()> {
        let (invocation, Parameter { span, name, ty, .. }) = (&self.invocation, parameter);
        self.arguments += 1;
        if let Type::Reference(reference) = ty {
            let Type::Slice(slice) = &*reference.elem else {
                return Err(Error::new(ty.span(), "a parameter is a `&[T]`, a `&mut [T]` or a plain value"));
            };
            let element = &slice.elem;
            let access = if reference.mutability.is_some() {
                quote!(::mibri::support::Access::ReadWrite)
            } else {
                translator.declare(name, Name::ReadOnly);
                quote!(::mibri::support::Access::Read)
            };
            self.buffers += 1;
            self.parameters.extend(quote_spanned!(*span=> #name: &::mibri::support::Buffer<#element>,));
            self.bindings.extend(quote!(#invocation.buffer(#name, #access);));
            self.declarations.extend(quote!(let #name = ::mibri::support::View::<#element>::parameter(#access);));
        } else {
            let argument = quote!(<#ty as ::mibri::support::Argument>);
            self.parameters.extend(quote_spanned!(*span=> #name: <#ty as ::mibri::support::Argument>::Host<'_>,));
            self.bindings.extend(quote!(#argument::bind(#name, &mut #invocation);));
            self.declarations.extend(quote!(let #name = #argument::parameter();));
        }
        self.declarations.extend(parameter.variable(translator));
        Ok(())
    }
}
