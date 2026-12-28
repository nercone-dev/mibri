use crate::body::{Return, Translator, Types};
use proc_macro2::{Ident, Span, TokenStream};
use quote::{quote, quote_spanned};
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
use syn::{Attribute, Error, Expr, FnArg, ItemFn, Pat, Result, ReturnType, Type};

#[derive(Clone, Copy, PartialEq)]
pub enum Stage {
    Compute,
    Vertex,
    Fragment,
}

/// `workgroup = ...`
#[derive(Default)]
pub struct KernelAttributes {
    workgroup: Option<Expr>,
}

impl Parse for KernelAttributes {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut attributes = Self::default();
        while !input.is_empty() {
            let name: syn::Ident = input.parse()?;
            if name != "workgroup" {
                return Err(Error::new(name.span(), "expected `workgroup = size`"));
            }
            input.parse::<syn::Token![=]>()?;
            if attributes.workgroup.replace(input.parse()?).is_some() {
                return Err(Error::new(name.span(), "`workgroup` is given twice"));
            }
            if !input.is_empty() {
                input.parse::<syn::Token![,]>()?;
            }
        }
        Ok(attributes)
    }
}

/// A kernel or shader: becomes a function that takes the arguments on the host
/// and gives an `Invocation`.
pub struct Entry {
    stage: Stage,
    attributes: KernelAttributes,
    function: ItemFn,
}

struct Marker;

impl Marker {
    fn has(attributes: &[Attribute], name: &str) -> bool {
        attributes.iter().any(|a| a.path().is_ident(name))
    }

    /// Refuses the attributes of a parameter that mean nothing: a mistake in
    /// `#[constant]` would be silent otherwise.
    fn check(attributes: &[Attribute]) -> Result<()> {
        let known = |a: &&Attribute| ["constant", "input", "allow", "expect"].iter().any(|n| a.path().is_ident(n));
        if let Some(unknown) = attributes.iter().find(|a| !known(a)) {
            return Err(Error::new(unknown.span(), "this attribute has no meaning on a parameter"));
        }
        let marks = attributes.iter().filter(|a| a.path().is_ident("constant") || a.path().is_ident("input"));
        marks.into_iter().try_for_each(|mark| mark.meta.require_path_only().map(|_| ()))
    }
}

impl Entry {
    pub fn new(stage: Stage, attributes: KernelAttributes, function: ItemFn) -> Result<Self> {
        let signature = &function.sig;
        if signature.asyncness.is_some()
            || signature.constness.is_some()
            || !matches!(signature.safety, syn::Safety::Default)
            || signature.abi.is_some()
        {
            return Err(Error::new(signature.span(), "a kernel is a plain function"));
        }
        if stage == Stage::Compute && !matches!(signature.output, ReturnType::Default) {
            return Err(Error::new(
                signature.output.span(),
                "a kernel gives its results through `&mut [T]` parameters",
            ));
        }
        if stage == Stage::Vertex && matches!(signature.output, ReturnType::Default) {
            return Err(Error::new(signature.span(), "a vertex shader gives a position"));
        }
        Ok(Self { stage, attributes, function })
    }

    pub fn expand(self) -> Result<TokenStream> {
        let ItemFn { attrs, vis, sig, block, .. } = &self.function;
        let name = &sig.ident;
        // Names of the user must not meet it.
        let invocation = Ident::new("invocation", Span::mixed_site());
        let (mut arguments, mut buffers) = (0usize, 0usize);
        let mut parameters = TokenStream::new();
        let mut keys = TokenStream::new();
        let mut bindings = TokenStream::new();
        let mut declarations = TokenStream::new();
        let returns = if self.stage == Stage::Compute { Return::Kernel } else { Return::Shader };
        let mut translator = Translator::new(returns);
        // The type of the body's closure tells apart what types and constants
        // the kernel is generic over, so they are no part of the key's text.
        if let Some(lifetime) = sig.generics.lifetimes().next() {
            return Err(Error::new(lifetime.span(), "a kernel has no lifetimes"));
        }
        for input in &sig.inputs {
            let FnArg::Typed(input) = input else {
                return Err(Error::new(input.span(), "a kernel is not a method"));
            };
            let Pat::Ident(pattern) = &*input.pat else {
                return Err(Error::new(input.pat.span(), "a parameter of a kernel needs a plain name"));
            };
            let (ident, ty) = (&pattern.ident, Types::plain(&input.ty));
            let span = input.span();
            Marker::check(&input.attrs)?;
            if Marker::has(&input.attrs, "constant") {
                parameters.extend(quote!(#ident: #ty,));
                keys.extend(quote!(#invocation.constant(&#ident);));
                // The body may run again, for another device.
                declarations.extend(quote! {
                    #[allow(unused_variables)]
                    let #ident = ::core::clone::Clone::clone(&#ident);
                });
                continue;
            }
            if Marker::has(&input.attrs, "input") {
                if self.stage != Stage::Fragment {
                    return Err(Error::new(span, "only a fragment shader has an `#[input]`"));
                }
                declarations.extend(quote!(let #ident = ::mibri::kernel::Shader::input::<#ty>();));
                continue;
            }
            arguments += 1;
            if let Type::Reference(reference) = ty {
                buffers += 1;
                let Type::Slice(slice) = &*reference.elem else {
                    return Err(Error::new(ty.span(), "a parameter is a `&[T]`, a `&mut [T]` or a plain value"));
                };
                let element = &slice.elem;
                let access = if reference.mutability.is_some() { quote!(ReadWrite) } else { quote!(Read) };
                parameters.extend(quote_spanned!(span=> #ident: &::mibri::Buffer<#element>,));
                bindings.extend(quote!(#invocation.buffer(#ident, ::mibri::ir::Access::#access);));
                if reference.mutability.is_none() {
                    translator.declare_read_only(ident);
                }
                declarations.extend(
                    quote!(let #ident = ::mibri::kernel::View::<#element>::parameter(::mibri::ir::Access::#access);),
                );
            } else {
                parameters.extend(quote_spanned!(span=> #ident: <#ty as ::mibri::kernel::Argument>::Host<'_>,));
                bindings.extend(quote!(<#ty as ::mibri::kernel::Argument>::bind(#ident, &mut #invocation);));
                declarations.extend(quote!(let #ident = ::mibri::kernel::Shader::argument::<#ty>();));
            }
            if pattern.mutability.is_some() {
                translator.declare_variable(ident);
                declarations.extend(quote!(let #ident = ::mibri::kernel::Flow::variable(#ident);));
            }
        }
        let body = translator.block(block)?;
        let finish = match (&self.stage, &sig.output) {
            (Stage::Vertex, ReturnType::Type(_, ty)) => {
                let ty = Types::value(ty);
                quote!(let __output: #ty = { #body }; ::mibri::kernel::VertexOutput::finish(__output);)
            }
            (Stage::Fragment, ReturnType::Type(_, ty)) => {
                let ty = Types::value(ty);
                quote!(let __output: #ty = { #body }; ::mibri::kernel::Colors::finish(__output);)
            }
            _ => quote!(let () = { #body };),
        };
        let stage = match self.stage {
            Stage::Compute => quote!(Compute),
            Stage::Vertex => quote!(Vertex),
            Stage::Fragment => quote!(Fragment),
        };
        let workgroup = match &self.attributes.workgroup {
            Some(size) => quote!(#invocation.workgroup(#size);),
            None => TokenStream::new(),
        };
        let generics = &sig.generics;
        let (_, _, conditions) = generics.split_for_impl();
        let text = name.to_string();
        let describe = if keys.is_empty() {
            quote!(#invocation.static_body(&move || { #declarations #finish });)
        } else {
            quote!(#invocation.body(move || { #declarations #finish });)
        };
        let lints = quote!(clippy::let_unit_value, clippy::redundant_locals, clippy::clone_on_copy, unused_braces);
        Ok(quote! {
            #(#attrs)*
            #[allow(#lints, unused_parens, clippy::too_many_arguments)]
            #vis fn #name #generics(#parameters) -> ::mibri::Invocation #conditions {
                let mut #invocation = ::mibri::Invocation::with_arguments(
                    ::mibri::ir::Stage::#stage,
                    #text,
                    concat!(module_path!(), " ", file!(), ":", line!(), ":", column!()),
                    #arguments,
                    #buffers,
                );
                #keys
                #workgroup
                #bindings
                #describe
                #invocation
            }
        })
    }
}

pub fn expand_function(function: syn::ImplItemFn) -> Result<TokenStream> {
    let syn::ImplItemFn { attrs, vis, sig, block, .. } = &function;
    if sig.asyncness.is_some() || sig.constness.is_some() || sig.abi.is_some() {
        return Err(Error::new(sig.span(), "a function of a kernel is a plain or `unsafe` function"));
    }
    let safety = &sig.safety;
    let result = Translator::result();
    let has_result = matches!(sig.output, ReturnType::Type(..));
    let mut translator = Translator::new(if has_result { Return::Function } else { Return::Procedure });
    let mut parameters = TokenStream::new();
    let mut declarations = TokenStream::new();
    for input in &sig.inputs {
        let FnArg::Typed(input) = input else {
            parameters.extend(quote!(#input,));
            continue;
        };
        let (pattern, ty) = (&input.pat, Types::plain(&input.ty));
        Marker::check(&input.attrs)?;
        if Marker::has(&input.attrs, "input") {
            return Err(Error::new(input.span(), "only a fragment shader has an `#[input]`"));
        }
        let Pat::Ident(name) = &**pattern else {
            return Err(Error::new(pattern.span(), "a parameter needs a plain name"));
        };
        let ident = &name.ident;
        if Marker::has(&input.attrs, "constant") || matches!(ty, Type::ImplTrait(_)) {
            parameters.extend(quote!(#ident: #ty,));
            continue;
        }
        match ty {
            Type::Reference(reference) => match (&*reference.elem, reference.mutability.is_some()) {
                (Type::Slice(slice), is_mutable) => {
                    let element = &slice.elem;
                    parameters.extend(quote!(#ident: ::mibri::kernel::View<#element>,));
                    if !is_mutable {
                        translator.declare_read_only(ident);
                    }
                }
                (ty, true) => {
                    parameters.extend(quote!(#ident: <#ty as ::mibri::kernel::KernelType>::Place,));
                    translator.declare_variable(ident);
                }
                (ty, false) => {
                    let ty = Types::value(ty);
                    parameters.extend(quote!(#ident: #ty,));
                }
            },
            Type::Tuple(_) => {
                let ty = Types::value(ty);
                parameters.extend(quote!(#ident: #ty,));
            }
            ty => {
                parameters.extend(quote!(#ident: impl ::mibri::kernel::IntoValue<#ty>,));
                declarations.extend(quote!(let #ident = ::mibri::kernel::IntoValue::<#ty>::into_value(#ident);));
            }
        }
        if name.mutability.is_some() {
            translator.declare_variable(ident);
            declarations.extend(quote!(let #ident = ::mibri::kernel::Flow::variable(#ident);));
        }
    }
    let body = translator.block(block)?;
    let leaves = Translator::block_leaves(block);
    let (output, body) = match &sig.output {
        ReturnType::Default if translator.returned => {
            (TokenStream::new(), quote!(::mibri::kernel::Flow::procedure(|| { #body });))
        }
        ReturnType::Default => (TokenStream::new(), quote!(let () = { #body };)),
        ReturnType::Type(_, ty) => {
            let value = Types::value(ty);
            let is_tuple = matches!(&**ty, Type::Tuple(_));
            if is_tuple && translator.returned {
                return Err(Error::new(ty.span(), "a function with `return` in it gives one value, not a tuple"));
            }
            let body = if is_tuple {
                quote!({ #body })
            } else if leaves && translator.returned {
                // `return` set the result, so the one at the end is not used.
                quote!(::mibri::kernel::Flow::function::<#ty>(|#result| {
                    let () = { #body };
                    ::mibri::kernel::Variable::get(&#result)
                }))
            } else if translator.returned {
                quote!(::mibri::kernel::Flow::function::<#ty>(|#result| {
                    ::mibri::kernel::IntoValue::<#ty>::into_value({ #body })
                }))
            } else {
                quote!(::mibri::kernel::IntoValue::<#ty>::into_value({ #body }))
            };
            (quote!(-> #value), body)
        }
    };
    let (name, generics) = (&sig.ident, &sig.generics);
    let (_, _, conditions) = generics.split_for_impl();
    Ok(quote! {
        #(#attrs)*
        #[allow(clippy::let_unit_value, clippy::redundant_locals, unused_braces, unused_parens, clippy::too_many_arguments)]
        #vis #safety fn #name #generics(#parameters) #output #conditions {
            let _entered = ::mibri::kernel::Flow::enter();
            #declarations
            #body
        }
    })
}
