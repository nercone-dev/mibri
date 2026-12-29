//! `#[derive(KernelType)]`.

use crate::types::Swizzle;
use proc_macro2::{Ident, TokenStream};
use quote::{format_ident, quote};
use syn::ext::IdentExt;
use syn::{Attribute, Data, DeriveInput, Error, Field, Fields, Result, Type, Visibility};

/// A structure that kernels compute with.
pub struct Structure {
    visibility: Visibility,
    name: Ident,
    /// The structure of its values, and that of its places.
    value: Ident,
    place: Ident,
    // One of each for every field, in order.
    fields: Vec<Field>,
    names: Vec<Ident>,
    types: Vec<Type>,
    /// The functions that make a value of a field.
    converters: Vec<Ident>,
}

impl Structure {
    pub fn new(input: DeriveInput) -> Result<Self> {
        let name = input.ident;
        let fail = |message| Err(Error::new_spanned(&name, message));
        let Data::Struct(data) = input.data else { return fail("only a structure can be a KernelType") };
        let Fields::Named(fields) = data.fields else { return fail("a KernelType needs named fields") };
        if fields.named.is_empty() {
            return fail("a KernelType needs a field");
        }
        if !input.generics.params.is_empty() {
            return fail("a KernelType cannot be generic");
        }
        let (is_c, is_packed) = Self::layout_of(&input.attrs)?;
        if is_packed {
            return fail("a KernelType cannot be packed: devices need aligned fields");
        }
        if !is_c {
            return fail("a KernelType must be `#[repr(C)]`: its layout is shared with the device");
        }
        let fields: Vec<_> = fields.named.into_iter().collect();
        let names: Vec<_> = fields.iter().filter_map(|field| field.ident.clone()).collect();
        Ok(Self {
            visibility: input.vis,
            value: format_ident!("{name}Value"),
            place: format_ident!("{name}Place"),
            types: fields.iter().map(|field| field.ty.clone()).collect(),
            converters: names.iter().map(Self::converter).collect(),
            name,
            fields,
            names,
        })
    }

    /// The function of the structure that makes a value of its field `name`.
    pub fn converter(name: &Ident) -> Ident {
        format_ident!("__value_{}", name.unraw())
    }

    /// Whether the structure is `repr(C)`, and whether it is packed.
    fn layout_of(attributes: &[Attribute]) -> Result<(bool, bool)> {
        let (mut is_c, mut is_packed) = (false, false);
        for attribute in attributes.iter().filter(|a| a.path().is_ident("repr")) {
            attribute.parse_nested_meta(|meta| {
                is_c |= meta.path.is_ident("C");
                is_packed |= meta.path.is_ident("packed");
                if meta.input.peek(syn::token::Paren) {
                    let size;
                    syn::parenthesized!(size in meta.input);
                    size.parse::<TokenStream>()?;
                }
                Ok(())
            })?;
        }
        Ok((is_c, is_packed))
    }

    pub fn expand(&self) -> TokenStream {
        let parts =
            [self.companions(), self.accessors(), self.conversions(), self.layout(), self.kernel_type(), self.traits()];
        quote!(#(#parts)*)
    }

    /// What stands for the structure inside a kernel: its values and its places.
    fn companions(&self) -> TokenStream {
        let Self { visibility, name, value, place, names, types, .. } = self;
        let visibilities: Vec<_> = self.fields.iter().map(|field| &field.vis).collect();
        let value_doc = format!("A [`{name}`] inside a kernel.");
        let place_doc = format!("A variable or buffer element of the type [`{name}`] inside a kernel.");
        quote! {
            #[doc = #value_doc]
            #[allow(missing_docs)]
            #[derive(Clone, Copy, Debug)]
            #visibility struct #value {
                #(#visibilities #names: <#types as ::mibri::support::KernelType>::Value,)*
            }

            #[doc = #place_doc]
            #[allow(missing_docs)]
            #[derive(Clone, Copy, Debug)]
            #visibility struct #place {
                #(#visibilities #names: <#types as ::mibri::support::KernelType>::Place,)*
                #[doc(hidden)]
                __base: ::mibri::support::BaseOf<#name>,
            }
        }
    }

    /// `value.x` is a call in a kernel, as for vectors, so fields with such
    /// names need the method too.
    fn accessors(&self) -> TokenStream {
        let Self { value, place, .. } = self;
        let is_component = |field: &&Field| field.ident.as_ref().is_some_and(|name| Swizzle::of(name) != Swizzle::None);
        let fields: Vec<_> = self.fields.iter().filter(is_component).collect();
        let method = |result: &str| {
            let result = format_ident!("{result}");
            let methods = fields.iter().map(move |Field { vis, ident, ty, .. }| {
                quote!(#vis fn #ident(self) -> <#ty as ::mibri::support::KernelType>::#result { self.#ident })
            });
            quote!(#(#methods)*)
        };
        let (values, places) = (method("Value"), method("Place"));
        quote! {
            #[allow(dead_code, missing_docs)]
            impl #value { #values }

            #[allow(dead_code, missing_docs)]
            impl #place { #places }
        }
    }

    /// What the translation of `Name { field: value }` calls for each field.
    fn conversions(&self) -> TokenStream {
        let Self { visibility, name, types, converters, .. } = self;
        quote! {
            #[allow(dead_code)]
            impl #name {
                #(
                    #[doc(hidden)]
                    #visibility fn #converters(
                        value: impl ::mibri::support::IntoValue<#types>,
                    ) -> <#types as ::mibri::support::KernelType>::Value {
                        value.into_value()
                    }
                )*
            }
        }
    }

    /// Checks of what the host makes of the structure.
    fn layout(&self) -> TokenStream {
        let Self { name, names, types, .. } = self;
        quote! {
            // (Always so if the host has 64 bits.)
            const _: () = assert!(
                ::core::mem::size_of::<#name>() as u32
                    % <#name as ::mibri::support::KernelType>::ALIGN == 0
                    #(&& ::core::mem::offset_of!(#name, #names) as u32
                        % <#types as ::mibri::support::KernelType>::ALIGN == 0)*,
                "devices need every field of a KernelType at a multiple of its size, and this processor does not: \
                 put larger fields first, and fill the end",
            );

            const _: () = assert!(
                0 #(+ ::core::mem::size_of::<#types>())* == ::core::mem::size_of::<#name>(),
                "a KernelType cannot have padding: reorder its fields or add one for the gap",
            );

            // SAFETY: `repr(C)`, every field is plain data (checked below) and
            // there is no padding (checked above).
            unsafe impl ::mibri::support::Zeroable for #name {}
            // SAFETY: as above.
            unsafe impl ::mibri::support::Pod for #name {}

            const _: fn() = || {
                fn is_plain<T: ::mibri::support::Pod>() {}
                #(is_plain::<#types>();)*
            };
        }
    }

    fn kernel_type(&self) -> TokenStream {
        let Self { name, value, place, names, types, converters, .. } = self;
        quote! {
            // SAFETY: the leaves are those of the fields, in their order, which
            // lie where `repr(C)` puts them.
            unsafe impl ::mibri::support::KernelType for #name {
                const ALIGN: u32 = {
                    let mut most = 1;
                    #(
                        if <#types as ::mibri::support::KernelType>::ALIGN > most {
                            most = <#types as ::mibri::support::KernelType>::ALIGN;
                        }
                    )*
                    most
                };

                type Value = #value;
                type Place = #place;

                fn leaves(offset: u32, out: &mut ::std::vec::Vec<::mibri::support::Leaf>) {
                    #(
                        <#types as ::mibri::support::KernelType>::leaves(
                            offset + ::core::mem::offset_of!(#name, #names) as u32,
                            out,
                        );
                    )*
                }

                unsafe fn from_leaves(__leaves: &[::mibri::support::ValueID]) -> #value {
                    let mut __rest = __leaves;
                    #(
                        let (__first, __others) =
                            __rest.split_at(<#types as ::mibri::support::KernelType>::leaf_count());
                        // SAFETY: these are the leaves of the field.
                        let #converters = unsafe { <#types as ::mibri::support::KernelType>::from_leaves(__first) };
                        __rest = __others;
                    )*
                    let _ = __rest;
                    #value { #(#names: #converters),* }
                }

                fn to_leaves(value: &#value, out: &mut ::std::vec::Vec<::mibri::support::ValueID>) {
                    #(<#types as ::mibri::support::KernelType>::to_leaves(&value.#names, out);)*
                }

                unsafe fn place(__base: ::mibri::support::PlaceBase) -> #place {
                    let mut __leaf = 0;
                    #(
                        // SAFETY: the fields are parts of the structure.
                        let #converters = unsafe {
                            <#types as ::mibri::support::KernelType>::place(
                                __base.part(__leaf, ::core::mem::offset_of!(#name, #names) as u32),
                            )
                        };
                        __leaf += <#types as ::mibri::support::KernelType>::leaf_count();
                    )*
                    let _ = __leaf;
                    // SAFETY: passed on to the caller.
                    let __base = unsafe { ::mibri::support::BaseOf::new(__base) };
                    #place { #(#names: #converters,)* __base }
                }

                fn constant(self) -> #value {
                    #value { #(#names: ::mibri::support::KernelType::constant(self.#names)),* }
                }
            }
        }
    }

    /// The other traits of the structure and its companions.
    fn traits(&self) -> TokenStream {
        let Self { name, value, place, .. } = self;
        quote! {
            // SAFETY: places are only made by `KernelType::place`.
            unsafe impl ::mibri::support::Variable for #place {
                type Type = #name;

                fn base(&self) -> ::mibri::support::PlaceBase {
                    self.__base.get()
                }
            }

            impl ::mibri::support::IntoValue<#name> for #value {
                fn into_value(self) -> #value {
                    self
                }
            }

            impl ::mibri::support::Staged for #value {
                type Type = #name;

                fn stage(self) -> #value {
                    self
                }
            }

            impl ::mibri::support::Argument for #name {
                type Host<'a> = Self;

                fn bind(host: Self, invocation: &mut ::mibri::support::Invocation) {
                    invocation.data(&host);
                }
            }
        }
    }
}
