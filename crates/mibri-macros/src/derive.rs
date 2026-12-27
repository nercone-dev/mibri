use crate::body::Swizzle;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Error, Fields, Result};

pub fn expand(input: DeriveInput) -> Result<TokenStream> {
    let name = &input.ident;
    let fail = |message| Err(Error::new_spanned(name, message));
    let Data::Struct(data) = &input.data else { return fail("only a structure can be a KernelType") };
    let Fields::Named(fields) = &data.fields else { return fail("a KernelType needs named fields") };
    if fields.named.is_empty() {
        return fail("a KernelType needs a field");
    }
    if !input.generics.params.is_empty() {
        return fail("a KernelType cannot be generic");
    }
    let (mut is_c, mut is_packed) = (false, false);
    for attribute in input.attrs.iter().filter(|a| a.path().is_ident("repr")) {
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
    if is_packed {
        return fail("a KernelType cannot be packed: devices need aligned fields");
    }
    if !is_c {
        return fail("a KernelType must be `#[repr(C)]`: its layout is shared with the device");
    }
    let visibility = &input.vis;
    let (value, place) = (format_ident!("{name}Value"), format_ident!("{name}Place"));
    let field_names: Vec<_> = fields.named.iter().filter_map(|f| f.ident.as_ref()).collect();
    let types: Vec<_> = fields.named.iter().map(|f| &f.ty).collect();
    let field_visibilities: Vec<_> = fields.named.iter().map(|f| &f.vis).collect();
    let converters: Vec<_> = field_names.iter().map(|f| format_ident!("__value_{f}")).collect();
    // `value.x` is a call in a kernel, as for vectors, so fields with such
    // names need the method too.
    let component_like: Vec<_> = field_names
        .iter()
        .zip(&types)
        .zip(&field_visibilities)
        .filter(|((f, _), _)| Swizzle::of(f) != Swizzle::None)
        .collect();
    let accessors = component_like
        .iter()
        .map(|((f, ty), vis)| quote!(#vis fn #f(self) -> <#ty as ::mibri::kernel::KernelType>::Value { self.#f }));
    let place_accessors = component_like
        .iter()
        .map(|((f, ty), vis)| quote!(#vis fn #f(self) -> <#ty as ::mibri::kernel::KernelType>::Place { self.#f }));
    let value_doc = format!("A [`{name}`] inside a kernel.");
    let place_doc = format!("A variable or buffer element of the type [`{name}`] inside a kernel.");
    Ok(quote! {
        #[doc = #value_doc]
        #[allow(missing_docs)]
        #[derive(Clone, Copy, Debug)]
        #visibility struct #value {
            #(#field_visibilities #field_names: <#types as ::mibri::kernel::KernelType>::Value,)*
        }

        #[doc = #place_doc]
        #[allow(missing_docs)]
        #[derive(Clone, Copy, Debug)]
        #visibility struct #place {
            #(#field_visibilities #field_names: <#types as ::mibri::kernel::KernelType>::Place,)*
            #[doc(hidden)]
            __base: ::mibri::kernel::BaseOf<#name>,
        }

        #[allow(dead_code, missing_docs)]
        impl #value { #(#accessors)* }

        #[allow(dead_code, missing_docs)]
        impl #place { #(#place_accessors)* }

        #[allow(dead_code)]
        impl #name {
            #(
                #[doc(hidden)]
                #visibility fn #converters(
                    value: impl ::mibri::kernel::IntoValue<#types>,
                ) -> <#types as ::mibri::kernel::KernelType>::Value {
                    value.into_value()
                }
            )*
        }

        // (Always so if the host has 64 bits.)
        const _: () = assert!(
            ::core::mem::size_of::<#name>() as u32
                % <#name as ::mibri::kernel::KernelType>::ALIGN == 0
                #(&& ::core::mem::offset_of!(#name, #field_names) as u32
                    % <#types as ::mibri::kernel::KernelType>::ALIGN == 0)*,
            "devices need every field of a KernelType at a multiple of its size, and this processor does not: \
             put larger fields first, and fill the end",
        );

        const _: () = assert!(
            0 #(+ ::core::mem::size_of::<#types>())* == ::core::mem::size_of::<#name>(),
            "a KernelType cannot have padding: reorder its fields or add one for the gap",
        );

        // SAFETY: `repr(C)`, every field is plain data (checked below) and
        // there is no padding (checked above).
        unsafe impl ::mibri::bytemuck::Zeroable for #name {}
        // SAFETY: as above.
        unsafe impl ::mibri::bytemuck::Pod for #name {}

        const _: fn() = || {
            fn is_plain<T: ::mibri::bytemuck::Pod>() {}
            #(is_plain::<#types>();)*
        };

        // SAFETY: the leaves are those of the fields, in their order, which
        // lie where `repr(C)` puts them.
        unsafe impl ::mibri::kernel::KernelType for #name {
            const ALIGN: u32 = {
                let mut most = 1;
                #(
                    if <#types as ::mibri::kernel::KernelType>::ALIGN > most {
                        most = <#types as ::mibri::kernel::KernelType>::ALIGN;
                    }
                )*
                most
            };

            type Value = #value;
            type Place = #place;

            fn leaves(offset: u32, out: &mut ::std::vec::Vec<::mibri::kernel::Leaf>) {
                #(
                    <#types as ::mibri::kernel::KernelType>::leaves(
                        offset + ::core::mem::offset_of!(#name, #field_names) as u32,
                        out,
                    );
                )*
            }

            unsafe fn from_leaves(__leaves: &[::mibri::ir::ValueID]) -> #value {
                let mut __rest = __leaves;
                #(
                    let (__first, __others) =
                        __rest.split_at(<#types as ::mibri::kernel::KernelType>::leaf_count());
                    // SAFETY: these are the leaves of the field.
                    let #converters = unsafe { <#types as ::mibri::kernel::KernelType>::from_leaves(__first) };
                    __rest = __others;
                )*
                let _ = __rest;
                #value { #(#field_names: #converters),* }
            }

            fn to_leaves(value: &#value, out: &mut ::std::vec::Vec<::mibri::ir::ValueID>) {
                #(<#types as ::mibri::kernel::KernelType>::to_leaves(&value.#field_names, out);)*
            }

            unsafe fn place(__base: ::mibri::kernel::PlaceBase) -> #place {
                let mut __leaf = 0;
                #(
                    // SAFETY: the fields are parts of the structure.
                    let #converters = unsafe {
                        <#types as ::mibri::kernel::KernelType>::place(
                            __base.part(__leaf, ::core::mem::offset_of!(#name, #field_names) as u32),
                        )
                    };
                    __leaf += <#types as ::mibri::kernel::KernelType>::leaf_count();
                )*
                let _ = __leaf;
                // SAFETY: passed on to the caller.
                let __base = unsafe { ::mibri::kernel::BaseOf::new(__base) };
                #place { #(#field_names: #converters,)* __base }
            }

            fn constant(self) -> #value {
                #value { #(#field_names: ::mibri::kernel::KernelType::constant(self.#field_names)),* }
            }
        }

        // SAFETY: places are only made by `KernelType::place`.
        unsafe impl ::mibri::kernel::Variable for #place {
            type Type = #name;

            fn base(&self) -> ::mibri::kernel::PlaceBase {
                self.__base.get()
            }
        }

        impl ::mibri::kernel::IntoValue<#name> for #value {
            fn into_value(self) -> #value {
                self
            }
        }

        impl ::mibri::kernel::Staged for #value {
            type Type = #name;

            fn stage(self) -> #value {
                self
            }
        }

        impl ::mibri::kernel::Argument for #name {
            type Host<'a> = Self;

            fn bind(host: Self, invocation: &mut ::mibri::Invocation) {
                invocation.data(&host);
            }
        }
    })
}
