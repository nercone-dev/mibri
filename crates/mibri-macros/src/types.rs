//! Types as kernels see them.

use proc_macro2::TokenStream;
use quote::quote;
use syn::Type;

/// Whether a field name selects components of a vector.
#[derive(PartialEq)]
pub enum Swizzle {
    None,
    /// Consecutive components, which can be assigned to.
    Place,
    Value,
}

impl Swizzle {
    /// The methods of `Vector` that choose components, besides consecutive
    /// ones. Other combinations of these letters are ordinary names.
    const VALUES: [&str; 24] = [
        "xz", "xw", "yw", "yx", "xx", "yy", "zx", "zy", "wz", "xzy", "yxz", "yzx", "zxy", "zyx", "xxx", "yyy", "zzz",
        "www", "xyzw", "wzyx", "zwxy", "bgr", "rgba", "bgra",
    ];

    pub fn of(name: &syn::Ident) -> Self {
        let name = name.to_string();
        if ["xyzw", "rgba"].iter().any(|all| name.len() < 4 && !name.is_empty() && all.contains(&name)) {
            Self::Place
        } else if Self::VALUES.contains(&&*name) {
            Self::Value
        } else {
            Self::None
        }
    }
}

/// The types of parameters and results.
pub struct Types;

impl Types {
    /// A type without what does not change it: parentheses, and the marks that
    /// `macro_rules!` leaves around a `$type:ty`.
    pub fn plain(ty: &Type) -> &Type {
        match ty {
            Type::Paren(paren) => Self::plain(&paren.elem),
            Type::Group(group) => Self::plain(&group.elem),
            ty => ty,
        }
    }

    /// Whether an annotation is about a value of the kernel.
    pub(super) fn is_kernel(ty: &Type) -> bool {
        match Self::plain(ty) {
            Type::Path(path) => !path
                .path
                .segments
                .last()
                .is_some_and(|s| ["usize", "isize", "String", "Vec", "Option"].iter().any(|n| s.ident == n)),
            _ => false,
        }
    }

    /// What a value of the type is inside a kernel.
    pub fn value(ty: &Type) -> TokenStream {
        match Self::plain(ty) {
            Type::Tuple(tuple) => {
                let elements = tuple.elems.iter().map(Self::value);
                quote!((#(#elements,)*))
            }
            ty => quote!(<#ty as ::mibri::kernel::KernelType>::Value),
        }
    }
}
