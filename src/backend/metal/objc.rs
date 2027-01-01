//! The runtime of Objective-C, which Metal is spoken to through.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> *mut c_void;
    fn sel_registerName(name: *const c_char) -> *const c_void;
    /// Has the type of the method that it calls, which the caller knows.
    fn objc_msgSend();
    fn objc_retain(object: *mut c_void) -> *mut c_void;
    fn objc_release(object: *mut c_void);
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

/// What a message can give: nothing, a number or a pointer.
///
/// Structures are left out. Some processors give them back in another way, which
/// has a function of its own.
pub trait Reply {}

impl Reply for () {}
impl Reply for u8 {}
impl Reply for usize {}
impl Reply for u64 {}
impl Reply for isize {}
impl Reply for *mut c_void {}
impl Reply for *const c_char {}

/// The arguments of a message: a tuple of what C can pass.
pub trait Arguments {
    /// Sends `selector` with these arguments to `receiver`.
    ///
    /// # Safety
    ///
    /// `receiver` is an object or a class whose method for `selector` takes
    /// arguments of exactly these types and gives an `R`. Everything else that the
    /// method asks of its caller holds.
    unsafe fn send<R: Reply>(self, receiver: *mut c_void, selector: &CStr) -> R;
}

macro_rules! arguments {
    ($($name:ident)*) => {
        impl<$($name),*> Arguments for ($($name,)*) {
            #[allow(non_snake_case)]
            unsafe fn send<R: Reply>(self, receiver: *mut c_void, selector: &CStr) -> R {
                let ($($name,)*) = self;
                type Method<$($name,)* R> = unsafe extern "C" fn(*mut c_void, *const c_void $(, $name)*) -> R;
                // SAFETY: `objc_msgSend` jumps to the method and leaves all
                // arguments where they are, so it has the type of the method, which
                // the caller vouches for. The name ends with zero.
                unsafe {
                    let method: Method<$($name,)* R> = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                    method(receiver, sel_registerName(selector.as_ptr()) $(, $name)*)
                }
            }
        }
    };
}

arguments!();
arguments!(A);
arguments!(A B);
arguments!(A B C);
arguments!(A B C D);
arguments!(A B C D E F G H I);

/// An object of Objective-C, of which this holds one reference.
///
/// It is bound to its thread. A type that wraps an object which Apple lets several
/// threads use says so itself.
#[derive(Debug)]
pub struct Object(NonNull<c_void>);

impl Object {
    /// Takes over a reference that the caller holds: what `alloc`, `new...` and
    /// `copy...` give, and functions with `Create` or `Copy` in their names.
    ///
    /// # Safety
    ///
    /// `pointer` is null, or an object with a reference that nothing else gives up.
    pub unsafe fn owned(pointer: *mut c_void) -> Option<Self> {
        NonNull::new(pointer).map(Self)
    }

    /// Takes a reference of its own to an object that something else holds: what
    /// all other messages give.
    ///
    /// # Safety
    ///
    /// `pointer` is null, or an object that is alive.
    pub unsafe fn shared(pointer: *mut c_void) -> Option<Self> {
        let object = NonNull::new(pointer)?;
        // SAFETY: the object is alive, so it can be given another reference.
        unsafe { objc_retain(object.as_ptr()) };
        Some(Self(object))
    }

    /// A class by its name, to send messages to. Classes are never freed.
    pub fn class(name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: the name ends with zero.
        NonNull::new(unsafe { objc_getClass(name.as_ptr()) })
    }

    /// Sends a message without arguments to a class.
    ///
    /// # Safety
    ///
    /// As [`Arguments::send`].
    pub unsafe fn ask<R: Reply>(class: NonNull<c_void>, selector: &CStr) -> R {
        // SAFETY: the caller's promise.
        unsafe { Self::ask_with(class, selector, ()) }
    }

    /// Sends a message to a class.
    ///
    /// # Safety
    ///
    /// As [`Arguments::send`].
    pub unsafe fn ask_with<R: Reply>(class: NonNull<c_void>, selector: &CStr, arguments: impl Arguments) -> R {
        // SAFETY: the caller's promise.
        unsafe { arguments.send(class.as_ptr(), selector) }
    }

    /// Sets up an object that `alloc` gave.
    ///
    /// # Safety
    ///
    /// `empty` comes from `alloc` and was not set up yet, and its class has this
    /// method, which starts with `init`.
    pub unsafe fn initialized(empty: *mut c_void, selector: &CStr, arguments: impl Arguments) -> Option<Self> {
        // SAFETY: the caller's promise. Such a method takes over the reference of
        // `alloc`, and gives one that belongs to the caller, or null.
        unsafe { Self::owned(arguments.send(empty, selector)) }
    }

    /// A new object of a class, which need not exist.
    pub fn new(class: &CStr) -> Option<Self> {
        let class = Self::class(class)?;
        // SAFETY: every class of Foundation takes `new` without arguments, and
        // gives an object whose reference belongs to the caller.
        unsafe { Self::owned(().send(class.as_ptr(), c"new")) }
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    /// Sends a message.
    ///
    /// # Safety
    ///
    /// As [`Arguments::send`], and the object takes this message on this thread at
    /// this time.
    pub unsafe fn send<R: Reply>(&self, selector: &CStr, arguments: impl Arguments) -> R {
        // SAFETY: the caller's promise.
        unsafe { arguments.send(self.as_ptr(), selector) }
    }

    /// Sends a message that gives an object which the caller owns (`new...`).
    ///
    /// # Safety
    ///
    /// As [`Object::send`].
    pub unsafe fn send_for_owned(&self, selector: &CStr, arguments: impl Arguments) -> Option<Self> {
        // SAFETY: the caller's promise; such a method gives null or its reference.
        unsafe { Self::owned(self.send(selector, arguments)) }
    }

    /// Sends a message that gives an object which something else holds.
    ///
    /// # Safety
    ///
    /// As [`Object::send`].
    pub unsafe fn send_for_shared(&self, selector: &CStr, arguments: impl Arguments) -> Option<Self> {
        // SAFETY: the caller's promise; what such a method gives is alive at least
        // until the pool of this thread is emptied.
        unsafe { Self::shared(self.send(selector, arguments)) }
    }

    /// Whether the object has a method.
    pub fn responds_to(&self, selector: &CStr) -> bool {
        // SAFETY: every object takes `respondsToSelector:` with a selector, and
        // gives a `BOOL`, which is one byte.
        let answer: u8 = unsafe { self.send(c"respondsToSelector:", (sel_registerName(selector.as_ptr()),)) };
        answer != 0
    }
}

impl Clone for Object {
    fn clone(&self) -> Self {
        // SAFETY: the object is alive, because this holds a reference.
        unsafe { objc_retain(self.as_ptr()) };
        Self(self.0)
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: this gives up the one reference that it holds.
        unsafe { objc_release(self.as_ptr()) };
    }
}

/// The strings of Foundation.
#[derive(Debug)]
pub struct Text;

impl Text {
    /// `NSUTF8StringEncoding`.
    const UTF8: usize = 4;

    /// An `NSString` with a copy of `text`.
    pub fn object(text: &str) -> Option<Object> {
        let class = Object::class(c"NSString")?;
        // SAFETY: `alloc` gives an object that `initWithBytes:length:encoding:`
        // takes over, with as many bytes as it is told, which it copies. What that
        // gives belongs to the caller.
        unsafe {
            let empty: *mut c_void = ().send(class.as_ptr(), c"alloc");
            let arguments = (text.as_ptr().cast::<c_void>(), text.len(), Self::UTF8);
            Object::owned(arguments.send(NonNull::new(empty)?.as_ptr(), c"initWithBytes:length:encoding:"))
        }
    }

    /// The text of an `NSString`.
    ///
    /// # Safety
    ///
    /// The object is an `NSString`.
    pub unsafe fn read(string: &Object) -> String {
        // SAFETY: an `NSString` gives its text as bytes that end with zero and
        // stay until the string is freed, or null.
        unsafe {
            let bytes: *const c_char = string.send(c"UTF8String", ());
            match bytes.is_null() {
                true => String::new(),
                false => CStr::from_ptr(bytes).to_string_lossy().into_owned(),
            }
        }
    }
}

/// A pool for the objects that messages give without a reference for the caller.
/// They live until its end.
#[derive(Debug)]
pub struct Pool(*mut c_void);

impl Pool {
    /// Runs `work`, and frees what its messages left behind. Everything that sends
    /// messages runs in one, or what they give is never freed.
    pub fn with<R>(work: impl FnOnce() -> R) -> R {
        // SAFETY: the pool is ended by `drop` on this thread, after every pool
        // that `work` begins.
        let _pool = Self(unsafe { objc_autoreleasePoolPush() });
        work()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: this is the last pool that was begun on this thread and not ended.
        unsafe { objc_autoreleasePoolPop(self.0) };
    }
}
