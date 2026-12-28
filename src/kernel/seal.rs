//! Traits that nobody else can implement: with what they promise, others could reach memory
//! that they should not, and Mibri could not add anything to them.

pub trait Primitive {}
pub trait Merge {}
pub trait Condition {}
