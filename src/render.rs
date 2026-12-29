//! Render passes and how they draw.
//!
//! A [`Pass`] collects draws. At its end, `hardware` hands them to a driver that can draw, and
//! `raster` makes kernels of them for all other devices.

mod attachments;
mod draw;
mod hardware;
mod pass;
mod raster;
mod state;
mod target;

pub use draw::{
    DrawArguments, DrawArgumentsPlace, DrawArgumentsValue, IndexedDrawArguments, IndexedDrawArgumentsPlace,
    IndexedDrawArgumentsValue,
};
pub use pass::Pass;
pub use state::{Blend, BlendFactor, Cull, DepthCompare, DepthTest, DrawState, Topology};
pub use target::{ColorTarget, Load, Store, Targets};
