//! The contents of a window: a layer of Metal's on top of its view.

use super::context::Context;
use super::queue::MetalQueue;
use super::texture::MetalTexture;
use crate::TextureFormat;
use crate::backend::{QueueObject, SurfaceObject, TextureObject};
use crate::error::{Error, Result};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{ClassType, msg_send};
use objc2_core_foundation::CGSize;
use objc2_foundation::NSThread;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLDrawable, MTLPixelFormat};
#[cfg(any(target_os = "macos", target_abi = "macabi"))]
use objc2_quartz_core::CAAutoresizingMask;
use objc2_quartz_core::{CALayer, CAMetalDrawable, CAMetalLayer, CATransaction};
use raw_window_handle::RawWindowHandle;
use std::sync::Arc;

pub(super) struct MetalSurface {
    layer: Retained<CAMetalLayer>,
    drawable: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
}

// SAFETY: a `CAMetalLayer` gives drawables and takes sizes on any thread; it is
// only attached to its view on the main one.
unsafe impl Send for MetalSurface {}

impl MetalSurface {
    /// # Safety
    ///
    /// The window must be valid.
    pub unsafe fn new(device: &ProtocolObject<dyn MTLDevice>, window: RawWindowHandle) -> Result<Self> {
        let view: *mut AnyObject = match window {
            RawWindowHandle::AppKit(handle) => handle.ns_view.as_ptr().cast(),
            RawWindowHandle::UiKit(handle) => handle.ui_view.as_ptr().cast(),
            _ => return Err(Error::Unavailable("Metal can only draw to windows of AppKit and UIKit".to_owned())),
        };
        if !NSThread::isMainThread_class() {
            return Err(Error::Invalid("a surface has to be made on the main thread".to_owned()));
        }
        let layer = CAMetalLayer::new();
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm_sRGB);
        layer.setFramebufferOnly(false);
        // SAFETY: the caller gives a valid view, and this is the main thread.
        // `wantsLayer` exists in AppKit only, where views have no layer before.
        unsafe {
            if matches!(window, RawWindowHandle::AppKit(_)) {
                let _: () = msg_send![view, setWantsLayer: true];
            }
            let parent: Option<Retained<CALayer>> = msg_send![view, layer];
            let parent = parent.ok_or_else(|| Context::failed("the view has no layer"))?;
            layer.setFrame(parent.bounds());
            layer.setContentsScale(parent.contentsScale());
            #[cfg(any(target_os = "macos", target_abi = "macabi"))]
            layer.setAutoresizingMask(CAAutoresizingMask::LayerWidthSizable | CAAutoresizingMask::LayerHeightSizable);
            parent.addSublayer(layer.as_super());
        }
        Ok(Self { layer, drawable: None })
    }
}

impl Drop for MetalSurface {
    fn drop(&mut self) {
        // At once, also on a thread that has no loop to do it later.
        CATransaction::begin();
        CATransaction::setDisableActions(true);
        self.layer.removeFromSuperlayer();
        CATransaction::commit();
    }
}

impl SurfaceObject for MetalSurface {
    fn format(&self) -> TextureFormat {
        TextureFormat::BGRA8UnormSRGB
    }

    fn configure(&mut self, width: u32, height: u32, vsync: bool) -> Result<()> {
        self.drawable = None;
        // Not every system lets a layer follow its view by itself, as after the
        // device was turned. At once, not as an animation.
        if let Some(parent) = self.layer.superlayer() {
            CATransaction::begin();
            CATransaction::setDisableActions(true);
            self.layer.setFrame(parent.bounds());
            self.layer.setContentsScale(parent.contentsScale());
            CATransaction::commit();
        }
        self.layer.setDrawableSize(CGSize { width: width as f64, height: height as f64 });
        #[cfg(any(target_os = "macos", target_abi = "macabi"))]
        self.layer.setDisplaySyncEnabled(vsync);
        // (Elsewhere frames always wait for the display.)
        #[cfg(not(any(target_os = "macos", target_abi = "macabi")))]
        let _ = vsync;
        Ok(())
    }

    fn acquire(&mut self) -> Result<Option<Arc<dyn TextureObject>>> {
        autoreleasepool(|_| {
            // It waits for a second at most. Making the layer anew would not
            // help: nobody sees the window.
            let drawable = self.drawable.insert(self.layer.nextDrawable().ok_or(Error::Timeout)?);
            let texture = drawable.texture();
            Ok(Some(Arc::new(MetalTexture::of_image(texture)) as Arc<dyn TextureObject>))
        })
    }

    fn present(&mut self, queue: &dyn QueueObject) -> Result<()> {
        autoreleasepool(|_| {
            let Some(drawable) = self.drawable.take() else { return Ok(()) };
            let Some(queue) = queue.as_any().downcast_ref::<MetalQueue>() else {
                return Err(Context::failed("a queue of another backend"));
            };
            let buffer =
                queue.queue.commandBuffer().ok_or_else(|| Context::failed("no command buffer could be made"))?;
            let drawable: &ProtocolObject<dyn MTLDrawable> = (*drawable).as_ref();
            buffer.presentDrawable(drawable);
            buffer.commit();
            Ok(())
        })
    }
}
