//! What images are used for, and the changes from one use to another.

use crate::backend::vulkan::texture::VulkanTexture;
use ash::vk;

/// A use of an image: its layout, and where in the pipeline it is.
#[derive(Clone, Copy)]
pub struct ImageUse {
    pub layout: vk::ImageLayout,
    stages: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
}

impl ImageUse {
    pub const COLOR: Self = Self {
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        stages: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        access: vk::AccessFlags2::from_raw(
            vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw() | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw(),
        ),
    };
    pub const DEPTH: Self = Self {
        layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
        stages: vk::PipelineStageFlags2::from_raw(
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
        ),
        access: vk::AccessFlags2::from_raw(
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
        ),
    };
    pub const COPY_FROM: Self = Self {
        layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        stages: vk::PipelineStageFlags2::ALL_TRANSFER,
        access: vk::AccessFlags2::TRANSFER_READ,
    };
    pub const COPY_TO: Self = Self {
        layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        stages: vk::PipelineStageFlags2::ALL_TRANSFER,
        access: vk::AccessFlags2::TRANSFER_WRITE,
    };

    /// Between two submissions, for the image of a window.
    pub const SHOWN: Self = Self {
        layout: vk::ImageLayout::PRESENT_SRC_KHR,
        stages: vk::PipelineStageFlags2::ALL_COMMANDS,
        access: vk::AccessFlags2::NONE,
    };

    /// Anything, in this layout.
    pub const fn any(layout: vk::ImageLayout) -> Self {
        Self {
            layout,
            stages: vk::PipelineStageFlags2::ALL_COMMANDS,
            access: vk::AccessFlags2::from_raw(
                vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
            ),
        }
    }

    /// What a texture is ready for between uses.
    pub fn between(texture: &VulkanTexture) -> Self {
        Self::any(texture.layout)
    }

    /// The same use of this texture, whose layout may fit everything.
    pub fn of(self, texture: &VulkanTexture) -> Self {
        let layout = if texture.layout == vk::ImageLayout::GENERAL { texture.layout } else { self.layout };
        Self { layout, ..self }
    }
}

/// A change of what a part of an image is used for.
#[derive(Clone, Copy)]
pub struct Transition<'a> {
    pub texture: &'a VulkanTexture,
    pub range: vk::ImageSubresourceRange,
    pub from: ImageUse,
    pub to: ImageUse,
}

impl<'a> Transition<'a> {
    /// The change that starts a use of a texture.
    pub fn start(texture: &'a VulkanTexture, range: vk::ImageSubresourceRange, usage: ImageUse) -> Self {
        Self { texture, range, from: ImageUse::between(texture), to: usage }
    }

    /// The change that takes this one back.
    pub fn reversed(self) -> Self {
        Self { from: self.to, to: self.from, ..self }
    }

    pub fn barrier(self) -> vk::ImageMemoryBarrier2<'static> {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(self.from.stages)
            .src_access_mask(self.from.access)
            .dst_stage_mask(self.to.stages)
            .dst_access_mask(self.to.access)
            .old_layout(self.from.layout)
            .new_layout(self.to.layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.texture.image)
            .subresource_range(self.range)
    }
}
