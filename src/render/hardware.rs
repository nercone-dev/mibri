//! Render passes for devices with rendering hardware.

use super::attachments::Attachments;
use super::draw::RecordedDraw;
use crate::backend::{Command, Draw, Program, RenderPass, Resource};
use crate::commands::Commands;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::ir::Access;
use std::sync::Arc;

/// Draws with the pipelines of a driver.
pub struct Hardware;

impl Hardware {
    /// Resources that are compared with those of the next draw.
    const RECENT: usize = 8;

    pub fn record(commands: &mut Commands, attachments: Attachments, draws: Vec<RecordedDraw>) -> Result<()> {
        let programs = Self::programs(commands.device(), &attachments, &draws)?;
        let resources = Self::resources(&attachments, &draws);
        let size = attachments.size;
        let with_program = |(mut draw, program): (RecordedDraw, Arc<dyn Program>)| Draw {
            program,
            vertex_arguments: std::mem::take(draw.vertex.arguments(Some([size[0], size[1], 1]), [0; 3])),
            fragment_arguments: std::mem::take(draw.fragment.arguments(Some([size[0], size[1], 1]), [0; 3])),
            vertices: draw.vertices,
            instances: draw.instances,
            scissor: draw.scissor,
        };
        let draws = draws.into_iter().zip(programs).map(with_program).collect();
        let Attachments { colors, depth, depth_store, .. } = attachments;
        commands.push(Command::Render(RenderPass { size, colors, depth, depth_store, draws, resources }));
        Ok(())
    }

    /// The compiled shaders of each draw.
    fn programs(device: &Device, attachments: &Attachments, draws: &[RecordedDraw]) -> Result<Vec<Arc<dyn Program>>> {
        let mut programs: Vec<Arc<dyn Program>> = Vec::with_capacity(draws.len());
        for (number, draw) in draws.iter().enumerate() {
            // Draws after each other mostly have the same shaders.
            let program = match programs.last() {
                Some(program) if draw.is_like(&draws[number - 1]) => program.clone(),
                _ => {
                    let state = attachments.pipeline_state(draw.state);
                    let pair = device.pair(&draw.vertex, &draw.fragment, &state)?;
                    pair.pipeline.ok_or_else(|| Error::Invalid("the device has no hardware that draws".to_owned()))?
                }
            };
            programs.push(program);
        }
        Ok(programs)
    }

    /// What the pass and the shaders of all draws reach.
    fn resources(attachments: &Attachments, draws: &[RecordedDraw]) -> Vec<(Resource, Access)> {
        let targets = attachments.textures();
        let mut resources: Vec<_> =
            targets.map(|texture| (Resource::Texture(texture.clone()), Access::ReadWrite)).collect();
        for (resource, access) in
            draws.iter().flat_map(|draw| draw.vertex.resources.iter().chain(&draw.fragment.resources))
        {
            // Most are what the draws right before used, too.
            let recent = &resources[resources.len().saturating_sub(Self::RECENT)..];
            if !recent.iter().any(|(known, how)| how == access && known.is_same(resource)) {
                resources.push((resource.clone(), *access));
            }
        }
        resources
    }
}
