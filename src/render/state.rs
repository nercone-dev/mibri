use crate::device::Constant;
use crate::ir::Digest;

/// Which triangles are left out by the side that they show.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub enum Cull {
    #[default]
    None,
    /// Those that show their front.
    Front,
    /// Those that show their back.
    Back,
}

/// The direction in which the vertices of a triangle go around it on the screen.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub enum Winding {
    #[default]
    CounterClockwise,
    Clockwise,
}

/// How the colour of a fragment becomes the colour of its pixel.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub enum Blend {
    /// It takes the place of the pixel.
    #[default]
    None,
    /// It lies over the pixel ([`crate::image::Color::over`]): both have their
    /// colour multiplied by how opaque they are.
    Over,
    /// It is added to the pixel.
    Add,
}

impl Constant for Blend {
    fn digest(&self, digest: &mut Digest) {
        digest.write_u8(*self as u8);
    }
}

/// How triangles are drawn. New fields may be added: take what you do not set from
/// `..State::default()`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct State {
    pub cull: Cull,
    /// The winding of triangles that show their front.
    pub front: Winding,
    pub blend: Blend,
    /// Whether a fragment is only drawn where it is nearer than the depth of its
    /// pixel. Without a picture of depths, nothing is tested or written.
    pub depth_test: bool,
    /// Whether the depth of a fragment that is drawn becomes that of its pixel.
    pub depth_write: bool,
}

impl Default for State {
    /// Every triangle, nearer ones in front, without blending.
    fn default() -> Self {
        Self {
            cull: Cull::None,
            front: Winding::CounterClockwise,
            blend: Blend::None,
            depth_test: true,
            depth_write: true,
        }
    }
}

impl State {
    /// Whether triangles that go clockwise and counter-clockwise are drawn.
    pub fn faces(&self) -> [bool; 2] {
        let front = [self.front == Winding::Clockwise, self.front == Winding::CounterClockwise];
        match self.cull {
            Cull::None => [true, true],
            Cull::Front => front.map(|front| !front),
            Cull::Back => front,
        }
    }
}
