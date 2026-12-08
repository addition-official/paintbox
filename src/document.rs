//! The document: committed image, a transient drawing layer, the composited display
//! buffer, undo history and in-progress overlays (selection, pending shape, text box).

use crate::pixels::{self, IRect, new_pixmap};
use crate::shapes::{self, Geom, ShapeParams};
use crate::text::{self, FontManager, TextStyle};
use crate::tools::{BrushKind, ShapeKind, ShapeStyle, Tool};
use egui::{Color32, Pos2, Rect, pos2, vec2};
use std::path::PathBuf;
use tiny_skia::{FillRule, PathBuilder, Pixmap, Transform};

/// User-adjustable tool settings.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Settings {
    pub tool: Tool,
    pub brush: BrushKind,
    pub shape: ShapeKind,
    pub outline: ShapeStyle,
    pub fill: ShapeStyle,
    pub color1: Color32,
    pub color2: Color32,
    pub pencil_size: f32,
    pub brush_size: f32,
    pub eraser_size: f32,
    pub shape_size: f32,
    pub text: TextStyle,
    pub transparent_selection: bool,
    pub select_mode: crate::tools::SelectMode,
    pub custom_colors: Vec<Color32>,
    /// Pencil / brush opacity in percent.
    pub opacity: f32,
    /// Fill tolerance in percent.
    pub tolerance: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            tool: Tool::Pencil,
            brush: BrushKind::Brush,
            shape: ShapeKind::Line,
            outline: ShapeStyle::Solid,
            fill: ShapeStyle::None,
            color1: Color32::BLACK,
            color2: Color32::WHITE,
            pencil_size: 1.0,
            brush_size: 5.0,
            eraser_size: 8.0,
            shape_size: 3.0,
            text: TextStyle::default(),
            transparent_selection: false,
            select_mode: crate::tools::SelectMode::Rectangle,
            custom_colors: Vec::new(),
            opacity: 100.0,
            tolerance: 10.0,
        }
    }
}

impl Settings {
    pub fn size_mut(&mut self) -> &mut f32 {
        match self.tool {
            Tool::Pencil => &mut self.pencil_size,
            Tool::Eraser => &mut self.eraser_size,
            Tool::Shape => &mut self.shape_size,
            _ => &mut self.brush_size,
        }
    }

    pub fn size(&self) -> f32 {
        match self.tool {
            Tool::Pencil => self.pencil_size,
            Tool::Eraser => self.eraser_size,
            Tool::Shape => self.shape_size,
            _ => self.brush_size,
        }
    }
}

/// One state in a floating selection's own undo history. The pixels are shared between
/// states while they don't change (a move or a nudge only changes `rect`).
#[derive(Clone)]
pub struct FloatState {
    pub pix: std::sync::Arc<Pixmap>,
    pub rect: Rect,
    pub outline: Option<Vec<Pos2>>,
}

/// How much a floating selection's own undo history may hold (half the document's).
const FLOAT_HISTORY_BYTES: usize = HISTORY_BYTES / 2;

/// The bytes of pixels in `states`, counting shared pixels once.
fn float_history_bytes<'a>(states: impl IntoIterator<Item = &'a FloatState>) -> usize {
    let mut seen = std::collections::HashSet::new();
    states.into_iter().filter(|s| seen.insert(std::sync::Arc::as_ptr(&s.pix))).map(|s| s.pix.data().len()).sum()
}

pub struct Floating {
    pub pix: Pixmap,
    /// Current placement in image coordinates.
    pub rect: Rect,
    /// Where the pixels were lifted from (rect + optional mask), if they came from the canvas.
    pub origin: Option<(IRect, Option<Vec<bool>>)>,
    pub origin_cleared: bool,
    pub changed: bool,
    pub tex_dirty: bool,
    /// Free-form outline in normalized (0..1) coordinates of `rect`.
    pub outline: Option<Vec<Pos2>>,
    /// Undo/redo history for edits made to this floating selection (rotate, flip, move, resize, etc.).
    pub undo: Vec<FloatState>,
    pub redo: Vec<FloatState>,
    /// Which selection this is, so a step recorded for one is never applied to another.
    pub id: u64,
}

/// A new selection's `Floating::id`.
fn new_float_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl Floating {
    /// The pixels at the selection's current size (its handles may have stretched it).
    pub fn sized(&self) -> Pixmap {
        let (w, h) = (self.rect.width().round().max(1.0) as u32, self.rect.height().round().max(1.0) as u32);
        if (w, h) == (self.pix.width(), self.pix.height()) { self.pix.clone() } else { pixels::resize(&self.pix, w, h) }
    }

    /// The current state, sharing the pixels of `near` (a neighboring state) when they
    /// are the same, so moves and nudges don't copy the whole selection.
    fn state(&self, near: Option<&FloatState>) -> FloatState {
        let same = |p: &Pixmap| p.width() == self.pix.width() && p.height() == self.pix.height() && p.data() == self.pix.data();
        let pix = match near {
            Some(n) if same(&n.pix) => n.pix.clone(),
            _ => std::sync::Arc::new(self.pix.clone()),
        };
        FloatState { pix, rect: self.rect, outline: self.outline.clone() }
    }

    fn restore(&mut self, s: FloatState) {
        self.pix = std::sync::Arc::unwrap_or_clone(s.pix);
        self.rect = s.rect;
        self.outline = s.outline;
        self.tex_dirty = true;
    }

    pub fn push_undo(&mut self) {
        let s = self.state(self.undo.last());
        self.undo.push(s);
        // Oldest first, keeping the last step even when one alone is bigger than the cap.
        while self.undo.len() > 1 && (self.undo.len() > HISTORY_MAX || float_history_bytes(&self.undo) > FLOAT_HISTORY_BYTES) {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo.pop() else { return false };
        let s = self.state(Some(&prev));
        self.redo.push(s);
        self.restore(prev);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo.pop() else { return false };
        let s = self.state(Some(&next));
        self.undo.push(s);
        self.restore(next);
        true
    }
}

#[derive(Clone, Debug)]
pub struct PendingShape {
    pub kind: ShapeKind,
    pub geom: Geom,
    /// Curve tool: 0 = straight line, 1 = first bend set, 2 = done.
    pub stage: u8,
    /// Drawn with the right mouse button: colors swapped.
    pub swapped: bool,
    pub seed: u32,
}

#[derive(Clone, Debug)]
pub struct TextBox {
    pub rect: Rect,
    pub text: String,
    /// Caret position in chars.
    pub caret: usize,
    /// Ctrl+Z while typing: earlier (text, caret) states of this box.
    pub history: Vec<(String, usize)>,
    /// In a run of typed characters, which undoes as one step.
    pub typing: bool,
    /// The other end of the text selection (in chars), if any.
    pub anchor: Option<usize>,
}

impl TextBox {
    pub fn new(rect: Rect) -> Self {
        Self { rect, text: String::new(), caret: 0, history: Vec::new(), typing: false, anchor: None }
    }

    /// The selected char range (start, end), if anything is selected.
    pub fn selection(&self) -> Option<(usize, usize)> {
        let a = self.anchor?;
        (a != self.caret).then(|| (a.min(self.caret), a.max(self.caret)))
    }

    pub fn selected_text(&self) -> Option<String> {
        let (a, b) = self.selection()?;
        Some(self.text.chars().skip(a).take(b - a).collect())
    }

    /// Remove the selected text (if any) and put the caret there.
    pub fn delete_selection(&mut self) -> bool {
        let Some((a, b)) = self.selection() else {
            self.anchor = None;
            return false;
        };
        let byte = |c: usize| self.text.char_indices().nth(c).map(|(i, _)| i).unwrap_or(self.text.len());
        let range = byte(a)..byte(b);
        self.text.replace_range(range, "");
        self.caret = a;
        self.anchor = None;
        true
    }

    /// Remember the state before an edit. Typed characters are grouped per word.
    pub fn record(&mut self, typing: bool) {
        if !(typing && self.typing) {
            self.history.push((self.text.clone(), self.caret));
        }
        self.typing = typing;
    }

    /// Undo the last edit; false when there is nothing left to undo in the box.
    pub fn undo(&mut self) -> bool {
        self.typing = false;
        self.anchor = None;
        match self.history.pop() {
            Some((text, caret)) => {
                self.text = text;
                self.caret = caret;
                true
            }
            None => false,
        }
    }
}

pub enum Overlay {
    None,
    Stroke,
    Shape(PendingShape),
    Text(TextBox),
    Float(Floating),
}

#[derive(Clone)]
pub struct Layer {
    pub name: String,
    pub visible: bool,
    /// The pixels. For the active layer this is a placeholder: its pixels live in
    /// `Document::image` so every tool can keep drawing on `image`.
    pub pix: Pixmap,
}

/// Undo snapshot of the whole layer stack.
#[derive(Clone)]
struct Snapshot {
    state: u64,
    layers: Vec<Layer>,
    active: usize,
    background: Color32,
    background_visible: bool,
}

impl Snapshot {
    fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.pix.data().len()).sum()
    }
}

/// One undo step. Only structural edits store the whole layer stack; the common
/// edits store what they changed, so big pictures keep a long history.
enum Step {
    /// The whole layer stack: layer operations, transforms, selections.
    Full(Snapshot),
    /// One rectangle of one layer: strokes, shapes, text and fills.
    Region { state: u64, layer: usize, rect: IRect, pix: Pixmap },
    /// Layer visibility and the Background tile, without pixels.
    Props { state: u64, visible: Vec<bool>, background: Color32, background_visible: bool },
    /// A committed floating selection; undoing lifts it back into Overlay::Float with its history.
    FloatCommit { state: u64, layer: usize, rect: IRect, pix: Pixmap, float: Box<Floating> },
    /// Inverse of FloatCommit on the redo stack: re-stamps the floating selection onto the canvas.
    FloatRecommit { state: u64, layer: usize, rect: IRect, pix: Pixmap, float_id: u64 },
}

impl Step {
    fn bytes(&self) -> usize {
        match self {
            Step::Full(s) => s.bytes(),
            Step::Region { pix, .. } | Step::FloatRecommit { pix, .. } => pix.data().len(),
            Step::Props { visible, .. } => 64 + visible.len(),
            Step::FloatCommit { pix, float, .. } => {
                pix.data().len() + float.pix.data().len() + float_history_bytes(float.undo.iter().chain(&float.redo))
            }
        }
    }
}

fn placeholder() -> Pixmap {
    Pixmap::new(1, 1).unwrap()
}

pub struct Document {
    /// Pixels of the active layer.
    pub image: Pixmap,
    pub layers: Vec<Layer>,
    pub active: usize,
    /// Composites of the visible layers below / above the active one.
    below: Option<Pixmap>,
    above: Option<Pixmap>,
    /// The stroke layer erases (to transparency) instead of painting.
    pub layer_erase: bool,
    /// Bumped whenever layer pixels or the stack change (for thumbnails).
    pub layers_rev: u64,
    /// The Background tile under all layers (Win11 Paint: white by default,
    /// hide it with Ctrl+Shift+H to get a transparent canvas).
    pub background: Color32,
    pub background_visible: bool,
    pub layer: Pixmap,
    pub display: Pixmap,
    layer_bbox: Option<IRect>,
    pub layer_opacity: f32,
    /// Region of `display` that must be re-uploaded to the GPU.
    pub dirty_tex: Option<IRect>,
    /// The image size changed: the texture must be recreated.
    pub size_changed: bool,
    undo: Vec<Step>,
    redo: Vec<Step>,
    /// Id of the current state: every recorded edit gets a new one and undo/redo restore
    /// them, so undoing back to the saved state counts as unmodified.
    state: u64,
    next_state: u64,
    saved_state: Option<u64>,
    pub path: Option<PathBuf>,
    pub file_size: Option<u64>,
    pub overlay: Overlay,
    render_key: String,
}

const HISTORY_BYTES: usize = 768 * 1024 * 1024;
const HISTORY_MAX: usize = 100;

impl Document {
    pub fn new(w: u32, h: u32) -> Self {
        Self::from_pixmap(new_pixmap(w, h, Color32::TRANSPARENT), None)
    }

    pub fn from_pixmap(image: Pixmap, path: Option<PathBuf>) -> Self {
        let (w, h) = (image.width(), image.height());
        let file_size = path.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len());
        let has_alpha = path.is_some() && image.data().as_chunks::<4>().0.iter().any(|p| p[3] < 255);
        let mut doc = Self {
            display: image.clone(),
            layer: new_pixmap(w, h, Color32::TRANSPARENT),
            image,
            layers: vec![Layer { name: "Layer 1".into(), visible: true, pix: placeholder() }],
            active: 0,
            below: None,
            above: None,
            layer_erase: false,
            layers_rev: 0,
            background: Color32::WHITE,
            // Pictures with transparency open on a checkerboard; everything else on white.
            background_visible: !has_alpha,
            layer_bbox: None,
            layer_opacity: 1.0,
            dirty_tex: None,
            size_changed: true,
            undo: Vec::new(),
            redo: Vec::new(),
            state: 0,
            next_state: 0,
            saved_state: Some(0),
            path,
            file_size,
            overlay: Overlay::None,
            render_key: String::new(),
        };
        doc.rebuild();
        doc.size_changed = true;
        doc
    }

    pub fn width(&self) -> u32 {
        self.image.width()
    }
    pub fn height(&self) -> u32 {
        self.image.height()
    }
    pub fn bounds(&self) -> IRect {
        IRect::from_size(self.width(), self.height())
    }

    pub fn name(&self) -> String {
        self.path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Untitled".into())
    }

    /// Replace the active layer's pixels (keeps history). Other layers must already
    /// have the same size.
    fn replace_image(&mut self, img: Pixmap) {
        let size_changed = img.width() != self.width() || img.height() != self.height();
        self.image = img;
        if size_changed {
            self.layer = new_pixmap(self.width(), self.height(), Color32::TRANSPARENT);
            self.size_changed = true;
        } else {
            self.layer.fill(tiny_skia::Color::TRANSPARENT);
        }
        self.layer_bbox = None;
        self.render_key.clear();
        self.rebuild();
    }

    /// Apply a pixel transform to every layer (rotate, flip, resize the whole image).
    fn transform_all(&mut self, f: impl Fn(&Pixmap, usize) -> Pixmap) {
        let active = self.active;
        for (i, l) in self.layers.iter_mut().enumerate() {
            if i != active {
                l.pix = f(&l.pix, i);
            }
        }
        let img = f(&self.image, active);
        self.replace_image(img);
    }

    fn snapshot(&self) -> Snapshot {
        let mut layers = self.layers.clone();
        layers[self.active].pix = self.image.clone();
        Snapshot { state: self.state, layers, active: self.active, background: self.background, background_visible: self.background_visible }
    }

    fn restore(&mut self, mut snap: Snapshot) {
        let img = std::mem::replace(&mut snap.layers[snap.active].pix, placeholder());
        self.layers = snap.layers;
        self.active = snap.active;
        self.background = snap.background;
        self.background_visible = snap.background_visible;
        self.state = snap.state;
        self.replace_image(img);
    }

    /// Recompute the below/above composites and the whole display.
    fn rebuild(&mut self) {
        let (w, h) = (self.width(), self.height());
        self.rebuild_stacks();
        if self.display.width() != w || self.display.height() != h {
            self.display = new_pixmap(w, h, Color32::TRANSPARENT);
        }
        self.refresh(self.bounds());
        self.layers_rev += 1;
    }

    /// The cached composites of the visible layers below and above the active one.
    fn rebuild_stacks(&mut self) {
        let (w, h) = (self.width(), self.height());
        let below: Vec<&Pixmap> = self.layers[..self.active].iter().filter(|l| l.visible).map(|l| &l.pix).collect();
        let above: Vec<&Pixmap> = self.layers[self.active + 1..].iter().filter(|l| l.visible).map(|l| &l.pix).collect();
        // The Background tile is applied as a solid color in `refresh`, not cached.
        self.below = (!below.is_empty()).then(|| pixels::flatten(w, h, below.into_iter()));
        self.above = (!above.is_empty()).then(|| pixels::flatten(w, h, above.into_iter()));
    }

    /// Record the current state for undo before modifying it.
    pub fn begin_edit(&mut self) {
        let snap = self.snapshot();
        self.push_step(Step::Full(snap));
    }

    /// Record rectangle `r` of the active layer before changing only that part of it.
    fn begin_region_edit(&mut self, r: IRect) {
        let r = r.clamp_to(self.width(), self.height());
        if r.is_empty() {
            return;
        }
        let pix = pixels::copy_rect(&self.image, r);
        self.push_step(Step::Region { state: self.state, layer: self.active, rect: r, pix });
    }

    /// Turn the last step, a whole-layer region recorded when a selection was lifted,
    /// into a full snapshot, so it can also undo an edit that resizes every layer.
    fn widen_last_step(&mut self) -> bool {
        let whole = self.bounds();
        match self.undo.last() {
            Some(Step::Region { layer, rect, .. }) if *layer == self.active && *rect == whole => {}
            Some(Step::Full(_)) => return true, // already a snapshot (a paste that grew the canvas)
            _ => return false,
        }
        let Some(Step::Region { state, layer, pix, .. }) = self.undo.pop() else { unreachable!() };
        let mut snap = self.snapshot();
        snap.state = state;
        snap.layers[layer].pix = pix;
        self.undo.push(Step::Full(snap));
        true
    }

    /// Record layer visibility and the Background tile before changing them.
    fn begin_props_edit(&mut self) {
        let step = self.props_step();
        self.push_step(step);
    }

    fn props_step(&self) -> Step {
        Step::Props {
            state: self.state,
            visible: self.layers.iter().map(|l| l.visible).collect(),
            background: self.background,
            background_visible: self.background_visible,
        }
    }

    fn push_step(&mut self, step: Step) {
        self.undo.push(step);
        self.redo.clear();
        self.next_state += 1;
        self.state = self.next_state;
        self.layers_rev += 1;
        let mut total: usize = self.undo.iter().map(Step::bytes).sum();
        while (total > HISTORY_BYTES || self.undo.len() > HISTORY_MAX) && self.undo.len() > 1 {
            total -= self.undo.remove(0).bytes();
        }
    }

    /// Apply an undo or redo step; returns the step that reverses it.
    fn apply_step(&mut self, step: Step) -> Step {
        match step {
            Step::Full(snap) => {
                let current = self.snapshot();
                self.restore(snap);
                Step::Full(current)
            }
            Step::Region { state, layer, rect, pix } => {
                // Later steps were undone first, so the layer stack is as it was then;
                // only the active layer may differ (switching layers is not an edit).
                self.activate(layer);
                let current = pixels::copy_rect(&self.image, rect);
                pixels::draw_exact(&mut self.image, &pix, rect.x0, rect.y0);
                self.refresh(rect);
                self.layers_rev += 1;
                let back = Step::Region { state: self.state, layer, rect, pix: current };
                self.state = state;
                back
            }
            Step::Props { state, visible, background, background_visible } => {
                let back = self.props_step();
                for (l, v) in self.layers.iter_mut().zip(visible) {
                    l.visible = v;
                }
                self.background = background;
                self.background_visible = background_visible;
                self.state = state;
                self.layers_rev += 1;
                self.rebuild();
                back
            }
            Step::FloatCommit { state, layer, rect, pix, mut float } => {
                self.activate(layer);
                let current = pixels::copy_rect(&self.image, rect);
                pixels::draw_exact(&mut self.image, &pix, rect.x0, rect.y0);
                self.refresh(rect);
                self.layers_rev += 1;
                let back = Step::FloatRecommit { state: self.state, layer, rect, pix: current, float_id: float.id };
                self.state = state;
                float.tex_dirty = true;
                self.overlay = Overlay::Float(*float);
                back
            }
            Step::FloatRecommit { state, layer, rect, pix, .. } => {
                self.activate(layer);
                let current = pixels::copy_rect(&self.image, rect);
                pixels::draw_exact(&mut self.image, &pix, rect.x0, rect.y0);
                self.refresh(rect);
                self.layers_rev += 1;
                let back = Step::Region { state: self.state, layer, rect, pix: current };
                self.state = state;
                back
            }
        }
    }

    /// Snapshot the active floating selection for undo and clear document redo history.
    pub fn push_float_undo(&mut self) {
        if let Some(f) = self.floating_mut() {
            f.push_undo();
            self.redo.clear();
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty() || self.floating().is_some_and(|f| !f.undo.is_empty())
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty() || self.floating().is_some_and(|f| !f.redo.is_empty())
    }

    pub fn undo(&mut self, settings: &Settings) {
        if let Overlay::Float(f) = &mut self.overlay
            && f.undo()
        {
            return;
        }
        // A selection that redo reopened: undo puts it down again (the mirror of redo).
        if let (Some(f), Some(Step::FloatRecommit { float_id, .. })) = (self.floating(), self.undo.last())
            && f.id == *float_id
        {
            self.clear_float_layer();
            let Overlay::Float(mut float) = std::mem::replace(&mut self.overlay, Overlay::None) else { unreachable!() };
            let Some(Step::FloatRecommit { state, layer, rect, pix, .. }) = self.undo.pop() else { unreachable!() };
            self.activate(layer);
            let before = pixels::copy_rect(&self.image, rect);
            pixels::draw_exact(&mut self.image, &pix, rect.x0, rect.y0);
            self.refresh(rect);
            self.layers_rev += 1;
            float.tex_dirty = true;
            let back = Step::FloatCommit { state: self.state, layer, rect, pix: before, float: Box::new(float) };
            self.state = state;
            self.redo.push(back);
            self.render_key.clear();
            return;
        }
        // Stepping back past the start of a selection's own history: put it down and undo
        // what came before it, keeping the selection (with its redo history) so redo can
        // pick it up again where it was.
        if let Some(f) = self.floating()
            && f.changed
            && !f.redo.is_empty()
            && !self.undo.is_empty()
        {
            let r = f.rect;
            let dirty = IRect::from_points((r.min.x, r.min.y), (r.max.x, r.max.y), 2.0).clamp_to(self.width(), self.height());
            // A selection entirely off the canvas changes no pixels when put down; one
            // pixel stands in, so redo can still pick it up again.
            let dirty = if dirty.is_empty() { IRect::new(0, 0, 1, 1) } else { dirty };
            {
                let p = self.effective_float(settings).expect("float");
                self.clear_float_layer();
                let Overlay::Float(mut float) = std::mem::replace(&mut self.overlay, Overlay::None) else { unreachable!() };
                let before = pixels::copy_rect(&self.image, dirty);
                pixels::draw_scaled(&mut self.image, &p, r.min.x, r.min.y, r.width(), r.height());
                self.refresh(dirty);
                float.tex_dirty = true;
                let reopen = Step::FloatCommit { state: self.state, layer: self.active, rect: dirty, pix: before, float: Box::new(float) };
                let step = self.undo.pop().expect("a step");
                let back = self.apply_step(step);
                self.redo.push(reopen);
                self.redo.push(back);
                self.render_key.clear();
                return;
            }
        }
        // Undoing while a selection is being moved reverts the move. Putting a changed
        // selection down changes the picture without a step of its own, so steps undone
        // earlier no longer fit it: redoing them could paint a second copy.
        if matches!(&self.overlay, Overlay::Float(f) if f.changed) {
            self.redo.clear();
        }
        self.commit_overlay(settings);
        if let Some(step) = self.undo.pop() {
            let back = self.apply_step(step);
            self.redo.push(back);
        }
    }

    pub fn redo(&mut self, settings: &Settings) {
        if let Overlay::Float(f) = &mut self.overlay
            && f.redo()
        {
            return;
        }
        // Re-place the selection a commit put down, if it is that same selection.
        if let (Some(f), Some(Step::FloatRecommit { float_id, .. })) = (self.floating(), self.redo.last())
            && f.id == *float_id
        {
            self.clear_float_layer();
            let Overlay::Float(mut float) = std::mem::replace(&mut self.overlay, Overlay::None) else { unreachable!() };
            let Some(Step::FloatRecommit { state, layer, rect, pix, .. }) = self.redo.pop() else { unreachable!() };
            self.activate(layer);
            let before = pixels::copy_rect(&self.image, rect);
            pixels::draw_exact(&mut self.image, &pix, rect.x0, rect.y0);
            self.refresh(rect);
            self.layers_rev += 1;
            float.tex_dirty = true;
            let back = Step::FloatCommit { state: self.state, layer, rect, pix: before, float: Box::new(float) };
            self.state = state;
            self.undo.push(back);
            self.render_key.clear();
            return;
        }
        self.commit_overlay(settings);
        if let Some(step) = self.redo.pop() {
            let back = self.apply_step(step);
            self.undo.push(back);
        }
    }

    /// All visible layers flattened (what gets saved).
    pub fn flattened(&self) -> Pixmap {
        let (w, h) = (self.width(), self.height());
        let active = self.active;
        let mut out = pixels::flatten(
            w,
            h,
            self.layers
                .iter()
                .enumerate()
                .filter(|(_, l)| l.visible)
                .map(|(i, l)| if i == active { &self.image } else { &l.pix }),
        );
        if self.background_visible {
            pixels::under_color_region(&mut out, self.background, self.bounds());
        }
        out
    }

    /// What erasing / clearing leaves behind: since Paint gained layers, erasing truly
    /// erases (to transparency) and the Background tile shows through.
    pub fn background_for(&self, _s: &Settings) -> Color32 {
        Color32::TRANSPARENT
    }

    /// Change the Background tile; `record` adds an undo step.
    pub fn set_background(&mut self, c: Color32, visible: bool, record: bool) {
        if c == self.background && visible == self.background_visible {
            return;
        }
        // An untouched selection on the bottom layer copied the old Background color with
        // its pixels; drop it rather than show that color in the new one. (A moved one
        // keeps what it picked up, as in Paint.)
        if matches!(&self.overlay, Overlay::Float(f) if !f.changed) {
            self.overlay = Overlay::None;
            self.clear_float_layer();
        }
        if record {
            self.begin_props_edit();
        }
        self.background = c;
        self.background_visible = visible;
        self.rebuild();
    }

    // -----------------------------------------------------------------------
    // Layer panel operations

    pub fn layer_pix(&self, i: usize) -> &Pixmap {
        if i == self.active { &self.image } else { &self.layers[i].pix }
    }

    pub fn set_active_layer(&mut self, s: &Settings, i: usize) {
        if i == self.active || i >= self.layers.len() {
            return;
        }
        self.commit_overlay(s);
        self.activate(i);
    }

    /// Make layer `i` the active one (its pixels move into `image`).
    fn activate(&mut self, i: usize) {
        if i == self.active || i >= self.layers.len() {
            return;
        }
        let img = std::mem::replace(&mut self.image, placeholder());
        self.layers[self.active].pix = img;
        self.image = std::mem::replace(&mut self.layers[i].pix, placeholder());
        self.active = i;
        // The picture looks the same; only the stacks around the active layer change.
        self.rebuild_stacks();
        self.layers_rev += 1;
    }

    fn next_layer_name(&self) -> String {
        let n = (1..).find(|n| !self.layers.iter().any(|l| l.name == format!("Layer {n}"))).unwrap();
        format!("Layer {n}")
    }

    pub fn add_layer(&mut self, s: &Settings) {
        self.commit_overlay(s);
        self.begin_edit();
        let name = self.next_layer_name();
        let blank = new_pixmap(self.width(), self.height(), Color32::TRANSPARENT);
        let old = std::mem::replace(&mut self.image, blank);
        self.layers[self.active].pix = old;
        self.active += 1;
        self.layers.insert(self.active, Layer { name, visible: true, pix: placeholder() });
        self.rebuild();
    }

    pub fn duplicate_layer(&mut self, s: &Settings) {
        self.commit_overlay(s);
        self.begin_edit();
        // The copy goes above the original and becomes the active layer, as in Paint.
        let name = format!("{} copy", self.layers[self.active].name);
        let visible = self.layers[self.active].visible;
        self.layers[self.active].pix = self.image.clone();
        self.layers.insert(self.active + 1, Layer { name, visible, pix: placeholder() });
        self.active += 1;
        self.rebuild();
    }

    pub fn delete_layer(&mut self, s: &Settings) {
        if self.layers.len() < 2 {
            return;
        }
        self.commit_overlay(s);
        self.begin_edit();
        self.layers.remove(self.active);
        self.active = self.active.saturating_sub(1).min(self.layers.len() - 1);
        self.image = std::mem::replace(&mut self.layers[self.active].pix, placeholder());
        self.rebuild();
    }

    /// Merge the active layer into the one below it.
    /// Merge the active layer into the one below. Both must be visible (as in other
    /// editors), so hidden pixels are never revealed or thrown away.
    pub fn can_merge_down(&self) -> bool {
        self.active > 0 && self.layers[self.active].visible && self.layers[self.active - 1].visible
    }

    pub fn merge_down(&mut self, s: &Settings) {
        if !self.can_merge_down() {
            return;
        }
        self.commit_overlay(s);
        self.begin_edit();
        let top = std::mem::replace(&mut self.image, placeholder());
        let top_visible = self.layers[self.active].visible;
        self.layers.remove(self.active);
        self.active -= 1;
        let mut below = std::mem::replace(&mut self.layers[self.active].pix, placeholder());
        if top_visible {
            below.draw_pixmap(0, 0, top.as_ref(), &tiny_skia::PixmapPaint::default(), Transform::identity(), None);
            // The merged result shows what was visible on top.
            self.layers[self.active].visible = true;
        }
        self.image = below;
        self.rebuild();
    }

    /// Move the active layer up (+1) or down (-1) in the stack.
    pub fn move_layer(&mut self, s: &Settings, dir: i32) {
        let to = self.active as i32 + dir;
        if to < 0 || to >= self.layers.len() as i32 {
            return;
        }
        self.commit_overlay(s);
        self.begin_edit();
        self.layers.swap(self.active, to as usize);
        self.active = to as usize;
        self.rebuild();
    }

    /// Move layer `from` to stack position `to` (drag and drop in the panel).
    pub fn move_layer_to(&mut self, s: &Settings, from: usize, to: usize) {
        let n = self.layers.len();
        if from >= n || to >= n || from == to {
            return;
        }
        self.commit_overlay(s);
        self.begin_edit();
        // Put the active layer's pixels back so the stack can be reordered freely.
        let active = self.active;
        self.layers[active].pix = std::mem::replace(&mut self.image, placeholder());
        let l = self.layers.remove(from);
        self.layers.insert(to, l);
        self.active = if active == from {
            to
        } else if from < active && to >= active {
            active - 1
        } else if from > active && to <= active {
            active + 1
        } else {
            active
        };
        self.image = std::mem::replace(&mut self.layers[self.active].pix, placeholder());
        self.rebuild();
    }

    pub fn toggle_layer_visible(&mut self, s: &Settings, i: usize) {
        self.commit_overlay(s);
        self.begin_props_edit();
        self.layers[i].visible = !self.layers[i].visible;
        self.rebuild();
    }

    // -----------------------------------------------------------------------
    // Layer handling

    /// Recomposite `display` in a region from `image` + `layer`.
    pub fn refresh(&mut self, r: IRect) {
        let r = r.clamp_to(self.width(), self.height());
        if r.is_empty() {
            return;
        }
        // Nothing being drawn in this region: a plain copy is much faster than blending.
        let stroke_here = self.layer_bbox.is_some_and(|b| !b.intersect(&r).is_empty());
        if !self.layers[self.active].visible {
            pixels::clear_region(&mut self.display, r);
        } else if !stroke_here {
            pixels::copy_region(&mut self.display, &self.image, r);
        } else if self.layer_erase {
            pixels::erase_region(&mut self.display, &self.image, &self.layer, r);
        } else {
            pixels::composite_region(&mut self.display, &self.image, &self.layer, self.layer_opacity, r);
        }
        if let Some(b) = &self.below {
            pixels::under_region(&mut self.display, b, r);
        }
        if let Some(a) = &self.above {
            pixels::over_region(&mut self.display, a, r);
        }
        self.layers_rev += 1;
        if self.background_visible {
            pixels::under_color_region(&mut self.display, self.background, r);
        }
        self.dirty_tex = pixels::union_opt(self.dirty_tex, r);
    }

    pub fn layer_touched(&mut self, r: IRect) {
        let r = r.clamp_to(self.width(), self.height());
        if r.is_empty() {
            return;
        }
        self.layer_bbox = pixels::union_opt(self.layer_bbox, r);
        self.refresh(r);
    }

    /// Clear the layer; returns the region that was cleared (needs refresh).
    fn layer_clear(&mut self) -> Option<IRect> {
        let bb = self.layer_bbox.take()?;
        pixels::clear_region(&mut self.layer, bb);
        Some(bb)
    }

    /// Bake the layer into the image.
    fn commit_layer(&mut self) {
        if let Some(bb) = self.layer_bbox.take() {
            let bb = bb.clamp_to(self.width(), self.height());
            pixels::commit_stroke(&mut self.image, &self.layer, self.layer_opacity, self.layer_erase, bb);
            pixels::clear_region(&mut self.layer, bb);
            self.layers_rev += 1;
        }
        self.layer_opacity = 1.0;
        self.layer_erase = false;
    }

    /// Start a stroke. Its undo step is recorded when it ends, for just the area it touched.
    pub fn begin_stroke(&mut self, opacity: f32, erase: bool) {
        self.commit_overlay_noop();
        self.layer_opacity = opacity;
        self.layer_erase = erase;
        self.overlay = Overlay::Stroke;
    }

    pub fn end_stroke(&mut self) {
        if let Some(bb) = self.layer_bbox {
            self.begin_region_edit(bb);
        }
        self.commit_layer();
        self.overlay = Overlay::None;
    }

    fn commit_overlay_noop(&mut self) {
        // Strokes never start while another overlay is active (the UI commits first).
        if let Some(r) = self.layer_clear() {
            self.refresh(r);
        }
    }

    // -----------------------------------------------------------------------
    // Pending shapes and text

    /// Re-render a pending shape/text box into the layer if anything changed.
    pub fn render_overlay(&mut self, s: &Settings, fm: &mut FontManager) {
        let key = match &self.overlay {
            Overlay::Shape(sh) => format!(
                "S{:?}{:?}{:?}{:?}{:?}{:?}{}",
                sh.geom, sh.swapped, s.outline, s.fill, s.color1, s.color2, s.shape_size
            ),
            Overlay::Text(t) => format!("T{:?}{:?}{:?}{:?}{}", t.rect, t.text, s.text, s.color1, s.color2.to_hex()),
            // Its pixels changing is flagged by `tex_dirty`, which the app clears after this.
            Overlay::Float(f) if self.float_in_layer() && f.origin_cleared => {
                let key = format!("F{:?}{}{:?}", f.rect, s.transparent_selection, s.color2);
                if f.tex_dirty {
                    self.render_key.clear();
                }
                key
            }
            Overlay::Float(_) => {
                // Layers above were hidden: the selection is drawn as a texture again.
                if self.render_key.starts_with('F') {
                    self.clear_float_layer();
                }
                return;
            }
            _ => return,
        };
        if key == self.render_key {
            return;
        }
        self.render_key = key;
        let cleared = self.layer_clear();
        self.layer_opacity = 1.0;
        self.layer_erase = false;
        let dirty = match &self.overlay {
            Overlay::Shape(sh) => {
                let (oc, fc) = if sh.swapped { (s.color2, s.color1) } else { (s.color1, s.color2) };
                let sp = ShapeParams {
                    outline: s.outline,
                    fill: s.fill,
                    width: s.shape_size,
                    outline_color: oc,
                    fill_color: fc,
                    seed: sh.seed,
                };
                shapes::render(&mut self.layer, sh.kind, &sh.geom, &sp)
            }
            Overlay::Text(t) => {
                let (rect, txt) = (t.rect, t.text.clone());
                text::render(&mut self.layer, fm, &s.text, &txt, rect, s.color1, s.color2)
            }
            Overlay::Float(f) => {
                let r = f.rect;
                let p = self.effective_float(s).expect("float");
                pixels::draw_scaled(&mut self.layer, &p, r.min.x, r.min.y, r.width(), r.height());
                IRect::from_points((r.min.x, r.min.y), (r.max.x, r.max.y), 2.0)
            }
            _ => unreachable!(),
        };
        if let Some(c) = cleared {
            self.refresh(c);
        }
        self.layer_touched(dirty);
    }

    // -----------------------------------------------------------------------
    // Selection

    /// A floating selection is normally drawn on top as its own texture. With visible
    /// layers above the active one it is rendered into the stroke layer instead, so it
    /// appears at its layer's depth (under those layers).
    /// Whether a floating selection is drawn on its own: only once its pixels left the
    /// canvas (until then the canvas shows them, and drawing them again would double
    /// soft edges), and only while its layer is visible (it hides with it).
    pub fn float_shown(&self) -> bool {
        matches!(&self.overlay, Overlay::Float(f) if f.origin_cleared) && self.layers[self.active].visible
    }

    pub fn float_in_layer(&self) -> bool {
        matches!(self.overlay, Overlay::Float(_)) && self.layers[self.active + 1..].iter().any(|l| l.visible)
    }

    /// Remove a selection rendered into the stroke layer (see `float_in_layer`).
    fn clear_float_layer(&mut self) {
        if let Some(r) = self.layer_clear() {
            self.refresh(r);
        }
        self.render_key.clear();
    }

    pub fn floating(&self) -> Option<&Floating> {
        match &self.overlay {
            Overlay::Float(f) => Some(f),
            _ => None,
        }
    }
    pub fn floating_mut(&mut self) -> Option<&mut Floating> {
        match &mut self.overlay {
            Overlay::Float(f) => Some(f),
            _ => None,
        }
    }

    pub fn select_rect(&mut self, s: &Settings, r: IRect) {
        self.commit_overlay(s);
        let r = r.clamp_to(self.width(), self.height());
        if r.width() < 1 || r.height() < 1 {
            return;
        }
        self.overlay = Overlay::Float(Floating {
            pix: self.selection_pixels(s, r),
            rect: irect_to_rect(r),
            origin: Some((r, None)),
            origin_cleared: false,
            changed: false,
            tex_dirty: true,
            outline: None,
            undo: Vec::new(),
            redo: Vec::new(),
            id: new_float_id(),
        });
    }

    /// Pixels for a new selection. On the bottom layer, with "Transparent selection"
    /// off, the selection carries the Background tile color like classic Paint, so
    /// moving it covers what's underneath (with it on, only the drawing moves).
    fn selection_pixels(&self, s: &Settings, r: IRect) -> Pixmap {
        let mut pix = pixels::copy_rect(&self.image, r);
        if self.active == 0 && self.background_visible && !s.transparent_selection {
            let all = IRect::from_size(pix.width(), pix.height());
            pixels::under_color_region(&mut pix, self.background, all);
        }
        pix
    }

    pub fn select_all(&mut self, s: &Settings) {
        self.select_rect(s, self.bounds());
    }

    pub fn select_freeform(&mut self, s: &Settings, pts: &[Pos2]) {
        self.commit_overlay(s);
        if pts.len() < 3 {
            return;
        }
        let bb = Rect::from_points(pts);
        let r = IRect::new(
            bb.min.x.floor() as i32,
            bb.min.y.floor() as i32,
            bb.max.x.ceil() as i32 + 1,
            bb.max.y.ceil() as i32 + 1,
        )
        .clamp_to(self.width(), self.height());
        if r.width() < 1 || r.height() < 1 {
            return;
        }
        let mut maskpix = new_pixmap(r.width() as u32, r.height() as u32, Color32::TRANSPARENT);
        let mut pb = PathBuilder::new();
        pb.move_to(pts[0].x - r.x0 as f32, pts[0].y - r.y0 as f32);
        for p in &pts[1..] {
            pb.line_to(p.x - r.x0 as f32, p.y - r.y0 as f32);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            maskpix.fill_path(&path, &pixels::paint_for(Color32::WHITE, false), FillRule::Winding, Transform::identity(), None);
        }
        let mask: Vec<bool> = maskpix.data().as_chunks::<4>().0.iter().map(|p| p[3] > 127).collect();
        let mut pix = self.selection_pixels(s, r);
        for (px, m) in pix.data_mut().as_chunks_mut::<4>().0.iter_mut().zip(&mask) {
            if !m {
                px.fill(0);
            }
        }
        let rect = irect_to_rect(r);
        let outline = pts
            .iter()
            .map(|p| pos2((p.x - rect.min.x) / rect.width(), (p.y - rect.min.y) / rect.height()))
            .collect();
        self.overlay = Overlay::Float(Floating {
            pix,
            rect,
            origin: Some((r, Some(mask))),
            origin_cleared: false,
            changed: false,
            tex_dirty: true,
            outline: Some(outline),
            undo: Vec::new(),
            redo: Vec::new(),
            id: new_float_id(),
        });
    }

    pub fn invert_selection(&mut self, s: &Settings) {
        let Some(f) = self.floating() else {
            self.select_all(s);
            return;
        };
        let Some((r, mask)) = f.origin.clone() else { return };
        if f.changed {
            return;
        }
        let (w, h) = (self.width() as i32, self.height() as i32);
        let mut full = vec![true; (w * h) as usize];
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                let inside = match &mask {
                    Some(m) => m[((y - r.y0) * r.width() + (x - r.x0)) as usize],
                    None => true,
                };
                if inside {
                    full[(y * w + x) as usize] = false;
                }
            }
        }
        let b = self.bounds();
        let mut pix = self.image.clone();
        for (px, m) in pix.data_mut().as_chunks_mut::<4>().0.iter_mut().zip(&full) {
            if !m {
                px.fill(0);
            }
        }
        self.overlay = Overlay::Float(Floating {
            pix,
            rect: irect_to_rect(b),
            origin: Some((b, Some(full))),
            origin_cleared: false,
            changed: false,
            tex_dirty: true,
            outline: None,
            undo: Vec::new(),
            redo: Vec::new(),
            id: new_float_id(),
        });
    }

    /// Paste a pixmap as a new floating selection at `at`.
    pub fn paste(&mut self, s: &Settings, pix: Pixmap, at: Pos2) {
        self.commit_overlay(s);
        // Grow the canvas if the pasted image is larger, as Paint does (within the size limit).
        let (pw, ph) = (pix.width(), pix.height());
        let grown_ok = pixels::check_size(pw.max(self.width()), ph.max(self.height())).is_ok();
        if (pw > self.width() || ph > self.height()) && grown_ok {
            self.begin_edit();
            let (nw, nh) = (pw.max(self.width()), ph.max(self.height()));
            self.transform_all(|p, _| pixels::resize_canvas(p, nw, nh, Color32::TRANSPARENT));
        } else {
            // The pasted pixels end up in the active layer only.
            self.begin_region_edit(self.bounds());
        }
        let at = pos2(
            at.x.clamp(0.0, self.width().saturating_sub(pw) as f32).round(),
            at.y.clamp(0.0, self.height().saturating_sub(ph) as f32).round(),
        );
        self.overlay = Overlay::Float(Floating {
            rect: Rect::from_min_size(at, vec2(pw as f32, ph as f32)),
            pix,
            origin: None,
            origin_cleared: true,
            changed: true,
            tex_dirty: true,
            outline: None,
            undo: Vec::new(),
            redo: Vec::new(),
            id: new_float_id(),
        });
    }

    /// Clear the area a selection was lifted from (first modification of the selection).
    pub fn lift(&mut self, s: &Settings) {
        let Some(f) = self.floating() else { return };
        if f.origin_cleared {
            return;
        }
        let (r, mask) = f.origin.clone().expect("origin");
        // Only the active layer changes (here and where the selection is later stamped).
        self.begin_region_edit(self.bounds());
        let c = self.background_for(s);
        match &mask {
            None if c == Color32::TRANSPARENT => pixels::clear_region(&mut self.image, r),
            _ => {
                for y in r.y0..r.y1 {
                    for x in r.x0..r.x1 {
                        let inside = mask.as_ref().is_none_or(|m| m[((y - r.y0) * r.width() + (x - r.x0)) as usize]);
                        if inside {
                            pixels::set_pixel(&mut self.image, x, y, c.to_array());
                        }
                    }
                }
            }
        }
        self.refresh(r);
        if let Some(f) = self.floating_mut() {
            f.origin_cleared = true;
            f.changed = true;
        }
    }

    /// Selection pixels as they will be stamped (respecting transparent selection).
    pub fn effective_float(&self, s: &Settings) -> Option<Pixmap> {
        let f = self.floating()?;
        let mut p = f.sized();
        if s.transparent_selection {
            pixels::key_out(&mut p, s.color2);
        }
        Some(p)
    }

    /// Stamp the selection onto the canvas at its current place and keep it floating
    /// (Ctrl+drag copies, Shift+drag smears). `record` adds an undo step.
    pub fn stamp_float(&mut self, s: &Settings, record: bool) {
        let Some(f) = self.floating() else { return };
        if !f.origin_cleared {
            // The pixels are still in the canvas: leaving them there *is* the copy. The
            // selection only gets stamped again once it is actually moved.
            if record {
                self.begin_region_edit(self.bounds());
            }
            let f = self.floating_mut().unwrap();
            f.origin_cleared = true;
            return;
        }
        let Some(p) = self.effective_float(s) else { return };
        let r = self.floating().unwrap().rect;
        if record {
            self.begin_region_edit(self.bounds());
            if let Some(f) = self.floating_mut() {
                f.undo.clear();
                f.redo.clear();
            }
        }
        pixels::draw_scaled(&mut self.image, &p, r.min.x, r.min.y, r.width(), r.height());
        self.refresh(IRect::from_points((r.min.x, r.min.y), (r.max.x, r.max.y), 2.0));
    }

    pub fn delete_selection(&mut self, s: &Settings) {
        if self.floating().is_none() {
            return;
        }
        self.lift(s);
        self.overlay = Overlay::None;
        self.clear_float_layer();
    }

    /// Finish whatever overlay is active, baking it into the image.
    pub fn commit_overlay(&mut self, s: &Settings) {
        match std::mem::replace(&mut self.overlay, Overlay::None) {
            Overlay::None => {}
            Overlay::Stroke => {
                // A stroke interrupted (e.g. by Ctrl+Z while drawing) still gets its step.
                if let Some(bb) = self.layer_bbox {
                    self.begin_region_edit(bb);
                }
                self.commit_layer();
            }
            Overlay::Shape(_) => {
                if let Some(bb) = self.layer_bbox {
                    self.begin_region_edit(bb);
                }
                self.commit_layer();
            }
            Overlay::Text(t) => {
                if t.text.is_empty() {
                    if let Some(r) = self.layer_clear() {
                        self.refresh(r);
                    }
                } else {
                    if let Some(bb) = self.layer_bbox {
                        self.begin_region_edit(bb);
                    }
                    self.commit_layer();
                }
            }
            Overlay::Float(mut f) => {
                self.clear_float_layer();
                if f.changed {
                    // The pixels exactly as shown while floating (resized to the selection
                    // the same way), so putting it down changes nothing on screen.
                    let mut p = f.sized();
                    if s.transparent_selection {
                        pixels::key_out(&mut p, s.color2);
                    }
                    let r = f.rect;
                    let dirty = IRect::from_points((r.min.x, r.min.y), (r.max.x, r.max.y), 2.0).clamp_to(self.width(), self.height());
                    if !f.undo.is_empty() && !dirty.is_empty() {
                        let before = pixels::copy_rect(&self.image, dirty);
                        f.redo.clear();
                        f.tex_dirty = true;
                        self.push_step(Step::FloatCommit {
                            state: self.state,
                            layer: self.active,
                            rect: dirty,
                            pix: before,
                            float: Box::new(f),
                        });
                    }
                    pixels::draw_scaled(&mut self.image, &p, r.min.x, r.min.y, r.width(), r.height());
                    if !dirty.is_empty() {
                        self.refresh(dirty);
                    }
                }
            }
        }
        self.render_key.clear();
    }

    /// Drop a pending shape/text without committing.
    pub fn cancel_overlay(&mut self) {
        match &self.overlay {
            Overlay::Shape(_) | Overlay::Text(_) => {
                if let Some(r) = self.layer_clear() {
                    self.refresh(r);
                }
                self.overlay = Overlay::None;
                self.render_key.clear();
            }
            Overlay::Float(f) if !f.changed => {
                self.overlay = Overlay::None;
                self.clear_float_layer();
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------------
    // Whole-image / selection transforms

    /// Apply a pixel transform to the selection if there is one, otherwise to the whole image.
    pub fn transform(&mut self, s: &Settings, f: impl Fn(&Pixmap) -> Pixmap) {
        if matches!(self.overlay, Overlay::Shape(_) | Overlay::Text(_) | Overlay::Stroke) {
            self.commit_overlay(s);
        }
        if let Some(fl) = self.floating() {
            let already_cleared = fl.origin_cleared;
            self.lift(s);
            if already_cleared {
                self.push_float_undo();
            }
            let fl = self.floating_mut().unwrap();
            let np = f(&fl.sized());
            let c = fl.rect.center();
            fl.rect = Rect::from_center_size(c, vec2(np.width() as f32, np.height() as f32));
            fl.rect = Rect::from_min_size(fl.rect.min.round(), fl.rect.size());
            fl.pix = np;
            fl.changed = true;
            fl.tex_dirty = true;
            fl.outline = None;
            return;
        }
        self.begin_edit();
        self.transform_all(|p, _| f(p));
    }

    /// Apply a pixel operation to the selection, or to the active layer only.
    /// Apply `f` to the selection, or to the whole active layer. Returns whether anything changed.
    pub fn apply_active(&mut self, s: &Settings, f: impl Fn(&mut Pixmap)) -> bool {
        if matches!(self.overlay, Overlay::Shape(_) | Overlay::Text(_) | Overlay::Stroke) {
            self.commit_overlay(s);
        }
        if let Some(fl) = self.floating() {
            let already_cleared = fl.origin_cleared;
            self.lift(s);
            if already_cleared {
                self.push_float_undo();
            }
            let fl = self.floating_mut().unwrap();
            fl.pix = fl.sized();
            f(&mut fl.pix);
            fl.changed = true;
            fl.tex_dirty = true;
            return true;
        }
        let mut img = self.image.clone();
        f(&mut img);
        if img.data() == self.image.data() {
            return false; // nothing changed: no undo step
        }
        self.begin_region_edit(self.bounds());
        self.replace_image(img);
        true
    }

    pub fn crop_to_selection(&mut self, s: &Settings) {
        let Some(mut p) = self.effective_float(s) else { return };
        let f = self.floating().unwrap();
        let (w, h) = (f.rect.width().round().max(1.0) as u32, f.rect.height().round().max(1.0) as u32);
        if (w, h) != (p.width(), p.height()) {
            p = pixels::resize(&p, w, h);
        }
        let mut out = new_pixmap(w, h, self.background_for(s));
        out.draw_pixmap(0, 0, p.as_ref(), &tiny_skia::PixmapPaint::default(), Transform::identity(), None);
        // Other layers are cropped to the same rectangle.
        let r = f.rect;
        let crop = IRect::new(r.min.x.round() as i32, r.min.y.round() as i32, r.min.x.round() as i32 + w as i32, r.min.y.round() as i32 + h as i32);
        // A moved or pasted selection already recorded the state before it; recording
        // again would make the first undo land on the half-done move.
        let recorded = f.origin_cleared;
        self.overlay = Overlay::None;
        self.clear_float_layer();
        if !recorded || !self.widen_last_step() {
            self.begin_edit();
        }
        let active = self.active;
        for (i, l) in self.layers.iter_mut().enumerate() {
            if i != active {
                l.pix = pixels::copy_rect(&l.pix, crop);
            }
        }
        self.replace_image(out);
    }

    pub fn resize_canvas(&mut self, s: &Settings, w: u32, h: u32) {
        self.commit_overlay(s);
        if w == self.width() && h == self.height() {
            return;
        }
        self.begin_edit();
        self.transform_all(|p, _| pixels::resize_canvas(p, w.max(1), h.max(1), Color32::TRANSPARENT));
    }

    /// Fill the image directly (fill tool).
    pub fn flood_fill(&mut self, x: i32, y: i32, c: Color32, tolerance: u8) {
        if let Some((r, mask)) = pixels::flood_region(&self.image, x, y, c, tolerance) {
            self.begin_region_edit(r);
            pixels::fill_mask(&mut self.image, r, &mask, c);
            self.refresh(r);
        }
    }

    pub fn mark_saved(&mut self, path: PathBuf) {
        self.file_size = std::fs::metadata(&path).ok().map(|m| m.len());
        self.path = Some(path);
        self.saved_state = Some(self.state);
    }

    /// Edits since the last save (undoing back to it counts as unmodified).
    pub fn modified(&self) -> bool {
        self.saved_state != Some(self.state)
    }

    /// What closing would lose: saved edits plus a shape, text or moved selection that
    /// hasn't been committed yet.
    pub fn has_unsaved_work(&self) -> bool {
        self.modified()
            || match &self.overlay {
                Overlay::Shape(_) => true,
                Overlay::Text(tb) => !tb.text.is_empty(),
                Overlay::Float(f) => f.changed,
                Overlay::None | Overlay::Stroke => false,
            }
    }

}

pub fn irect_to_rect(r: IRect) -> Rect {
    Rect::from_min_max(pos2(r.x0 as f32, r.y0 as f32), pos2(r.x1 as f32, r.y1 as f32))
}

/// Random sequences of edits, undos and redos, checking that undo and redo always give
/// back exactly the picture they should, and that nothing panics. A failing sequence is
/// shrunk to the fewest steps that still fail, and printed.
///
/// `cargo test` runs a few hundred sequences. For a long run on every core:
/// `PAINTBOX_FUZZ=<count> cargo test --release undo_redo_fuzz -- --nocapture`
/// (`PAINTBOX_FUZZ_FROM=<seed>` starts somewhere else).
#[cfg(test)]
mod fuzz {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            // xorshift64*
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
        fn coord(&mut self) -> f32 {
            self.below(36) as f32 - 2.0
        }
    }

    const COLORS: [Color32; 5] = [Color32::RED, Color32::BLUE, Color32::BLACK, Color32::GREEN, Color32::TRANSPARENT];

    /// One step. Coordinates and layer numbers are taken modulo the document's current
    /// size and layer count when applied, so any shrunk sequence still makes sense.
    #[derive(Clone, Debug)]
    enum Op {
        Stroke(Pos2, Pos2, usize, u8, bool),
        Fill(u32, u32, usize),
        Select(u32, u32, u32, u32),
        Freeform(Vec<Pos2>),
        SelectAll,
        InvertSelection,
        Move(f32, f32),
        /// Drag a handle: stretch or squash the selection.
        Stretch(f32, f32),
        /// The Transparent selection setting.
        Transparent(bool),
        Transform(u8),
        InvertColors,
        Paste(u32, u32, usize, Pos2),
        Commit,
        CtrlDragCopy,
        Delete,
        Crop,
        Escape,
        Resize(u32, u32),
        AddLayer,
        DuplicateLayer,
        DeleteLayer,
        MergeDown,
        ToggleVisible(usize),
        MoveLayer(i32),
        ActiveLayer(usize),
        Background(usize, bool),
        Undo,
        Redo,
        /// Undo this many steps, redo everything, expect the same picture.
        Check(u8),
    }

    fn random_op(r: &mut Rng) -> Op {
        match r.below(33) {
            30 | 31 => Op::Stretch(r.below(9) as f32 - 4.0, r.below(9) as f32 - 4.0),
            32 => Op::Transparent(r.below(2) == 0),
            0..=2 => Op::Stroke(pos2(r.coord(), r.coord()), pos2(r.coord(), r.coord()), r.below(4) as usize, 1 + r.below(3) as u8, r.below(5) == 0),
            3 => Op::Fill(r.below(40) as u32, r.below(40) as u32, r.below(5) as usize),
            4 | 5 => Op::Select(r.below(40) as u32, r.below(40) as u32, 1 + r.below(16) as u32, 1 + r.below(12) as u32),
            6 => Op::Freeform((0..3 + r.below(4)).map(|_| pos2(r.coord(), r.coord())).collect()),
            7 => Op::SelectAll,
            8 => Op::InvertSelection,
            9..=11 => Op::Move(r.below(9) as f32 - 4.0, r.below(9) as f32 - 4.0),
            12 => Op::Transform(r.below(4) as u8),
            13 => Op::InvertColors,
            14 => Op::Paste(1 + r.below(8) as u32, 1 + r.below(8) as u32, r.below(4) as usize, pos2(r.coord(), r.coord())),
            15 => Op::Commit,
            16 => Op::CtrlDragCopy,
            17 => Op::Delete,
            18 => {
                if r.below(2) == 0 {
                    Op::Crop
                } else {
                    Op::Escape
                }
            }
            19 => Op::Resize(8 + r.below(24) as u32, 6 + r.below(18) as u32),
            20 => [Op::AddLayer, Op::DuplicateLayer, Op::DeleteLayer, Op::MergeDown][r.below(4) as usize].clone(),
            21 => match r.below(3) {
                0 => Op::ToggleVisible(r.below(4) as usize),
                1 => Op::MoveLayer(if r.below(2) == 0 { 1 } else { -1 }),
                _ => Op::ActiveLayer(r.below(4) as usize),
            },
            22 => Op::Background(r.below(4) as usize, r.below(3) != 0),
            23..=25 => Op::Undo,
            26 | 27 => Op::Redo,
            _ => Op::Check(1 + r.below(5) as u8),
        }
    }

    /// What the user sees, plus the canvas size: the visible layers over the Background,
    /// with a floating selection at its layer's depth (as the canvas shows it).
    fn picture(d: &Document, s: &Settings) -> (u32, u32, Vec<u8>) {
        let mut active = d.image.clone();
        if let (Some(f), Some(p)) = (d.floating().filter(|_| d.float_shown()), d.effective_float(s)) {
            let r = f.rect;
            pixels::draw_scaled(&mut active, &p, r.min.x, r.min.y, r.width(), r.height());
        }
        let layers = d.layers.iter().enumerate().filter(|(_, l)| l.visible).map(|(i, l)| if i == d.active { &active } else { &l.pix });
        let mut c = pixels::flatten(d.width(), d.height(), layers);
        if d.background_visible {
            pixels::under_color_region(&mut c, d.background, d.bounds());
        }
        (c.width(), c.height(), c.data().to_vec())
    }

    fn describe(a: &(u32, u32, Vec<u8>), b: &(u32, u32, Vec<u8>)) -> String {
        if (a.0, a.1) != (b.0, b.1) {
            return format!("size {}x{} instead of {}x{}", b.0, b.1, a.0, a.1);
        }
        let i = a.2.iter().zip(&b.2).position(|(x, y)| x != y).unwrap_or(0) / 4;
        let (x, y) = (i as u32 % a.0, i as u32 / a.0);
        format!("pixel ({x}, {y}) is {:?} instead of {:?}", &b.2[i * 4..i * 4 + 4], &a.2[i * 4..i * 4 + 4])
    }

    /// Move or nudge the selection the way the canvas and arrow keys do.
    fn move_float(d: &mut Document, s: &Settings, dx: f32, dy: f32) {
        let Some(f) = d.floating() else { return };
        if f.origin_cleared {
            d.push_float_undo();
        }
        d.lift(s);
        if let Some(f) = d.floating_mut() {
            f.rect = f.rect.translate(vec2(dx, dy));
            f.changed = true;
        }
    }

    fn apply(d: &mut Document, s: &mut Settings, op: &Op) -> Result<(), String> {
        let (w, h, n) = (d.width(), d.height(), d.layers.len());
        match op {
            Op::Stroke(a, b, c, size, erase) => {
                d.commit_overlay(s);
                d.begin_stroke(1.0, *erase);
                let dirty = crate::brush::hard_line(&mut d.layer, *a, *b, *size as f32, COLORS[*c]);
                d.layer_touched(dirty);
                d.end_stroke();
            }
            Op::Fill(x, y, c) => {
                d.commit_overlay(s);
                d.flood_fill((x % w) as i32, (y % h) as i32, COLORS[*c], 0);
            }
            Op::Select(x, y, rw, rh) => {
                let (x0, y0) = ((x % w) as i32, (y % h) as i32);
                d.select_rect(s, IRect::new(x0, y0, x0 + *rw as i32, y0 + *rh as i32));
            }
            Op::Freeform(pts) => d.select_freeform(s, pts),
            Op::SelectAll => d.select_all(s),
            Op::InvertSelection => d.invert_selection(s),
            Op::Move(dx, dy) => move_float(d, s, *dx, *dy),
            Op::Stretch(dw, dh) => {
                if let Some(f) = d.floating() {
                    let size = (f.rect.size() + vec2(*dw, *dh)).max(vec2(1.0, 1.0));
                    if f.origin_cleared {
                        d.push_float_undo();
                    }
                    d.lift(s);
                    if let Some(f) = d.floating_mut() {
                        f.rect = Rect::from_min_size(f.rect.min, size);
                        f.changed = true;
                    }
                }
            }
            Op::Transparent(on) => s.transparent_selection = *on,
            Op::Transform(k) => d.transform(s, |p| match k {
                0 => pixels::rotate_cw(p),
                1 => pixels::flip_h(p),
                2 => pixels::flip_v(p),
                _ => pixels::rotate_cw(&pixels::rotate_cw(p)),
            }),
            Op::InvertColors => {
                d.apply_active(s, pixels::invert_colors);
            }
            Op::Paste(pw, ph, c, at) => d.paste(s, new_pixmap(*pw, *ph, COLORS[*c]), *at),
            Op::Commit => d.commit_overlay(s),
            Op::CtrlDragCopy => {
                if d.floating().is_some() {
                    d.stamp_float(s, true);
                    move_float(d, s, 3.0, 2.0);
                }
            }
            Op::Delete => d.delete_selection(s),
            Op::Crop => {
                if d.floating().is_some() {
                    d.crop_to_selection(s);
                }
            }
            Op::Escape => d.cancel_overlay(),
            Op::Resize(nw, nh) => d.resize_canvas(s, *nw, *nh),
            Op::AddLayer => {
                if n < 4 {
                    d.add_layer(s)
                }
            }
            Op::DuplicateLayer => {
                if n < 4 {
                    d.duplicate_layer(s)
                }
            }
            Op::DeleteLayer => {
                if n > 1 {
                    d.delete_layer(s)
                }
            }
            Op::MergeDown => {
                if d.can_merge_down() {
                    d.merge_down(s)
                }
            }
            Op::ToggleVisible(i) => d.toggle_layer_visible(s, i % n),
            Op::MoveLayer(dir) => d.move_layer(s, *dir),
            Op::ActiveLayer(i) => d.set_active_layer(s, i % n),
            Op::Background(c, visible) => d.set_background(COLORS[*c], *visible, true),
            Op::Undo => d.undo(s),
            Op::Redo => d.redo(s),
            Op::Check(k) => {
                if d.can_redo() {
                    return Ok(()); // only from the newest state
                }
                let before = picture(d, s);
                for _ in 0..*k {
                    d.undo(s);
                }
                let mut guard = 0;
                while d.can_redo() && guard < 500 {
                    d.redo(s);
                    guard += 1;
                }
                let after = picture(d, s);
                if after != before {
                    return Err(format!("undo {k} then redo all: {}", describe(&before, &after)));
                }
            }
        }
        Ok(())
    }

    /// Replay `ops` on a fresh w x h document; Err says which rule broke (or what panicked).
    fn replay(w: u32, h: u32, ops: &[Op]) -> Result<(), String> {
        let ops = ops.to_vec();
        let r = std::panic::catch_unwind(move || {
            let mut s = Settings::default();
            let mut d = Document::new(w, h);
            let start = picture(&d, &s);
            for op in &ops {
                apply(&mut d, &mut s, op)?;
            }
            let mut guard = 0;
            while d.can_undo() && guard < 1000 {
                d.undo(&s);
                guard += 1;
            }
            d.commit_overlay(&s);
            let end = picture(&d, &s);
            if end != start {
                return Err(format!("undo everything: {}", describe(&start, &end)));
            }
            Ok(())
        });
        r.unwrap_or_else(|e| {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            Err(format!("panic: {msg}"))
        })
    }

    /// Drop steps while the sequence still fails, so the report is as short as it gets.
    fn shrink(w: u32, h: u32, mut ops: Vec<Op>) -> Vec<Op> {
        let mut chunk = ops.len() / 2;
        while chunk >= 1 {
            let mut i = 0;
            let mut removed = false;
            while i + chunk <= ops.len() {
                let mut shorter = ops.clone();
                shorter.drain(i..i + chunk);
                if replay(w, h, &shorter).is_err() {
                    ops = shorter;
                    removed = true;
                } else {
                    i += chunk;
                }
            }
            if !removed {
                chunk /= 2;
            }
        }
        ops
    }

    fn sequence(seed: u64) -> (u32, u32, Vec<Op>) {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let (w, h) = (12 + r.below(20) as u32, 8 + r.below(16) as u32);
        let len = 20 + r.below(60) as usize;
        (w, h, (0..len).map(|_| random_op(&mut r)).collect())
    }

    /// Replay one shrunk failure with the undo stacks printed after every step:
    /// `PAINTBOX_TRACE=<seed> cargo test --release fuzz_trace -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn fuzz_trace() {
        let seed: u64 = std::env::var("PAINTBOX_TRACE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let (w, h, ops) = sequence(seed);
        let ops = if replay(w, h, &ops).is_err() { shrink(w, h, ops) } else { ops };
        let mut s = Settings::default();
        let mut d = Document::new(w, h);
        let name = |st: &Step| match st {
            Step::Full(_) => "Full",
            Step::Region { .. } => "Region",
            Step::Props { .. } => "Props",
            Step::FloatCommit { .. } => "FloatCommit",
            Step::FloatRecommit { .. } => "FloatRecommit",
        };
        for op in &ops {
            let r = apply(&mut d, &mut s, op);
            let f = d.floating().map(|f| format!("float {:?} undo{} redo{} changed={} cleared={}", f.rect, f.undo.len(), f.redo.len(), f.changed, f.origin_cleared));
            println!("{op:?} -> {r:?}\n    layers={} active={} {:?}\n    undo {:?}\n    redo {:?}", d.layers.len(), d.active, f, d.undo.iter().map(name).collect::<Vec<_>>(), d.redo.iter().map(name).collect::<Vec<_>>());
        }
    }

    #[test]
    fn undo_redo_fuzz() {
        let n: u64 = std::env::var("PAINTBOX_FUZZ").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        let first: u64 = std::env::var("PAINTBOX_FUZZ_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let threads = if n > 1000 { std::thread::available_parallelism().map_or(1, |p| p.get()) as u64 } else { 1 };
        // Panics are caught and reported per sequence; keep the default hook quiet.
        let quiet = n > 1000;
        if quiet {
            std::panic::set_hook(Box::new(|_| {}));
        }
        let failed = std::sync::Arc::new(std::sync::Mutex::new(None::<String>));
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let failed = failed.clone();
                std::thread::spawn(move || {
                    let mut seed = first + t;
                    while seed < first + n && failed.lock().map(|f| f.is_none()).unwrap_or(false) {
                        let (w, h, ops) = sequence(seed);
                        if replay(w, h, &ops).is_err() {
                            let small = shrink(w, h, ops);
                            let why = replay(w, h, &small).err().unwrap_or_default();
                            let steps: Vec<String> = small.iter().map(|o| format!("{o:?}")).collect();
                            let report = format!("seed {seed}, {w}x{h}: {why}\nsteps:\n  {}", steps.join("\n  "));
                            if let Ok(mut f) = failed.lock() {
                                f.get_or_insert(report);
                            }
                            return;
                        }
                        if quiet && (seed - first) % 100_000 < threads {
                            eprintln!("fuzz: {} sequences", seed - first);
                        }
                        seed += threads;
                    }
                })
            })
            .collect();
        for h in handles {
            let _ = h.join();
        }
        if quiet {
            let _ = std::panic::take_hook();
        }
        if let Some(report) = failed.lock().ok().and_then(|f| f.clone()) {
            panic!("{report}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixels::get_pixel;

    /// Pixel of the active layer.
    fn px(d: &Document, x: i32, y: i32) -> Color32 {
        get_pixel(&d.image, x, y).unwrap()
    }

    /// What's visible on screen (layers over the Background tile).
    fn vis(d: &Document, x: i32, y: i32) -> Color32 {
        get_pixel(&d.display, x, y).unwrap()
    }

    #[test]
    fn flood_fill_and_undo_redo() {
        let s = Settings::default();
        let mut d = Document::new(20, 10);
        d.flood_fill(3, 3, Color32::RED, 0);
        assert_eq!(px(&d, 19, 9), Color32::RED);
        assert!(d.modified() && d.can_undo());
        d.undo(&s);
        assert_eq!(px(&d, 19, 9), Color32::TRANSPARENT);
        assert_eq!(vis(&d, 19, 9), Color32::WHITE, "background tile shows through");
        d.redo(&s);
        assert_eq!(px(&d, 0, 0), Color32::RED);
    }

    #[test]
    fn fill_tolerance() {
        let mut d = Document::new(10, 1);
        let mut img = d.image.clone();
        for x in 0..10 {
            let g = 100 + x as u8 * 3; // a gentle gradient
            pixels::set_pixel(&mut img, x, 0, Color32::from_gray(g).to_array());
        }
        d.image = img.clone();
        d.flood_fill(0, 0, Color32::RED, 0);
        assert_eq!(px(&d, 1, 0), Color32::from_gray(103), "exact fill stops at the first change");
        d.image = img;
        d.flood_fill(0, 0, Color32::RED, 30);
        assert_eq!(px(&d, 9, 0), Color32::RED, "tolerance covers the gradient");
        // Filling with a color inside the tolerance must terminate.
        d.flood_fill(0, 0, Color32::from_rgb(250, 10, 10), 255);
    }

    #[test]
    fn stroke_is_committed_through_layer() {
        let mut d = Document::new(30, 30);
        d.begin_stroke(1.0, false);
        let r = crate::brush::hard_line(&mut d.layer, pos2(2.0, 2.0), pos2(20.0, 2.0), 1.0, Color32::BLACK);
        d.layer_touched(r);
        // Not in the image until the stroke ends, but visible in the display buffer.
        assert_eq!(px(&d, 10, 2), Color32::TRANSPARENT);
        assert_eq!(get_pixel(&d.display, 10, 2).unwrap(), Color32::BLACK);
        d.end_stroke();
        assert_eq!(px(&d, 10, 2), Color32::BLACK);
        assert!(d.layer.data().iter().all(|b| *b == 0));
    }

    #[test]
    fn moving_selection_leaves_transparency() {
        let s = Settings { color2: Color32::from_rgb(0, 0, 255), ..Default::default() };
        let mut d = Document::new(40, 40);
        d.flood_fill(0, 0, Color32::WHITE, 0);
        let mut img = d.image.clone();
        pixels::flood_fill(&mut img, 0, 0, Color32::GREEN, 0);
        d.image = img;
        d.select_rect(&s, IRect::new(0, 0, 10, 10));
        d.lift(&s);
        if let Some(f) = d.floating_mut() {
            f.rect = f.rect.translate(vec2(20.0, 20.0));
        }
        d.commit_overlay(&s);
        assert_eq!(px(&d, 5, 5), Color32::TRANSPARENT, "origin erased");
        assert_eq!(vis(&d, 5, 5), Color32::WHITE, "background tile shows through");
        assert_eq!(px(&d, 25, 25), Color32::GREEN, "pixels stamped at new place");
        d.undo(&s);
        assert_eq!(px(&d, 5, 5), Color32::GREEN);
    }

    #[test]
    fn ctrl_drag_leaves_a_copy() {
        let s = Settings::default();
        let mut d = Document::new(40, 40);
        let mut img = d.image.clone();
        pixels::flood_fill(&mut img, 0, 0, Color32::GREEN, 0);
        d.image = img;
        d.select_rect(&s, IRect::new(0, 0, 10, 10));
        d.stamp_float(&s, true);
        d.lift(&s);
        if let Some(f) = d.floating_mut() {
            f.rect = f.rect.translate(vec2(20.0, 20.0));
        }
        d.commit_overlay(&s);
        assert_eq!(px(&d, 5, 5), Color32::GREEN, "original stays");
        assert_eq!(px(&d, 25, 25), Color32::GREEN, "copy placed");
        d.undo(&s);
        assert!(!d.can_undo(), "one undo step for the whole copy-move");
    }

    #[test]
    fn color_eraser_only_replaces_color_1() {
        let mut d = Document::new(20, 3);
        let mut img = d.image.clone();
        for x in 0..10 {
            pixels::set_pixel(&mut img, x, 1, Color32::RED.to_array());
        }
        d.image = img;
        d.begin_stroke(1.0, false);
        let r = crate::brush::color_erase(&mut d.layer, &d.image, pos2(0.0, 1.0), pos2(19.0, 1.0), 1.0, Color32::RED, Color32::BLUE);
        d.layer_touched(r);
        d.end_stroke();
        assert_eq!(px(&d, 5, 1), Color32::BLUE);
        assert_eq!(px(&d, 15, 1), Color32::TRANSPARENT);
    }

    #[test]
    fn layers_composite_hide_merge_and_undo() {
        let s = Settings::default();
        let mut d = Document::new(10, 10);
        d.flood_fill(0, 0, Color32::RED, 0);
        d.add_layer(&s);
        assert_eq!((d.layers.len(), d.active), (2, 1));
        d.begin_stroke(1.0, false);
        let r = crate::brush::hard_line(&mut d.layer, pos2(0.0, 5.0), pos2(9.0, 5.0), 1.0, Color32::BLUE);
        d.layer_touched(r);
        d.end_stroke();
        assert_eq!(vis(&d, 3, 5), Color32::BLUE);
        assert_eq!(vis(&d, 3, 1), Color32::RED, "lower layer visible through the transparent one");
        d.toggle_layer_visible(&s, 1);
        assert_eq!(vis(&d, 3, 5), Color32::RED);
        d.toggle_layer_visible(&s, 1);
        // Erasing on the top layer reveals the layer below.
        d.begin_stroke(1.0, true);
        let r = crate::brush::hard_line(&mut d.layer, pos2(3.0, 5.0), pos2(3.0, 5.0), 1.0, Color32::BLACK);
        d.layer_touched(r);
        d.end_stroke();
        assert_eq!(vis(&d, 3, 5), Color32::RED);
        assert_eq!(vis(&d, 4, 5), Color32::BLUE);
        d.merge_down(&s);
        assert_eq!((d.layers.len(), d.active), (1, 0));
        assert_eq!(px(&d, 4, 5), Color32::BLUE);
        d.undo(&s);
        assert_eq!(d.layers.len(), 2, "undo restores the merged layer");
        // Hiding the background makes the canvas transparent.
        d.set_active_layer(&s, 1);
        d.set_background(Color32::WHITE, false, true);
        assert_eq!(get_pixel(&d.flattened(), 3, 5).unwrap(), Color32::RED);
        d.set_active_layer(&s, 0);
        d.toggle_layer_visible(&s, 0);
        assert_eq!(get_pixel(&d.flattened(), 0, 0).unwrap(), Color32::TRANSPARENT);
    }

    #[test]
    fn duplicate_goes_above_and_ctrl_click_is_a_no_op() {
        let s = Settings::default();
        let mut d = Document::new(10, 10);
        d.duplicate_layer(&s);
        assert_eq!((d.active, d.layers[1].name.as_str()), (1, "Layer 1 copy"));
        // Ctrl+click on a selection without moving must not composite it over itself.
        let mut img = d.image.clone();
        pixels::set_pixel(&mut img, 2, 2, Color32::from_rgba_premultiplied(60, 0, 0, 128).to_array());
        d.image = img;
        d.select_rect(&s, IRect::new(0, 0, 5, 5));
        d.stamp_float(&s, true);
        d.commit_overlay(&s);
        assert_eq!(px(&d, 2, 2).a(), 128, "semi-transparent pixel unchanged");
    }

    #[test]
    fn opaque_selection_covers_what_is_underneath() {
        let mut s = Settings::default();
        let mut d = Document::new(40, 20);
        // A yellow block on the right; select an empty (white-looking) area on the left.
        let mut img = d.image.clone();
        for y in 0..20 {
            for x in 20..40 {
                pixels::set_pixel(&mut img, x, y, Color32::YELLOW.to_array());
            }
        }
        d.image = img;
        d.select_rect(&s, IRect::new(0, 0, 10, 10));
        d.lift(&s);
        if let Some(f) = d.floating_mut() {
            f.rect = f.rect.translate(vec2(25.0, 5.0));
        }
        d.commit_overlay(&s);
        assert_eq!(px(&d, 30, 10), Color32::WHITE, "opaque selection covers the yellow");
        // With transparent selection the yellow shows through.
        s.transparent_selection = true;
        d.select_rect(&s, IRect::new(0, 0, 10, 10));
        d.lift(&s);
        if let Some(f) = d.floating_mut() {
            f.rect = f.rect.translate(vec2(25.0, 0.0));
        }
        d.commit_overlay(&s);
        // Rows 0..5 of the target were not covered by the first move.
        assert_eq!(px(&d, 30, 2), Color32::YELLOW);
    }

    #[test]
    fn undo_back_to_the_saved_state_is_unmodified() {
        let s = Settings::default();
        let mut d = Document::new(4, 4);
        assert!(!d.has_unsaved_work());
        d.set_background(Color32::RED, true, true);
        assert!(d.modified());
        d.undo(&s);
        assert!(!d.modified(), "back at the saved state");
        d.redo(&s);
        assert!(d.modified());
        // A preview that is put back (Background color > Cancel) changes nothing.
        let mut d = Document::new(4, 4);
        d.set_background(Color32::RED, true, false);
        d.set_background(Color32::WHITE, true, false);
        assert!(!d.modified());
    }

    #[test]
    fn pending_shape_counts_as_unsaved() {
        let s = Settings::default();
        let mut d = Document::new(20, 20);
        d.overlay = Overlay::Shape(PendingShape {
            kind: ShapeKind::Rectangle,
            geom: Geom::Boxed(Rect::from_min_max(pos2(2.0, 2.0), pos2(10.0, 10.0))),
            stage: 0,
            swapped: false,
            seed: 1,
        });
        assert!(!d.modified() && d.has_unsaved_work());
        d.render_overlay(&s, &mut FontManager::new());
        d.commit_overlay(&s);
        assert!(d.modified());
        // Its undo step covers just the shape's area and restores it exactly.
        assert!(matches!(d.undo.last(), Some(Step::Region { .. })));
        let drawn = px(&d, 2, 5);
        d.undo(&s);
        assert_eq!(px(&d, 2, 5), Color32::TRANSPARENT);
        assert!(!d.modified());
        d.redo(&s);
        assert_eq!(px(&d, 2, 5), drawn);
    }

    #[test]
    fn region_undo_switches_back_to_its_layer() {
        let s = Settings::default();
        let mut d = Document::new(20, 20);
        d.begin_stroke(1.0, false);
        let r = crate::brush::hard_line(&mut d.layer, pos2(2.0, 2.0), pos2(10.0, 2.0), 1.0, Color32::BLACK);
        d.layer_touched(r);
        d.end_stroke();
        d.add_layer(&s);
        d.set_active_layer(&s, 0);
        d.toggle_layer_visible(&s, 1);
        assert!(matches!(d.undo.last(), Some(Step::Props { .. })));
        d.undo(&s); // visibility
        d.undo(&s); // new layer
        d.undo(&s); // the stroke on layer 0
        assert_eq!(d.layers.len(), 1);
        assert_eq!(px(&d, 5, 2), Color32::TRANSPARENT);
        d.redo(&s);
        assert_eq!(px(&d, 5, 2), Color32::BLACK);
    }

    #[test]
    fn resized_selection_keeps_its_size_when_flipped_or_copied() {
        let s = Settings::default();
        let mut d = Document::new(40, 40);
        d.select_rect(&s, IRect::new(0, 0, 10, 10));
        d.floating_mut().unwrap().rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(20.0, 20.0));
        assert_eq!(d.effective_float(&s).unwrap().width(), 20);
        d.transform(&s, pixels::flip_h);
        assert_eq!(d.floating().unwrap().rect.size(), vec2(20.0, 20.0));
    }

    #[test]
    fn crop_after_moving_undoes_in_one_step() {
        let s = Settings::default();
        let mut d = Document::new(40, 40);
        let mut img = d.image.clone();
        pixels::set_pixel(&mut img, 2, 2, Color32::RED.to_array());
        d.image = img;
        d.select_rect(&s, IRect::new(0, 0, 10, 10));
        d.lift(&s);
        d.floating_mut().unwrap().rect = Rect::from_min_size(pos2(20.0, 20.0), vec2(10.0, 10.0));
        d.crop_to_selection(&s);
        assert_eq!((d.width(), d.height()), (10, 10));
        d.undo(&s);
        assert_eq!((d.width(), d.height()), (40, 40));
        assert_eq!(px(&d, 2, 2), Color32::RED, "original picture back after one undo");
    }

    #[test]
    fn paste_then_crop_undoes_in_one_step() {
        let s = Settings::default();
        for size in [(5, 5), (30, 30)] {
            let mut d = Document::new(20, 20);
            d.paste(&s, new_pixmap(size.0, size.1, Color32::RED), pos2(0.0, 0.0));
            d.crop_to_selection(&s);
            assert_eq!((d.width(), d.height()), size);
            d.undo(&s);
            assert_eq!((d.width(), d.height()), (20, 20), "paste of {size:?}");
            assert_eq!(px(&d, 1, 1), Color32::TRANSPARENT);
            assert!(!d.can_undo(), "one step for the paste and the crop");
        }
    }

    #[test]
    fn moving_on_an_upper_layer_undoes_and_redoes() {
        let s = Settings::default();
        let mut d = Document::new(20, 20);
        d.add_layer(&s);
        let mut img = d.image.clone();
        pixels::set_pixel(&mut img, 1, 1, Color32::RED.to_array());
        d.image = img;
        d.select_rect(&s, IRect::new(0, 0, 4, 4));
        d.lift(&s);
        d.floating_mut().unwrap().rect = Rect::from_min_size(pos2(10.0, 10.0), vec2(4.0, 4.0));
        d.commit_overlay(&s);
        assert_eq!(px(&d, 11, 11), Color32::RED);
        assert_eq!(px(&d, 1, 1), Color32::TRANSPARENT);
        d.set_active_layer(&s, 0);
        d.undo(&s);
        assert_eq!(d.active, 1, "undo goes back to the layer it changed");
        assert_eq!(px(&d, 1, 1), Color32::RED);
        assert_eq!(px(&d, 11, 11), Color32::TRANSPARENT);
        assert_eq!(vis(&d, 1, 1), Color32::RED);
        d.redo(&s);
        assert_eq!(px(&d, 11, 11), Color32::RED);
        assert_eq!(vis(&d, 11, 11), Color32::RED);
        assert_eq!(vis(&d, 1, 1), Color32::WHITE);
    }

    #[test]
    fn background_change_is_undoable() {
        let s = Settings::default();
        let mut d = Document::new(4, 4);
        d.set_background(Color32::RED, true, true);
        assert_eq!(vis(&d, 1, 1), Color32::RED);
        d.undo(&s);
        assert_eq!(vis(&d, 1, 1), Color32::WHITE);
    }

    #[test]
    fn paste_grows_canvas() {
        let s = Settings::default();
        let mut d = Document::new(10, 10);
        d.paste(&s, new_pixmap(30, 5, Color32::RED), pos2(0.0, 0.0));
        d.commit_overlay(&s);
        assert_eq!((d.width(), d.height()), (30, 10));
        assert_eq!(px(&d, 29, 0), Color32::RED);
        assert_eq!(px(&d, 29, 9), Color32::TRANSPARENT);
    }

    #[test]
    fn rotate_and_resize_canvas() {
        let s = Settings::default();
        let mut d = Document::new(30, 10);
        d.transform(&s, pixels::rotate_cw);
        assert_eq!((d.width(), d.height()), (10, 30));
        d.resize_canvas(&s, 50, 60);
        assert_eq!((d.width(), d.height()), (50, 60));
        d.undo(&s);
        d.undo(&s);
        assert_eq!((d.width(), d.height()), (30, 10));
    }

    #[test]
    fn crop_to_selection() {
        let s = Settings::default();
        let mut d = Document::new(40, 40);
        d.select_rect(&s, IRect::new(5, 5, 25, 15));
        d.crop_to_selection(&s);
        assert_eq!((d.width(), d.height()), (20, 10));
    }

    #[test]
    fn shapes_render() {
        let mut s = Settings::default();
        let mut fm = FontManager::new();
        for kind in ShapeKind::ALL {
            let mut d = Document::new(120, 120);
            s.fill = ShapeStyle::Solid;
            let geom = match kind {
                ShapeKind::Line => Geom::Line(pos2(10.0, 10.0), pos2(100.0, 100.0)),
                ShapeKind::Curve => Geom::Curve(pos2(10.0, 10.0), pos2(60.0, 0.0), pos2(60.0, 110.0), pos2(100.0, 100.0)),
                ShapeKind::Polygon => Geom::Polygon(vec![pos2(10.0, 10.0), pos2(100.0, 20.0), pos2(50.0, 100.0)], true),
                _ => Geom::Boxed(Rect::from_min_max(pos2(10.0, 10.0), pos2(110.0, 100.0))),
            };
            d.overlay = Overlay::Shape(PendingShape { kind, geom, stage: 2, swapped: false, seed: 1 });
            d.render_overlay(&s, &mut fm);
            d.commit_overlay(&s);
            let changed = d.image.data().as_chunks::<4>().0.iter().filter(|p| p[3] > 0).count();
            assert!(changed > 50, "{kind:?} drew only {changed} pixels");
        }
    }

    #[test]
    fn save_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("paintbox-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut d = Document::new(16, 8);
        d.flood_fill(0, 0, Color32::from_rgb(10, 200, 30), 0);
        for ext in ["png", "bmp", "jpg", "gif", "tiff", "webp", "ico"] {
            let p = dir.join(format!("t.{ext}"));
            pixels::save(d.image.clone(), &p).unwrap_or_else(|e| panic!("{ext}: {e}"));
            let back = pixels::load(&p).unwrap();
            assert_eq!((back.width(), back.height()), (16, 8), "{ext}");
            let c = get_pixel(&back, 4, 4).unwrap();
            assert!((c.g() as i32 - 200).abs() < 12, "{ext}: {c:?}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn floating_history_stays_within_its_memory_cap() {
        let s = Settings::default();
        let mut d = Document::new(4000, 3000);
        d.paste(&s, new_pixmap(4000, 3000, Color32::RED), pos2(0.0, 0.0));
        // Moves share the pixels: 100 nudges keep one copy, and undo walks them back.
        for _ in 0..100 {
            d.push_float_undo();
            let f = d.floating_mut().unwrap();
            f.rect = f.rect.translate(vec2(1.0, 0.0));
        }
        let f = d.floating().unwrap();
        assert_eq!(f.undo.len(), 100);
        assert!(float_history_bytes(&f.undo) <= 4000 * 3000 * 4);
        for _ in 0..100 {
            d.undo(&s);
        }
        assert_eq!(d.floating().unwrap().rect.min, pos2(0.0, 0.0));
        // Edits that change the pixels each keep a copy, up to the cap (10 x 48 MB > 384 MB).
        for _ in 0..10 {
            d.transform(&s, pixels::rotate_cw);
        }
        assert!(float_history_bytes(&d.floating().unwrap().undo) <= FLOAT_HISTORY_BYTES);
    }

    #[test]
    fn undo_past_a_reopened_selection_then_redo_leaves_one_copy() {
        let s = Settings::default();
        let mut d = Document::new(40, 40);
        d.paste(&s, new_pixmap(4, 4, Color32::RED), pos2(2.0, 2.0));
        d.push_float_undo();
        d.floating_mut().unwrap().rect = Rect::from_min_size(pos2(25.0, 25.0), vec2(4.0, 4.0));
        d.commit_overlay(&s);
        // The selection is in the picture once (or floating) at every step.
        let copies = |d: &Document| {
            [px(d, 3, 3), px(d, 26, 26)].iter().filter(|&&c| c == Color32::RED).count() + d.floating().is_some() as usize
        };
        let mut steps = 0;
        while d.can_undo() {
            d.undo(&s);
            steps += 1;
            assert!(copies(&d) <= 1, "undo {steps}: {} copies", copies(&d));
        }
        assert_eq!(copies(&d), 0);
        // Back and forth in the middle, then all the way forward.
        for op in [true, true, false, true, false, false, true, true, true, true, true, true] {
            if op { d.redo(&s) } else { d.undo(&s) }
            assert!(copies(&d) <= 1, "{}: {} copies", if op { "redo" } else { "undo" }, copies(&d));
        }
        while d.can_redo() {
            d.redo(&s);
            assert_eq!(copies(&d), 1);
        }
        // Everything redone: placed at (25, 25), as before the undos.
        assert!(d.floating().is_none());
        assert_eq!((px(&d, 3, 3), px(&d, 26, 26)), (Color32::TRANSPARENT, Color32::RED));
    }

    #[test]
    fn paste_then_rotate_undoes_rotate_first() {
        let s = Settings::default();
        let mut d = Document::new(20, 20);
        d.paste(&s, new_pixmap(10, 4, Color32::RED), pos2(2.0, 2.0));
        d.transform(&s, pixels::rotate_cw);
        assert_eq!((d.floating().unwrap().pix.width(), d.floating().unwrap().pix.height()), (4, 10));

        // First undo reverts the rotation, keeping the pasted image.
        d.undo(&s);
        assert!(d.floating().is_some(), "pasted image stays after undoing rotate");
        assert_eq!((d.floating().unwrap().pix.width(), d.floating().unwrap().pix.height()), (10, 4));

        // Redo re-applies the rotation.
        d.redo(&s);
        assert_eq!((d.floating().unwrap().pix.width(), d.floating().unwrap().pix.height()), (4, 10));

        // Undo twice removes the rotation and then the paste itself.
        d.undo(&s);
        d.undo(&s);
        assert!(d.floating().is_none());
        assert_eq!(px(&d, 4, 4), Color32::TRANSPARENT);
    }

    #[test]
    fn committed_float_undoes_back_to_floating_then_steps_through_edits() {
        let s = Settings::default();
        let mut d = Document::new(40, 40);
        // 1. Paste at left (2, 2)
        d.paste(&s, new_pixmap(10, 4, Color32::RED), pos2(2.0, 2.0));
        // 2. Move to middle (15, 15)
        d.push_float_undo();
        d.floating_mut().unwrap().rect = Rect::from_min_size(pos2(15.0, 15.0), vec2(10.0, 4.0));
        // 3. Rotate CW (becomes 4x10)
        d.transform(&s, pixels::rotate_cw);
        // 4. Commit to canvas
        d.commit_overlay(&s);
        assert!(d.floating().is_none());
        assert_eq!(px(&d, 19, 17), Color32::RED);

        // 1st Ctrl+Z: lifts back into floating (rotated, at middle)
        d.undo(&s);
        assert!(d.floating().is_some());
        assert_eq!((d.floating().unwrap().pix.width(), d.floating().unwrap().pix.height()), (4, 10));
        assert_eq!(px(&d, 19, 17), Color32::TRANSPARENT);

        // Redo right away re-commits to canvas
        d.redo(&s);
        assert!(d.floating().is_none());
        assert_eq!(px(&d, 19, 17), Color32::RED);

        // Undo back to floating, then undo rotate, then undo move, then undo paste
        d.undo(&s); // back to floating (rotated, middle)
        d.undo(&s); // unrotated, middle (15, 15)
        assert_eq!(d.floating().unwrap().rect.min, pos2(15.0, 15.0));
        assert_eq!((d.floating().unwrap().pix.width(), d.floating().unwrap().pix.height()), (10, 4));

        d.undo(&s); // back to initial paste position (2, 2)
        assert_eq!(d.floating().unwrap().rect.min, pos2(2.0, 2.0));

        d.undo(&s); // removes pasted image completely
        assert!(d.floating().is_none());
        assert_eq!(px(&d, 4, 4), Color32::TRANSPARENT);
    }
}
