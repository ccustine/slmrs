//! Braille-dot canvas for rendering 2D scatter plots in the terminal.
//!
//! Unicode braille characters (U+2800-U+28FF) encode a 2x4 dot grid per
//! character cell, giving 2x horizontal and 4x vertical sub-pixel resolution.
//!
//! Dot layout per character:
//!   ⠁(1)  ⠈(8)
//!   ⠂(2)  ⠐(16)
//!   ⠄(4)  ⠠(32)
//!   ⡀(64) ⢀(128)

use ratatui::style::Color;

/// A dot on the canvas with a position and color.
#[derive(Clone)]
pub struct CanvasDot {
    pub x: f32,
    pub y: f32,
    pub color: Color,
    pub label: Option<String>,
}

/// An edge between two dots.
pub struct CanvasEdge {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub color: Color,
}

/// A braille canvas that maps floating-point coordinates to braille characters.
pub struct BrailleCanvas {
    /// Width in character cells
    width: usize,
    /// Height in character cells
    height: usize,
    /// Dot buffer: each cell stores bit pattern + color of last dot
    cells: Vec<(u8, Color)>,
    /// Viewport bounds
    pub x_min: f32,
    pub x_max: f32,
    pub y_min: f32,
    pub y_max: f32,
}

// Braille dot bit positions for (col, row) within a character cell
// col: 0=left, 1=right
// row: 0=top, 3=bottom
const DOT_BITS: [[u8; 4]; 2] = [
    [0x01, 0x02, 0x04, 0x40], // left column: dots 1,2,3,7
    [0x08, 0x10, 0x20, 0x80], // right column: dots 4,5,6,8
];

impl BrailleCanvas {
    /// Create a canvas for a terminal area of given character dimensions.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            cells: vec![(0, Color::White); width * height],
            x_min: -1.0,
            x_max: 1.0,
            y_min: -1.0,
            y_max: 1.0,
        }
    }

    /// Set the viewport bounds.
    pub fn set_bounds(&mut self, x_min: f32, x_max: f32, y_min: f32, y_max: f32) {
        self.x_min = x_min;
        self.x_max = x_max;
        self.y_min = y_min;
        self.y_max = y_max;
    }

    /// Auto-fit bounds to the given dots with some padding.
    pub fn fit_to_dots(&mut self, dots: &[CanvasDot]) {
        if dots.is_empty() {
            return;
        }
        let mut x_min = f32::MAX;
        let mut x_max = f32::MIN;
        let mut y_min = f32::MAX;
        let mut y_max = f32::MIN;
        for dot in dots {
            x_min = x_min.min(dot.x);
            x_max = x_max.max(dot.x);
            y_min = y_min.min(dot.y);
            y_max = y_max.max(dot.y);
        }
        // Add 10% padding
        let x_pad = (x_max - x_min).max(0.1) * 0.1;
        let y_pad = (y_max - y_min).max(0.1) * 0.1;
        self.x_min = x_min - x_pad;
        self.x_max = x_max + x_pad;
        self.y_min = y_min - y_pad;
        self.y_max = y_max + y_pad;
    }

    /// Clear the canvas.
    pub fn clear(&mut self) {
        for cell in &mut self.cells {
            *cell = (0, Color::White);
        }
    }

    /// Plot a single dot at floating-point coordinates.
    pub fn plot(&mut self, x: f32, y: f32, color: Color) {
        // Map to sub-pixel coordinates
        // Each character cell is 2 dots wide, 4 dots tall
        let sub_w = (self.width * 2) as f32;
        let sub_h = (self.height * 4) as f32;

        let sx = ((x - self.x_min) / (self.x_max - self.x_min) * sub_w) as isize;
        let sy = ((y - self.y_min) / (self.y_max - self.y_min) * sub_h) as isize;

        if sx < 0 || sx >= sub_w as isize || sy < 0 || sy >= sub_h as isize {
            return; // Out of bounds
        }

        let sx = sx as usize;
        let sy = sy as usize;

        // Which character cell
        let cx = sx / 2;
        let cy = sy / 4;

        // Which dot within the cell
        let dx = sx % 2; // 0=left, 1=right
        let dy = sy % 4; // 0=top, 3=bottom

        if cx < self.width && cy < self.height {
            let idx = cy * self.width + cx;
            self.cells[idx].0 |= DOT_BITS[dx][dy];
            self.cells[idx].1 = color; // Last dot's color wins
        }
    }

    /// Plot a line between two points using Bresenham's algorithm in sub-pixel space.
    pub fn plot_line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, color: Color) {
        let sub_w = (self.width * 2) as f32;
        let sub_h = (self.height * 4) as f32;

        let sx1 = ((x1 - self.x_min) / (self.x_max - self.x_min) * sub_w) as i32;
        let sy1 = ((y1 - self.y_min) / (self.y_max - self.y_min) * sub_h) as i32;
        let sx2 = ((x2 - self.x_min) / (self.x_max - self.x_min) * sub_w) as i32;
        let sy2 = ((y2 - self.y_min) / (self.y_max - self.y_min) * sub_h) as i32;

        // Bresenham's line algorithm
        let dx = (sx2 - sx1).abs();
        let dy = -(sy2 - sy1).abs();
        let step_x: i32 = if sx1 < sx2 { 1 } else { -1 };
        let step_y: i32 = if sy1 < sy2 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = sx1;
        let mut y = sy1;

        let max_steps = (dx.abs() + dy.abs() + 1) as usize;
        for _ in 0..max_steps.min(5000) {
            // Plot this sub-pixel
            if x >= 0 && x < sub_w as i32 && y >= 0 && y < sub_h as i32 {
                let ux = x as usize;
                let uy = y as usize;
                let cx = ux / 2;
                let cy = uy / 4;
                let dx_dot = ux % 2;
                let dy_dot = uy % 4;
                if cx < self.width && cy < self.height {
                    let idx = cy * self.width + cx;
                    self.cells[idx].0 |= DOT_BITS[dx_dot][dy_dot];
                    // Only set color if cell was empty (dots keep their color)
                    if self.cells[idx].1 == Color::White {
                        self.cells[idx].1 = color;
                    }
                }
            }

            if x == sx2 && y == sy2 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += step_x;
            }
            if e2 <= dx {
                err += dx;
                y += step_y;
            }
        }
    }

    /// Render the canvas to lines of styled spans for ratatui.
    pub fn to_lines(&self) -> Vec<ratatui::text::Line<'static>> {
        let mut lines = Vec::with_capacity(self.height);
        for row in 0..self.height {
            let mut spans = Vec::with_capacity(self.width);
            for col in 0..self.width {
                let idx = row * self.width + col;
                let (bits, color) = self.cells[idx];
                let ch = char::from_u32(0x2800 + bits as u32).unwrap_or(' ');
                spans.push(ratatui::text::Span::styled(
                    ch.to_string(),
                    ratatui::style::Style::new().fg(color),
                ));
            }
            lines.push(ratatui::text::Line::from(spans));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_canvas() {
        let canvas = BrailleCanvas::new(10, 5);
        let lines = canvas.to_lines();
        assert_eq!(lines.len(), 5);
        // All characters should be U+2800 (empty braille)
        for line in &lines {
            for span in line.spans.iter() {
                assert_eq!(span.content.as_ref(), "\u{2800}");
            }
        }
    }

    #[test]
    fn test_plot_single_dot() {
        let mut canvas = BrailleCanvas::new(10, 5);
        canvas.set_bounds(0.0, 1.0, 0.0, 1.0);
        canvas.plot(0.5, 0.5, Color::Green);

        let lines = canvas.to_lines();
        // At least one non-empty cell should exist
        let has_dot = lines.iter().any(|line| {
            line.spans.iter().any(|span| span.content.as_ref() != "\u{2800}")
        });
        assert!(has_dot, "Canvas should have at least one dot");
    }

    #[test]
    fn test_fit_to_dots() {
        let mut canvas = BrailleCanvas::new(20, 10);
        let dots = vec![
            CanvasDot { x: -0.5, y: -0.3, color: Color::Blue, label: None },
            CanvasDot { x: 0.8, y: 0.9, color: Color::Green, label: None },
        ];
        canvas.fit_to_dots(&dots);

        assert!(canvas.x_min < -0.5);
        assert!(canvas.x_max > 0.8);
        assert!(canvas.y_min < -0.3);
        assert!(canvas.y_max > 0.9);
    }

    #[test]
    fn test_plot_line() {
        let mut canvas = BrailleCanvas::new(20, 10);
        canvas.set_bounds(0.0, 1.0, 0.0, 1.0);
        canvas.plot_line(0.0, 0.0, 1.0, 1.0, Color::Cyan);

        let lines = canvas.to_lines();
        let dot_count: usize = lines.iter().map(|line| {
            line.spans.iter().filter(|span| span.content.as_ref() != "\u{2800}").count()
        }).sum();
        assert!(dot_count > 3, "Diagonal line should fill multiple cells");
    }

    #[test]
    fn test_out_of_bounds_ignored() {
        let mut canvas = BrailleCanvas::new(5, 5);
        canvas.set_bounds(0.0, 1.0, 0.0, 1.0);
        // These should not panic
        canvas.plot(-1.0, -1.0, Color::Red);
        canvas.plot(2.0, 2.0, Color::Red);
        canvas.plot(0.5, 0.5, Color::Green);
    }
}
