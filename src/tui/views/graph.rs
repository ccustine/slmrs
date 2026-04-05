//! Knowledge graph view - braille-dot scatter plot of facts with edges.
//!
//! Projects 8D Langevin positions to 2D using the first two dimensions,
//! renders as a braille-dot scatter plot with edges drawn between connected
//! facts. Nodes colored by fact type.

use std::collections::HashMap;

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Wrap};

use crate::engine::MemoryEngine;
use crate::models::{AssociationEdge, AtomicFact, EdgeType, FactType, GraphEdge};
use crate::tui::theme;
use crate::tui::widgets::braille::{BrailleCanvas, CanvasDot};

pub struct GraphView {
    /// Facts that have Langevin positions
    facts: Vec<AtomicFact>,
    /// All graph edges for the profile
    edges: Vec<GraphEdge>,
    /// 2D projected dots (parallel to facts vec)
    dots: Vec<CanvasDot>,
    /// Index of the currently selected/nearest dot
    selected: Option<usize>,
    /// Zoom level (1.0 = fit all, higher = more zoomed in)
    zoom: f32,
    /// Pan offset in data coordinates
    pan_x: f32,
    pan_y: f32,
    /// Filter by fact type (None = show all)
    filter_type: Option<FactType>,
}

impl GraphView {
    pub fn new() -> Self {
        Self {
            facts: Vec::new(),
            edges: Vec::new(),
            dots: Vec::new(),
            selected: None,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            filter_type: None,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        // Load facts with Langevin positions
        match engine.db.get_facts_by_profile(&engine.profile_id, 500) {
            Ok(all_facts) => {
                self.facts = all_facts
                    .into_iter()
                    .filter(|f| f.langevin_position.is_some())
                    .collect();
            }
            Err(e) => {
                tracing::error!("Failed to load graph facts: {}", e);
                self.facts.clear();
            }
        }

        // Load graph_edges + association_edges (merged)
        let mut all_edges = Vec::new();
        match engine.db.get_edges_by_profile(&engine.profile_id) {
            Ok(edges) => all_edges.extend(edges),
            Err(e) => tracing::error!("Failed to load graph edges: {}", e),
        }
        match engine.db.get_all_association_edges(&engine.profile_id) {
            Ok(assoc_edges) => {
                all_edges.extend(assoc_edges.into_iter().map(association_to_graph_edge));
            }
            Err(e) => tracing::error!("Failed to load association edges: {}", e),
        }
        self.edges = all_edges;

        // Project to 2D and create dots
        self.project_dots();

        if !self.dots.is_empty() && self.selected.is_none() {
            self.selected = Some(0);
        }
    }

    /// Project 8D Langevin positions to 2D using first two dimensions.
    fn project_dots(&mut self) {
        self.dots = self
            .facts
            .iter()
            .map(|fact| {
                let pos = fact.langevin_position.as_ref().unwrap();
                let x = if pos.len() > 0 { pos[0] } else { 0.0 };
                let y = if pos.len() > 1 { pos[1] } else { 0.0 };

                let color = fact_type_color(&fact.fact_type);

                CanvasDot {
                    x,
                    y,
                    color,
                    label: Some(truncate(&fact.content, 30)),
                }
            })
            .collect();
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;
        match key {
            // Zoom
            KeyCode::Char('+') | KeyCode::Char('=') => {
                self.zoom = (self.zoom * 1.3).min(20.0);
            }
            KeyCode::Char('-') => {
                self.zoom = (self.zoom / 1.3).max(0.1);
            }
            // Pan
            KeyCode::Up => self.pan_y -= 0.05 / self.zoom,
            KeyCode::Down => self.pan_y += 0.05 / self.zoom,
            KeyCode::Left => self.pan_x -= 0.05 / self.zoom,
            KeyCode::Right => self.pan_x += 0.05 / self.zoom,
            // Navigate between nodes
            KeyCode::Char('j') => self.select_next(),
            KeyCode::Char('k') => self.select_prev(),
            // Filter by fact type
            KeyCode::Char('f') => self.cycle_filter(),
            // Reset view
            KeyCode::Char('0') => {
                self.zoom = 1.0;
                self.pan_x = 0.0;
                self.pan_y = 0.0;
                self.filter_type = None;
            }
            // Refresh
            KeyCode::Char('R') => self.load(engine),
            _ => {}
        }
    }

    fn select_next(&mut self) {
        if self.dots.is_empty() {
            return;
        }
        let i = self.selected.unwrap_or(0);
        self.selected = Some((i + 1) % self.dots.len());
    }

    fn select_prev(&mut self) {
        if self.dots.is_empty() {
            return;
        }
        let i = self.selected.unwrap_or(0);
        self.selected = Some(if i == 0 { self.dots.len() - 1 } else { i - 1 });
    }

    fn cycle_filter(&mut self) {
        self.filter_type = match self.filter_type {
            None => Some(FactType::Semantic),
            Some(FactType::Semantic) => Some(FactType::Episodic),
            Some(FactType::Episodic) => Some(FactType::Opinion),
            Some(FactType::Opinion) => Some(FactType::Temporal),
            Some(FactType::Temporal) => None,
        };
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        if self.facts.is_empty() {
            let empty = Paragraph::new(
                "No facts with Langevin positions found.\nRun recall/store to build positions.\nPress R to refresh.",
            )
            .style(Style::new().fg(theme::MUTED))
            .block(
                Block::bordered()
                    .title("Knowledge Graph")
                    .border_style(Style::new().fg(theme::BORDER)),
            );
            frame.render_widget(empty, area);
            return;
        }

        let [graph_area, info_area] = Layout::vertical([
            Constraint::Fill(1),
            Constraint::Length(6),
        ])
        .areas(area);

        // Render braille graph
        let graph_block = Block::bordered()
            .title(self.graph_title())
            .border_style(Style::new().fg(theme::BORDER));
        let inner = graph_block.inner(graph_area);
        frame.render_widget(graph_block, graph_area);

        if inner.width < 4 || inner.height < 2 {
            return;
        }

        let mut canvas = BrailleCanvas::new(inner.width as usize, inner.height as usize);

        // Determine which dots to show (apply filter)
        let visible_indices: Vec<usize> = self
            .facts
            .iter()
            .enumerate()
            .filter(|(_, f)| {
                self.filter_type
                    .as_ref()
                    .map_or(true, |ft| f.fact_type == *ft)
            })
            .map(|(i, _)| i)
            .collect();

        let visible_dots: Vec<&CanvasDot> = visible_indices
            .iter()
            .map(|&i| &self.dots[i])
            .collect();

        if visible_dots.is_empty() {
            let msg = Paragraph::new("No facts match the current filter.")
                .style(Style::new().fg(theme::MUTED));
            frame.render_widget(msg, inner);
            return;
        }

        // Fit canvas to visible dots, then apply zoom/pan
        let refs: Vec<CanvasDot> = visible_dots.iter().map(|d| (*d).clone()).collect();
        canvas.fit_to_dots(&refs);

        // Apply zoom (shrink viewport around center)
        if self.zoom != 1.0 {
            let cx = (canvas.x_min + canvas.x_max) / 2.0 + self.pan_x;
            let cy = (canvas.y_min + canvas.y_max) / 2.0 + self.pan_y;
            let hw = (canvas.x_max - canvas.x_min) / 2.0 / self.zoom;
            let hh = (canvas.y_max - canvas.y_min) / 2.0 / self.zoom;
            canvas.set_bounds(cx - hw, cx + hw, cy - hh, cy + hh);
        } else if self.pan_x != 0.0 || self.pan_y != 0.0 {
            canvas.x_min += self.pan_x;
            canvas.x_max += self.pan_x;
            canvas.y_min += self.pan_y;
            canvas.y_max += self.pan_y;
        }

        // Build a lookup from fact_id -> dot index for edge drawing
        let fact_id_to_idx: HashMap<&str, usize> = self
            .facts
            .iter()
            .enumerate()
            .map(|(i, f)| (f.fact_id.as_str(), i))
            .collect();

        // Draw edges first (so dots overlay them)
        for edge in &self.edges {
            let src_idx = fact_id_to_idx.get(edge.source_id.as_str());
            let tgt_idx = fact_id_to_idx.get(edge.target_id.as_str());
            if let (Some(&si), Some(&ti)) = (src_idx, tgt_idx) {
                // Only draw if both endpoints are visible
                if visible_indices.contains(&si) && visible_indices.contains(&ti) {
                    let edge_color = edge_type_color(&edge.edge_type);
                    canvas.plot_line(
                        self.dots[si].x,
                        self.dots[si].y,
                        self.dots[ti].x,
                        self.dots[ti].y,
                        edge_color,
                    );
                }
            }
        }

        // Draw dots (nodes) on top
        for &i in &visible_indices {
            canvas.plot(self.dots[i].x, self.dots[i].y, self.dots[i].color);
        }

        // Highlight selected dot (plot it larger - 3x3 sub-pixels)
        if let Some(sel) = self.selected {
            if visible_indices.contains(&sel) {
                let d = &self.dots[sel];
                for ox in [-0.003, 0.0, 0.003] {
                    for oy in [-0.003, 0.0, 0.003] {
                        canvas.plot(d.x + ox, d.y + oy, theme::FG_BRIGHT);
                    }
                }
            }
        }

        // Render canvas
        let lines = canvas.to_lines();
        let graph_widget = Paragraph::new(lines);
        frame.render_widget(graph_widget, inner);

        // Info panel - show selected fact details + legend
        let info_block = Block::bordered()
            .border_style(Style::new().fg(theme::BORDER));
        let info_inner = info_block.inner(info_area);
        frame.render_widget(info_block, info_area);

        let mut info_lines = Vec::new();

        // Selected fact info
        if let Some(sel) = self.selected {
            if let Some(fact) = self.facts.get(sel) {
                info_lines.push(Line::from(vec![
                    Span::styled(
                        truncate(&fact.content, info_inner.width as usize - 2),
                        Style::new().fg(theme::FG_BRIGHT),
                    ),
                ]));
                info_lines.push(Line::from(vec![
                    Span::styled("Type: ", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:?}", fact.fact_type),
                        Style::new().fg(fact_type_color(&fact.fact_type)),
                    ),
                    Span::styled("  ID: ", Style::new().fg(theme::MUTED)),
                    Span::styled(&fact.fact_id, Style::new().fg(theme::FG)),
                ]));
            }
        }

        // Legend + controls
        let filter_str = match &self.filter_type {
            Some(ft) => format!("{:?}", ft),
            None => "all".to_string(),
        };
        info_lines.push(Line::from(vec![
            Span::styled("Nodes: ", Style::new().fg(theme::MUTED)),
            Span::styled(format!("{}", visible_indices.len()), Style::new().fg(theme::FG)),
            Span::styled("  Edges: ", Style::new().fg(theme::MUTED)),
            Span::styled(format!("{}", self.edges.len()), Style::new().fg(theme::FG)),
            Span::styled("  Filter: ", Style::new().fg(theme::MUTED)),
            Span::styled(&filter_str, Style::new().fg(theme::CYAN)),
            Span::styled(format!("  Zoom: {:.1}x", self.zoom), Style::new().fg(theme::MUTED)),
        ]));
        info_lines.push(Line::from(vec![
            Span::styled(" sem", Style::new().fg(theme::BLUE).add_modifier(Modifier::BOLD)),
            Span::styled(" epi", Style::new().fg(theme::GREEN).add_modifier(Modifier::BOLD)),
            Span::styled(" opi", Style::new().fg(theme::PURPLE).add_modifier(Modifier::BOLD)),
            Span::styled(" tmp", Style::new().fg(theme::ORANGE).add_modifier(Modifier::BOLD)),
            Span::styled("  +/-:zoom  arrows:pan  f:filter  j/k:select  0:reset", Style::new().fg(theme::MUTED)),
        ]));

        let info_widget = Paragraph::new(info_lines).wrap(Wrap { trim: false });
        frame.render_widget(info_widget, info_inner);
    }

    fn graph_title(&self) -> String {
        format!(
            "Knowledge Graph ({} nodes, {} edges)",
            self.facts.len(),
            self.edges.len()
        )
    }
}

fn fact_type_color(ft: &FactType) -> ratatui::style::Color {
    match ft {
        FactType::Semantic => theme::BLUE,
        FactType::Episodic => theme::GREEN,
        FactType::Opinion => theme::PURPLE,
        FactType::Temporal => theme::ORANGE,
    }
}

fn edge_type_color(et: &EdgeType) -> ratatui::style::Color {
    match et {
        EdgeType::Entity => theme::CYAN,
        EdgeType::Temporal => theme::ORANGE,
        EdgeType::Semantic => theme::BLUE,
        EdgeType::Causal => theme::GREEN,
        EdgeType::Contradiction => theme::RED,
        EdgeType::Supersedes => theme::PURPLE,
    }
}

/// Convert an AssociationEdge to a GraphEdge for unified rendering.
fn association_to_graph_edge(ae: AssociationEdge) -> GraphEdge {
    GraphEdge {
        edge_id: ae.edge_id,
        profile_id: ae.profile_id,
        source_id: ae.source_fact_id,
        target_id: ae.target_fact_id,
        edge_type: EdgeType::Semantic, // cosine-similarity based
        weight: ae.weight,
        created_at: ae.created_at,
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else if max > 3 {
        format!("{}...", &s[..max - 3])
    } else {
        s[..max].to_string()
    }
}
