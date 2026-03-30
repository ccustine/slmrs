//! Collapsible tree sidebar for navigating TUI views.

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState};

use super::app::ActiveView;
use super::theme;

/// A section in the sidebar tree.
pub struct SidebarSection {
    pub name: &'static str,
    pub expanded: bool,
    pub items: Vec<SidebarItem>,
}

pub struct SidebarItem {
    pub label: &'static str,
    pub view: ActiveView,
}

/// The sidebar tree state.
pub struct Sidebar {
    pub sections: Vec<SidebarSection>,
    pub list_state: ListState,
    /// Flattened index of all visible items (sections + expanded items)
    flat_items: Vec<FlatItem>,
}

#[derive(Clone)]
enum FlatItem {
    Section(usize),
    Item(usize, usize), // section index, item index
}

impl Sidebar {
    pub fn new() -> Self {
        let sections = vec![
            SidebarSection {
                name: "Memories",
                expanded: true,
                items: vec![
                    SidebarItem { label: "Recent", view: ActiveView::Recent },
                    SidebarItem { label: "Recall", view: ActiveView::Recall },
                    SidebarItem { label: "Search", view: ActiveView::Search },
                    SidebarItem { label: "Triage", view: ActiveView::Triage },
                    SidebarItem { label: "Remember", view: ActiveView::Remember },
                ],
            },
            SidebarSection {
                name: "Knowledge",
                expanded: false,
                items: vec![
                    SidebarItem { label: "Graph", view: ActiveView::Graph },
                    SidebarItem { label: "Entities", view: ActiveView::Entities },
                ],
            },
            SidebarSection {
                name: "System",
                expanded: false,
                items: vec![
                    SidebarItem { label: "Status", view: ActiveView::Status },
                    SidebarItem { label: "Health", view: ActiveView::Health },
                    SidebarItem { label: "Math Health", view: ActiveView::MathHealth },
                    SidebarItem { label: "Profiles", view: ActiveView::Profiles },
                    SidebarItem { label: "Mode", view: ActiveView::Mode },
                    SidebarItem { label: "Settings", view: ActiveView::Settings },
                ],
            },
            SidebarSection {
                name: "Learning",
                expanded: false,
                items: vec![
                    SidebarItem { label: "Patterns", view: ActiveView::Patterns },
                    SidebarItem { label: "Outcomes", view: ActiveView::Outcomes },
                ],
            },
            SidebarSection {
                name: "Compliance",
                expanded: false,
                items: vec![
                    SidebarItem { label: "Audit Trail", view: ActiveView::AuditTrail },
                    SidebarItem { label: "Lifecycle", view: ActiveView::Lifecycle },
                    SidebarItem { label: "Export", view: ActiveView::Export },
                ],
            },
        ];

        let mut sidebar = Self {
            sections,
            list_state: ListState::default(),
            flat_items: Vec::new(),
        };
        sidebar.rebuild_flat();
        sidebar.list_state.select(Some(0));
        sidebar
    }

    /// Rebuild the flat list of visible items.
    fn rebuild_flat(&mut self) {
        self.flat_items.clear();
        for (si, section) in self.sections.iter().enumerate() {
            self.flat_items.push(FlatItem::Section(si));
            if section.expanded {
                for (ii, _item) in section.items.iter().enumerate() {
                    self.flat_items.push(FlatItem::Item(si, ii));
                }
            }
        }
    }

    /// Move selection down.
    pub fn next(&mut self) {
        let total = self.flat_items.len();
        if total == 0 { return; }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % total));
    }

    /// Move selection up.
    pub fn previous(&mut self) {
        let total = self.flat_items.len();
        if total == 0 { return; }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some(if i == 0 { total - 1 } else { i - 1 }));
    }

    /// Toggle expand/collapse on a section, or return the ActiveView for an item.
    pub fn select(&mut self) -> Option<ActiveView> {
        let idx = self.list_state.selected()?;
        let flat = self.flat_items.get(idx)?.clone();

        match flat {
            FlatItem::Section(si) => {
                self.sections[si].expanded = !self.sections[si].expanded;
                self.rebuild_flat();
                None
            }
            FlatItem::Item(si, ii) => {
                Some(self.sections[si].items[ii].view)
            }
        }
    }

    /// Expand the selected section (or parent section of selected item).
    pub fn expand(&mut self) {
        if let Some(idx) = self.list_state.selected() {
            if let Some(flat) = self.flat_items.get(idx) {
                let si = match flat {
                    FlatItem::Section(si) => *si,
                    FlatItem::Item(si, _) => *si,
                };
                if !self.sections[si].expanded {
                    self.sections[si].expanded = true;
                    self.rebuild_flat();
                }
            }
        }
    }

    /// Collapse the selected section (or parent section of selected item).
    pub fn collapse(&mut self) {
        if let Some(idx) = self.list_state.selected() {
            if let Some(flat) = self.flat_items.get(idx) {
                let si = match flat {
                    FlatItem::Section(si) => *si,
                    FlatItem::Item(si, _) => *si,
                };
                if self.sections[si].expanded {
                    self.sections[si].expanded = false;
                    self.rebuild_flat();
                    // Move selection to the section header
                    for (i, item) in self.flat_items.iter().enumerate() {
                        if matches!(item, FlatItem::Section(s) if *s == si) {
                            self.list_state.select(Some(i));
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Jump to section by number (1-5).
    pub fn jump_to_section(&mut self, num: usize) {
        if num == 0 || num > self.sections.len() { return; }
        let target_si = num - 1;
        for (i, item) in self.flat_items.iter().enumerate() {
            if matches!(item, FlatItem::Section(s) if *s == target_si) {
                self.list_state.select(Some(i));
                return;
            }
        }
    }

    /// Get the currently selected ActiveView (if an item is selected).
    pub fn selected_view(&self) -> Option<ActiveView> {
        let idx = self.list_state.selected()?;
        match self.flat_items.get(idx)? {
            FlatItem::Item(si, ii) => Some(self.sections[*si].items[*ii].view),
            FlatItem::Section(_) => None,
        }
    }

    /// Render the sidebar.
    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect, active_view: ActiveView, focused: bool) {
        let items: Vec<ListItem> = self.flat_items.iter().map(|flat| {
            match flat {
                FlatItem::Section(si) => {
                    let section = &self.sections[*si];
                    let arrow = if section.expanded { "v" } else { ">" };
                    let line = Line::from(vec![
                        Span::styled(
                            format!(" {} {}", arrow, section.name),
                            Style::new().fg(theme::BLUE).add_modifier(Modifier::BOLD),
                        ),
                    ]);
                    ListItem::new(line)
                }
                FlatItem::Item(si, ii) => {
                    let item = &self.sections[*si].items[*ii];
                    let is_active = item.view == active_view;
                    let style = if is_active {
                        Style::new().fg(theme::FG_BRIGHT).bg(theme::SELECTION)
                    } else {
                        Style::new().fg(theme::FG)
                    };
                    let line = Line::from(vec![
                        Span::styled(format!("   {}", item.label), style),
                    ]);
                    ListItem::new(line)
                }
            }
        }).collect();

        let border_color = if focused { theme::BLUE } else { theme::BORDER };
        let highlight = if focused {
            Style::new().add_modifier(Modifier::REVERSED)
        } else {
            Style::new().fg(theme::MUTED)
        };

        let list = List::new(items)
            .block(
                Block::bordered()
                    .border_style(Style::new().fg(border_color))
                    .style(Style::new().bg(theme::BG))
            )
            .highlight_style(highlight);

        frame.render_stateful_widget(list, area, &mut self.list_state);
    }
}
