//! Interactive 3-tab `ratatui` inspector for GGUF files.

use std::collections::BTreeSet;
use std::io::{self, Stdout};
use std::path::Path;
use std::time::Duration;

use crossterm::cursor::Show;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    BarChart, Block, Borders, Cell, Gauge, Paragraph, Row, Table, TableState, Tabs, Wrap,
};
use ratatui::{Frame, Terminal};

use crate::error::Result;
use crate::fit::{self, FitOptions, FitReport, FitVerdict, QuantBreakdown};
use crate::gguf::{GgufFile, GgufValue};

/// Maximum array items included in the compact single-line table summary.
const SUMMARY_ARRAY_ITEMS: usize = 5;

/// Maximum array items formatted in the expandable preview pane.
const PREVIEW_ARRAY_ITEMS: usize = 100;

/// Maximum string characters included in the compact table summary.
const SUMMARY_STRING_CHARS: usize = 80;

/// Maximum string characters included in the expanded preview pane.
const PREVIEW_STRING_CHARS: usize = 4096;

/// Active inspector tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    /// `[1] Overview & Memory Fit`.
    Overview,
    /// `[2] Metadata KV Browser`.
    Metadata,
    /// `[3] Tensor Breakdown`.
    Tensors,
}

impl Tab {
    /// Ordered tabs shown in the top bar.
    pub const ALL: [Self; 3] = [Self::Overview, Self::Metadata, Self::Tensors];

    /// Zero-based index for `Tabs::select`.
    pub const fn index(self) -> usize {
        match self {
            Self::Overview => 0,
            Self::Metadata => 1,
            Self::Tensors => 2,
        }
    }

    /// Next tab with wrap-around.
    pub const fn next(self) -> Self {
        match self {
            Self::Overview => Self::Metadata,
            Self::Metadata => Self::Tensors,
            Self::Tensors => Self::Overview,
        }
    }

    /// Previous tab with wrap-around.
    pub const fn prev(self) -> Self {
        match self {
            Self::Overview => Self::Tensors,
            Self::Metadata => Self::Overview,
            Self::Tensors => Self::Metadata,
        }
    }

    /// Tab title displayed in the header bar.
    pub const fn title(self) -> &'static str {
        match self {
            Self::Overview => "[1] Overview & Fit",
            Self::Metadata => "[2] Metadata KV",
            Self::Tensors => "[3] Tensors",
        }
    }
}

/// Keyboard input mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    /// Navigation and action hotkeys.
    Normal,
    /// Live substring search input (`/`).
    Search,
}

/// Sort ordering for the Tensor Breakdown table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorSort {
    /// Ascending byte offset (file layout order).
    OffsetAsc,
    /// Descending encoded byte size.
    SizeDesc,
    /// Ascending lexicographical tensor name.
    NameAsc,
    /// Ascending quantization type label, then name.
    DtypeAsc,
}

impl TensorSort {
    /// Cycles to the next sort mode.
    pub const fn next(self) -> Self {
        match self {
            Self::OffsetAsc => Self::SizeDesc,
            Self::SizeDesc => Self::NameAsc,
            Self::NameAsc => Self::DtypeAsc,
            Self::DtypeAsc => Self::OffsetAsc,
        }
    }

    /// Short display label for the control bar.
    pub const fn label(self) -> &'static str {
        match self {
            Self::OffsetAsc => "Offset",
            Self::SizeDesc => "Size desc",
            Self::NameAsc => "Name",
            Self::DtypeAsc => "Dtype",
        }
    }
}

/// Layer grouping/filter selection for the Tensor Breakdown tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerFilter {
    /// Show every tensor.
    All,
    /// Show non-block global tensors (e.g. `token_embd.weight`, `output_norm.weight`).
    Globals,
    /// Show tensors belonging to transformer block `blk.<n>.*`.
    Block(usize),
}

impl LayerFilter {
    /// Display label for the control bar.
    pub fn label(self) -> String {
        match self {
            Self::All => "All".to_string(),
            Self::Globals => "Globals".to_string(),
            Self::Block(n) => format!("blk.{n}"),
        }
    }

    /// Returns `true` if a tensor with parsed layer `tensor_layer` matches this filter.
    pub const fn matches(self, tensor_layer: Option<usize>) -> bool {
        match self {
            Self::All => true,
            Self::Globals => tensor_layer.is_none(),
            Self::Block(n) => matches!(tensor_layer, Some(layer) if layer == n),
        }
    }
}

/// Prepared metadata KV row with bounded summary and expandable preview text.
#[derive(Debug, Clone)]
pub struct KvEntry {
    /// Metadata key string.
    pub key: String,
    /// Value type name (e.g. `STRING`, `ARRAY`, `UINT32`).
    pub value_type: String,
    /// Compact single-line representation for the table.
    pub summary: String,
    /// Expanded representation (bounded to `PREVIEW_ARRAY_ITEMS` (100) for arrays).
    pub expanded: String,
    /// Whether the summary was truncated or benefits from expanding the preview pane.
    pub is_expandable: bool,
}

/// Prepared tensor row for the Tensor Breakdown table.
#[derive(Debug, Clone)]
pub struct TensorRow {
    /// Tensor name.
    pub name: String,
    /// Formatted GGML dimensions `[ne0, ne1, ...]`.
    pub shape: String,
    /// Quantization type name.
    pub dtype: String,
    /// Exact encoded byte size (0 if invalid/overflow).
    pub size_bytes: u64,
    /// Byte offset relative to `tensor_data_start`.
    pub offset: u64,
    /// Optional transformer block index parsed from `blk.<n>.*`.
    pub layer: Option<usize>,
}

/// Pure, testable TUI state for `ggufkit inspect`.
pub struct App {
    /// Header title (filename or label).
    pub title: String,
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Full file length in bytes.
    pub file_bytes: u64,
    /// Effective tensor alignment.
    pub alignment: usize,
    /// Aligned start offset of tensor payloads.
    pub tensor_data_start: u64,
    /// Architecture name (`general.architecture` or `"unknown"`).
    pub architecture: String,
    /// Optional `general.name`.
    pub model_name: Option<String>,
    /// Total element count across all tensors.
    pub total_params: u64,
    /// Total encoded weight bytes across all tensors.
    pub weights_bytes: u64,
    /// Quantization mix sorted descending by bytes.
    pub quant_breakdown: Vec<QuantBreakdown>,
    /// Computed memory-fit report when architecture metadata is present.
    pub fit_report: Option<FitReport>,
    /// Error message when memory-fit calculation cannot run (e.g. metadata-only file).
    pub fit_error: Option<String>,
    /// Host total RAM in bytes.
    pub host_total_ram_bytes: u64,
    /// Host available RAM in bytes.
    pub host_available_ram_bytes: u64,
    /// Currently visible tab.
    pub active_tab: Tab,
    /// Current keyboard input mode.
    pub input_mode: InputMode,
    /// Signals the event loop to exit.
    pub should_quit: bool,
    /// Vertical scroll offset for the fit matrix on Tab 1.
    pub overview_scroll: usize,
    /// All metadata KV rows.
    pub kv_entries: Vec<KvEntry>,
    /// Active substring query on Tab 2.
    pub kv_search: String,
    /// Indices into `kv_entries` matching `kv_search`.
    pub kv_filtered: Vec<usize>,
    /// Selected index within `kv_filtered`.
    pub kv_selected: usize,
    /// Whether Tab 2's expanded preview pane is toggled open.
    pub kv_preview_expanded: bool,
    /// All tensor directory rows.
    pub tensors: Vec<TensorRow>,
    /// Active substring query on Tab 3.
    pub tensor_search: String,
    /// Active sort order on Tab 3.
    pub tensor_sort: TensorSort,
    /// Available layer filters (`All`, `Globals`, `blk.0`, ...).
    pub layer_filters: Vec<LayerFilter>,
    /// Currently selected index inside `layer_filters`.
    pub layer_filter_idx: usize,
    /// Sorted & filtered indices into `tensors`.
    pub tensor_filtered: Vec<usize>,
    /// Selected index within `tensor_filtered`.
    pub tensor_selected: usize,
}

impl App {
    /// Builds inspector state from an opened [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile, label: Option<String>, fit_options: &FitOptions) -> Self {
        let title = sanitize_single_line(&label.unwrap_or_else(|| "GGUF Inspector".to_string()));
        let model_name = gguf
            .get_metadata("general.name")
            .and_then(GgufValue::as_str)
            .map(sanitize_single_line);

        let (fit_report, fit_error) = match fit::calculate_fit(gguf, fit_options) {
            Ok(report) => (Some(report), None),
            Err(err) => (None, Some(sanitize_single_line(&err.to_string()))),
        };
        let architecture = gguf
            .get_metadata("general.architecture")
            .and_then(GgufValue::as_str)
            .map(sanitize_single_line)
            .or_else(|| {
                fit_report
                    .as_ref()
                    .map(|r| sanitize_single_line(&r.model.architecture))
            })
            .unwrap_or_else(|| "unknown".to_string());

        let (total_params, weights_bytes, quant_breakdown, host_total, host_avail) =
            if let Some(ref report) = fit_report {
                (
                    report.model.total_params,
                    report.model.weights_bytes,
                    report.model.quant_breakdown.clone(),
                    report.host_total_ram_bytes,
                    report.host_available_ram_bytes,
                )
            } else {
                let (params, bytes, breakdown) = summarize_tensors_fallback(gguf);
                let mut sys = sysinfo::System::new();
                sys.refresh_memory();
                (
                    params,
                    bytes,
                    breakdown,
                    sys.total_memory(),
                    sys.available_memory(),
                )
            };

        let kv_entries: Vec<KvEntry> = gguf
            .metadata()
            .iter()
            .map(|(k, v)| build_kv_entry(k, v))
            .collect();
        let kv_filtered: Vec<usize> = (0..kv_entries.len()).collect();

        let mut layer_set = BTreeSet::new();
        let tensors: Vec<TensorRow> = gguf
            .tensors()
            .iter()
            .map(|info| {
                let layer = parse_layer_index(&info.name);
                if let Some(n) = layer {
                    layer_set.insert(n);
                }
                let shape = format!(
                    "[{}]",
                    info.dims
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                TensorRow {
                    name: sanitize_single_line(&info.name),
                    shape,
                    dtype: info.ggml_type.name().to_string(),
                    size_bytes: info.byte_size().unwrap_or(0),
                    offset: info.offset,
                    layer,
                }
            })
            .collect();

        let mut layer_filters = vec![LayerFilter::All, LayerFilter::Globals];
        layer_filters.extend(layer_set.into_iter().map(LayerFilter::Block));

        let mut app = Self {
            title,
            version: gguf.header().version,
            file_bytes: gguf.file_len(),
            alignment: gguf.alignment(),
            tensor_data_start: gguf.tensor_data_start(),
            architecture,
            model_name,
            total_params,
            weights_bytes,
            quant_breakdown,
            fit_report,
            fit_error,
            host_total_ram_bytes: host_total,
            host_available_ram_bytes: host_avail,
            active_tab: Tab::Overview,
            input_mode: InputMode::Normal,
            should_quit: false,
            overview_scroll: 0,
            kv_entries,
            kv_search: String::new(),
            kv_filtered,
            kv_selected: 0,
            kv_preview_expanded: false,
            tensors,
            tensor_search: String::new(),
            tensor_sort: TensorSort::OffsetAsc,
            layer_filters,
            layer_filter_idx: 0,
            tensor_filtered: Vec::new(),
            tensor_selected: 0,
        };
        app.refresh_tensor_view();
        app
    }

    /// Returns the currently active layer filter.
    pub fn active_layer_filter(&self) -> LayerFilter {
        self.layer_filters
            .get(self.layer_filter_idx)
            .copied()
            .unwrap_or(LayerFilter::All)
    }

    /// Processes a single terminal key event.
    pub fn handle_key(&mut self, key: KeyEvent) {
        if key.kind != KeyEventKind::Press {
            return;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'))
        {
            self.should_quit = true;
            return;
        }

        match self.input_mode {
            InputMode::Search => self.handle_search_key(key),
            InputMode::Normal => self.handle_normal_key(key),
        }
    }

    fn handle_search_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                match self.active_tab {
                    Tab::Metadata => {
                        self.kv_search.clear();
                        self.refresh_kv_filter();
                    }
                    Tab::Tensors => {
                        self.tensor_search.clear();
                        self.refresh_tensor_view();
                    }
                    Tab::Overview => {}
                }
                self.input_mode = InputMode::Normal;
            }
            KeyCode::Enter => {
                self.input_mode = InputMode::Normal;
            }
            KeyCode::Backspace => match self.active_tab {
                Tab::Metadata => {
                    self.kv_search.pop();
                    self.refresh_kv_filter();
                }
                Tab::Tensors => {
                    self.tensor_search.pop();
                    self.refresh_tensor_view();
                }
                Tab::Overview => {}
            },
            KeyCode::Char(c)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
                    && !c.is_control() =>
            {
                match self.active_tab {
                    Tab::Metadata => {
                        self.kv_search.push(c);
                        self.refresh_kv_filter();
                    }
                    Tab::Tensors => {
                        self.tensor_search.push(c);
                        self.refresh_tensor_view();
                    }
                    Tab::Overview => {}
                }
            }
            _ => {}
        }
    }

    fn handle_normal_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => self.should_quit = true,
            KeyCode::Char('1') => self.active_tab = Tab::Overview,
            KeyCode::Char('2') => self.active_tab = Tab::Metadata,
            KeyCode::Char('3') => self.active_tab = Tab::Tensors,
            KeyCode::Tab | KeyCode::Right => self.active_tab = self.active_tab.next(),
            KeyCode::BackTab | KeyCode::Left => self.active_tab = self.active_tab.prev(),
            KeyCode::Char('j') | KeyCode::Down => self.move_selection(1),
            KeyCode::Char('k') | KeyCode::Up => self.move_selection(-1),
            KeyCode::PageDown => self.move_selection(10),
            KeyCode::PageUp => self.move_selection(-10),
            KeyCode::Char('g') | KeyCode::Home => self.jump_start(),
            KeyCode::Char('G') | KeyCode::End => self.jump_end(),
            KeyCode::Char('/') if matches!(self.active_tab, Tab::Metadata | Tab::Tensors) => {
                self.input_mode = InputMode::Search;
            }
            KeyCode::Enter | KeyCode::Char(' ') if self.active_tab == Tab::Metadata => {
                if !self.kv_filtered.is_empty() {
                    self.kv_preview_expanded = !self.kv_preview_expanded;
                }
            }
            KeyCode::Char('s') if self.active_tab == Tab::Tensors => {
                self.tensor_sort = self.tensor_sort.next();
                self.refresh_tensor_view();
            }
            KeyCode::Char('l')
                if self.active_tab == Tab::Tensors && !self.layer_filters.is_empty() =>
            {
                let len = self.layer_filters.len();
                self.layer_filter_idx = ((self.layer_filter_idx % len) + 1) % len;
                self.refresh_tensor_view();
            }
            _ => {}
        }
    }

    fn current_list_len(&self) -> usize {
        match self.active_tab {
            Tab::Overview => self
                .fit_report
                .as_ref()
                .map(|r| r.matrix.len())
                .unwrap_or(0),
            Tab::Metadata => self.kv_filtered.len(),
            Tab::Tensors => self.tensor_filtered.len(),
        }
    }

    fn move_selection(&mut self, delta: isize) {
        let len = self.current_list_len();
        if len == 0 {
            return;
        }
        let max_idx = len - 1;
        let current = match self.active_tab {
            Tab::Overview => &mut self.overview_scroll,
            Tab::Metadata => &mut self.kv_selected,
            Tab::Tensors => &mut self.tensor_selected,
        };
        let next = if delta >= 0 {
            current.saturating_add(delta as usize).min(max_idx)
        } else {
            current.saturating_sub(delta.unsigned_abs())
        };
        *current = next;
    }

    fn jump_start(&mut self) {
        match self.active_tab {
            Tab::Overview => self.overview_scroll = 0,
            Tab::Metadata => self.kv_selected = 0,
            Tab::Tensors => self.tensor_selected = 0,
        }
    }

    fn jump_end(&mut self) {
        let len = self.current_list_len();
        let last = len.saturating_sub(1);
        match self.active_tab {
            Tab::Overview => self.overview_scroll = last,
            Tab::Metadata => self.kv_selected = last,
            Tab::Tensors => self.tensor_selected = last,
        }
    }

    fn refresh_kv_filter(&mut self) {
        let needle = self.kv_search.to_lowercase();
        self.kv_filtered = self
            .kv_entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                needle.is_empty()
                    || entry.key.to_lowercase().contains(&needle)
                    || entry.value_type.to_lowercase().contains(&needle)
                    || entry.summary.to_lowercase().contains(&needle)
            })
            .map(|(i, _)| i)
            .collect();
        if self.kv_filtered.is_empty() {
            self.kv_selected = 0;
            self.kv_preview_expanded = false;
        } else if self.kv_selected >= self.kv_filtered.len() {
            self.kv_selected = self.kv_filtered.len() - 1;
        }
    }

    fn refresh_tensor_view(&mut self) {
        let needle = self.tensor_search.to_lowercase();
        let filter = self.active_layer_filter();
        let mut indices: Vec<usize> = self
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, row)| {
                filter.matches(row.layer)
                    && (needle.is_empty()
                        || row.name.to_lowercase().contains(&needle)
                        || row.dtype.to_lowercase().contains(&needle))
            })
            .map(|(i, _)| i)
            .collect();

        let tensors = &self.tensors;
        match self.tensor_sort {
            TensorSort::OffsetAsc => {
                indices.sort_by(|&a, &b| {
                    tensors[a]
                        .offset
                        .cmp(&tensors[b].offset)
                        .then_with(|| tensors[a].name.cmp(&tensors[b].name))
                });
            }
            TensorSort::SizeDesc => {
                indices.sort_by(|&a, &b| {
                    tensors[b]
                        .size_bytes
                        .cmp(&tensors[a].size_bytes)
                        .then_with(|| tensors[a].name.cmp(&tensors[b].name))
                });
            }
            TensorSort::NameAsc => {
                indices.sort_by(|&a, &b| tensors[a].name.cmp(&tensors[b].name));
            }
            TensorSort::DtypeAsc => {
                indices.sort_by(|&a, &b| {
                    tensors[a]
                        .dtype
                        .cmp(&tensors[b].dtype)
                        .then_with(|| tensors[a].name.cmp(&tensors[b].name))
                });
            }
        }

        self.tensor_filtered = indices;
        if self.tensor_filtered.is_empty() {
            self.tensor_selected = 0;
        } else if self.tensor_selected >= self.tensor_filtered.len() {
            self.tensor_selected = self.tensor_filtered.len() - 1;
        }
    }
}

/// Parses transformer block index from tensor names such as `blk.12.attn_q.weight`.
pub fn parse_layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let digits = rest.split('.').next()?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok()
}

fn is_disallowed_tui_char(c: char) -> bool {
    c.is_control() || matches!(c, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
}

fn sanitize_single_line(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if is_disallowed_tui_char(c) => {
                for escaped in c.escape_default() {
                    out.push(escaped);
                }
            }
            c => out.push(c),
        }
    }
    out
}

fn sanitize_multiline_preview(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                    out.push('\n');
                } else {
                    out.push_str("\\r");
                }
            }
            '\n' => out.push('\n'),
            '\t' => out.push_str("    "),
            '\0' => out.push_str("\\0"),
            c if is_disallowed_tui_char(c) => {
                for escaped in c.escape_default() {
                    out.push(escaped);
                }
            }
            c => out.push(c),
        }
    }
    out
}

fn summarize_tensors_fallback(gguf: &GgufFile) -> (u64, u64, Vec<QuantBreakdown>) {
    use std::collections::BTreeMap;

    let mut total_params = 0u64;
    let mut weights_bytes = 0u64;
    let mut by_type: BTreeMap<&'static str, (usize, u64, u64)> = BTreeMap::new();

    for info in gguf.tensors() {
        let elems = info.num_elements().unwrap_or(0);
        let bytes = info.byte_size().unwrap_or(0);
        total_params = total_params.saturating_add(elems);
        weights_bytes = weights_bytes.saturating_add(bytes);
        let entry = by_type.entry(info.ggml_type.name()).or_insert((0, 0, 0));
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(elems);
        entry.2 = entry.2.saturating_add(bytes);
    }

    let mut breakdown: Vec<QuantBreakdown> = by_type
        .into_iter()
        .map(
            |(ggml_type, (tensor_count, element_count, bytes))| QuantBreakdown {
                ggml_type: ggml_type.to_string(),
                tensor_count,
                element_count,
                bytes,
            },
        )
        .collect();
    breakdown.sort_by(|a, b| {
        b.bytes
            .cmp(&a.bytes)
            .then_with(|| a.ggml_type.cmp(&b.ggml_type))
    });
    (total_params, weights_bytes, breakdown)
}

fn build_kv_entry(key: &str, value: &GgufValue) -> KvEntry {
    let value_type = value.value_type().name().to_string();
    let (summary, expanded, is_expandable) = format_value_bounded(value);
    KvEntry {
        key: sanitize_single_line(key),
        value_type,
        summary,
        expanded,
        is_expandable,
    }
}

fn format_scalar_compact(value: &GgufValue) -> String {
    match value {
        GgufValue::Uint8(v) => v.to_string(),
        GgufValue::Int8(v) => v.to_string(),
        GgufValue::Uint16(v) => v.to_string(),
        GgufValue::Int16(v) => v.to_string(),
        GgufValue::Uint32(v) => v.to_string(),
        GgufValue::Int32(v) => v.to_string(),
        GgufValue::Float32(v) => format!("{v}"),
        GgufValue::Bool(v) => v.to_string(),
        GgufValue::String(s) => {
            let (bounded, _) = truncate_chars(s, SUMMARY_STRING_CHARS);
            format!("{bounded:?}")
        }
        GgufValue::Array(items) => format!("[array; {} items]", items.len()),
        GgufValue::Uint64(v) => v.to_string(),
        GgufValue::Int64(v) => v.to_string(),
        GgufValue::Float64(v) => format!("{v}"),
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> (String, bool) {
    let mut chars = text.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        (format!("{prefix}..."), true)
    } else {
        (prefix, false)
    }
}

fn format_value_bounded(value: &GgufValue) -> (String, String, bool) {
    match value {
        GgufValue::String(s) => {
            let (summary_raw, truncated) = truncate_chars(s, SUMMARY_STRING_CHARS);
            let (expanded_raw, _) = truncate_chars(s, PREVIEW_STRING_CHARS);
            let is_expandable = truncated || s.chars().any(is_disallowed_tui_char);
            (
                sanitize_single_line(&summary_raw),
                sanitize_multiline_preview(&expanded_raw),
                is_expandable,
            )
        }
        GgufValue::Array(items) => {
            let total = items.len();
            let head: Vec<String> = items
                .iter()
                .take(SUMMARY_ARRAY_ITEMS)
                .map(format_scalar_compact)
                .collect();
            let summary = if total > SUMMARY_ARRAY_ITEMS {
                format!("[{total} items] {}, ...", head.join(", "))
            } else {
                format!("[{}]", head.join(", "))
            };
            let preview_items: Vec<String> = items
                .iter()
                .take(PREVIEW_ARRAY_ITEMS)
                .enumerate()
                .map(|(idx, item)| format!("[{idx}] {}", format_scalar_compact(item)))
                .collect();
            let mut expanded = if total > PREVIEW_ARRAY_ITEMS {
                format!(
                    "Array length: {total} (showing first {PREVIEW_ARRAY_ITEMS}; {} more items truncated)\n{}",
                    total - PREVIEW_ARRAY_ITEMS,
                    preview_items.join("\n")
                )
            } else {
                format!("Array length: {total}\n{}", preview_items.join("\n"))
            };
            if total > PREVIEW_ARRAY_ITEMS {
                expanded.push_str(&format!(
                    "\n... ({} more items truncated)",
                    total - PREVIEW_ARRAY_ITEMS
                ));
            }
            (summary, expanded, total > SUMMARY_ARRAY_ITEMS)
        }
        other => {
            let text = format_scalar_compact(other);
            (text.clone(), text, false)
        }
    }
}

/// RAII guard that restores terminal raw mode, alternate screen, and cursor visibility on drop.
struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(stdout, EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(err.into());
        }
        let backend = CrosstermBackend::new(stdout);
        let terminal = match Terminal::new(backend) {
            Ok(term) => term,
            Err(err) => {
                let mut out = io::stdout();
                let _ = execute!(out, LeaveAlternateScreen, Show);
                let _ = disable_raw_mode();
                return Err(err.into());
            }
        };
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen, Show);
        let _ = self.terminal.show_cursor();
    }
}

/// Renders the entire inspector UI into `frame`.
pub fn draw(frame: &mut Frame<'_>, app: &App) {
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3.min(area.height)),
            Constraint::Min(0),
            Constraint::Length(u16::from(area.height >= 4)),
        ])
        .split(area);

    let titles: Vec<Line<'_>> = Tab::ALL
        .iter()
        .map(|t| Line::from(Span::raw(t.title())))
        .collect();
    let title = sanitize_single_line(&app.title);
    let tabs = Tabs::new(titles)
        .select(app.active_tab.index())
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(format!(" ggufkit — {title} ")),
        )
        .highlight_style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        );
    frame.render_widget(tabs, chunks[0]);

    if chunks[1].width > 0 && chunks[1].height > 0 {
        match app.active_tab {
            Tab::Overview => draw_overview(frame, chunks[1], app),
            Tab::Metadata => draw_metadata(frame, chunks[1], app),
            Tab::Tensors => draw_tensors(frame, chunks[1], app),
        }
    }

    if chunks[2].height > 0 {
        let footer_text = match (app.input_mode, app.active_tab) {
            (InputMode::Search, _) => "Search: type to filter | Enter: keep | Esc: clear",
            (InputMode::Normal, Tab::Overview) => {
                "1/2/3/Tab: switch tabs | j/k/PgUp/PgDn/g/G: scroll matrix | q/Esc: quit"
            }
            (InputMode::Normal, Tab::Metadata) => {
                "1/2/3/Tab: tabs | /: search | Enter/Space: toggle preview | j/k: move | q: quit"
            }
            (InputMode::Normal, Tab::Tensors) => {
                "1/2/3/Tab: tabs | /: search | s: sort | l: layer | j/k: move | q: quit"
            }
        };
        let footer = Paragraph::new(footer_text).style(Style::default().fg(Color::DarkGray));
        frame.render_widget(footer, chunks[2]);
    }
}

fn verdict_style(verdict: FitVerdict) -> Style {
    match verdict {
        FitVerdict::Fits => Style::default().fg(Color::Green),
        FitVerdict::Tight => Style::default().fg(Color::Yellow),
        FitVerdict::Oom => Style::default().fg(Color::Red),
    }
}

fn draw_overview(frame: &mut Frame<'_>, area: Rect, app: &App) {
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(7.min(area.height)),
            Constraint::Length(7.min(area.height.saturating_sub(7))),
            Constraint::Min(0),
        ])
        .split(area);

    if sections[0].height > 0 {
        let top_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
            .split(sections[0]);

        let model_name = app
            .model_name
            .as_deref()
            .map(sanitize_single_line)
            .unwrap_or_else(|| "<unnamed>".to_string());
        let architecture = sanitize_single_line(&app.architecture);
        let arch_line = if let Some(ref report) = app.fit_report {
            format!(
                "Layers: {} | Embd: {} | Heads: {}/{} | HeadDim: {}",
                report.model.n_layers,
                report.model.n_embd,
                report.model.n_heads,
                report.model.n_kv_heads,
                report.model.head_dim
            )
        } else {
            "Architecture hyperparameters unavailable".to_string()
        };
        let summary_lines = vec![
            Line::from(vec![
                Span::styled("Model: ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(model_name),
            ]),
            Line::from(vec![
                Span::styled("Arch:  ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(format!(
                    "{architecture} (GGUF v{}, align {})",
                    app.version, app.alignment
                )),
            ]),
            Line::from(vec![
                Span::styled("Size:  ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(format!(
                    "{} params | {} weights | {} file",
                    fit::format_params(app.total_params),
                    fit::format_bytes(app.weights_bytes),
                    fit::format_bytes(app.file_bytes),
                )),
            ]),
            Line::from(arch_line),
            Line::from(format!(
                "Tensors: {} | Metadata KVs: {}",
                app.tensors.len(),
                app.kv_entries.len()
            )),
        ];
        let summary = Paragraph::new(summary_lines).block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Model Summary "),
        );
        frame.render_widget(summary, top_cols[0]);

        let safe_budget = app
            .fit_report
            .as_ref()
            .map(|r| r.safe_budget_bytes)
            .unwrap_or_else(|| {
                fit::compute_safe_budget(app.host_total_ram_bytes, fit::default_headroom_pct())
            });
        let ratio = if safe_budget == 0 {
            0.0
        } else {
            (app.weights_bytes as f64 / safe_budget as f64).clamp(0.0, 1.0)
        };
        let gauge_color = match fit::classify_verdict(app.weights_bytes, safe_budget) {
            FitVerdict::Fits => Color::Green,
            FitVerdict::Tight => Color::Yellow,
            FitVerdict::Oom => Color::Red,
        };
        let gauge_label = format!(
            "{} / {} safe (RAM: {} free / {} total)",
            fit::format_bytes(app.weights_bytes),
            fit::format_bytes(safe_budget),
            fit::format_bytes(app.host_available_ram_bytes),
            fit::format_bytes(app.host_total_ram_bytes),
        );
        let gauge = Gauge::default()
            .block(Block::default().borders(Borders::ALL).title(" Host RAM "))
            .gauge_style(Style::default().fg(gauge_color))
            .ratio(ratio)
            .label(gauge_label);
        frame.render_widget(gauge, top_cols[1]);
    }

    if sections[1].height >= 3 {
        let block = Block::default()
            .borders(Borders::ALL)
            .title(" Quantization Mix (Weight Share) ");
        if app.quant_breakdown.is_empty() || app.weights_bytes == 0 {
            let empty = Paragraph::new("No tensor weight data").block(block);
            frame.render_widget(empty, sections[1]);
        } else {
            let bar_data: Vec<(&str, u64)> = app
                .quant_breakdown
                .iter()
                .take(8)
                .map(|q| {
                    let pct = (((q.bytes as f64 / app.weights_bytes as f64) * 100.0)
                        .clamp(0.0, 100.0)
                        .round() as u64)
                        .min(100);
                    (q.ggml_type.as_str(), pct)
                })
                .collect();
            let chart = BarChart::default()
                .block(block)
                .data(&bar_data)
                .bar_width(7)
                .bar_gap(2)
                .value_style(
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                )
                .bar_style(Style::default().fg(Color::Cyan))
                .max(100);
            frame.render_widget(chart, sections[1]);
        }
    }

    if sections[2].height >= 3 {
        let block = Block::default()
            .borders(Borders::ALL)
            .title(" Context-Length Memory Fit Matrix (2k -> 128k) ");
        if let Some(ref report) = app.fit_report {
            let header = Row::new(["CONTEXT", "F16 KV", "Q8_0 KV", "Q4_0 KV"]).style(
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            );
            let visible_rows = sections[2].height.saturating_sub(3) as usize;
            let scroll = app
                .overview_scroll
                .min(report.matrix.len().saturating_sub(visible_rows));
            let rows: Vec<Row<'_>> = report
                .matrix
                .iter()
                .skip(scroll)
                .map(|row| {
                    let ctx_label = if row.ctx_len >= 1024 && row.ctx_len % 1024 == 0 {
                        format!("{}k", row.ctx_len / 1024)
                    } else {
                        row.ctx_len.to_string()
                    };
                    let mut cells = Vec::with_capacity(4);
                    cells.push(Cell::from(ctx_label));
                    for entry in &row.entries {
                        cells.push(
                            Cell::from(format!(
                                "{} ({})",
                                fit::format_bytes(entry.total_bytes),
                                entry.verdict
                            ))
                            .style(verdict_style(entry.verdict)),
                        );
                    }
                    Row::new(cells)
                })
                .collect();
            let table = Table::new(
                rows,
                [
                    Constraint::Length(10),
                    Constraint::Percentage(30),
                    Constraint::Percentage(30),
                    Constraint::Percentage(30),
                ],
            )
            .header(header)
            .block(block);
            frame.render_widget(table, sections[2]);
        } else {
            let msg = app
                .fit_error
                .as_deref()
                .map(sanitize_single_line)
                .unwrap_or_else(|| "Memory fit matrix unavailable".to_string());
            let fallback = Paragraph::new(format!("Fit matrix unavailable: {msg}")).block(block);
            frame.render_widget(fallback, sections[2]);
        }
    }
}

fn draw_metadata(frame: &mut Frame<'_>, area: Rect, app: &App) {
    let show_preview = app.kv_preview_expanded && !app.kv_filtered.is_empty() && area.height >= 12;
    let preview_height = if show_preview {
        (area.height / 3).clamp(5, 12)
    } else {
        0
    };

    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3.min(area.height)),
            Constraint::Min(0),
            Constraint::Length(preview_height),
        ])
        .split(area);

    if sections[0].height > 0 {
        let search_style = if app.input_mode == InputMode::Search {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        let kv_search = sanitize_single_line(&app.kv_search);
        let prompt = if app.input_mode == InputMode::Search {
            format!("/{kv_search}_")
        } else if kv_search.is_empty() {
            "press '/' to search keys, types, or values".to_string()
        } else {
            format!("/{kv_search}")
        };
        let bar = Paragraph::new(format!(
            "{prompt}   [{} / {} matches]",
            app.kv_filtered.len(),
            app.kv_entries.len()
        ))
        .style(search_style)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Metadata Search "),
        );
        frame.render_widget(bar, sections[0]);
    }

    if sections[1].height >= 3 {
        let header = Row::new(["KEY", "TYPE", "VALUE"]).style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        );
        let rows: Vec<Row<'_>> = app
            .kv_filtered
            .iter()
            .filter_map(|&idx| app.kv_entries.get(idx))
            .map(|entry| {
                let key_text = if entry.is_expandable {
                    format!("+ {}", entry.key)
                } else {
                    format!("  {}", entry.key)
                };
                Row::new([
                    Cell::from(key_text),
                    Cell::from(entry.value_type.as_str()),
                    Cell::from(entry.summary.as_str()),
                ])
            })
            .collect();

        let row_count = rows.len();
        let table = Table::new(
            rows,
            [
                Constraint::Percentage(34),
                Constraint::Length(10),
                Constraint::Percentage(56),
            ],
        )
        .header(header)
        .row_highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Metadata KV Entries (Enter/Space: expand) "),
        );

        let mut state = TableState::default();
        if row_count > 0 {
            state.select(Some(app.kv_selected.min(row_count - 1)));
        }
        frame.render_stateful_widget(table, sections[1], &mut state);
    }

    if show_preview && sections[2].height >= 3 {
        if let Some(entry) = app
            .kv_filtered
            .get(app.kv_selected.min(app.kv_filtered.len() - 1))
            .and_then(|&entry_idx| app.kv_entries.get(entry_idx))
        {
            let preview = Paragraph::new(entry.expanded.as_str())
                .wrap(Wrap { trim: false })
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title(format!(" Preview: {} ({}) ", entry.key, entry.value_type)),
                );
            frame.render_widget(preview, sections[2]);
        }
    }
}

fn draw_tensors(frame: &mut Frame<'_>, area: Rect, app: &App) {
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3.min(area.height)), Constraint::Min(0)])
        .split(area);

    let filtered_bytes: u64 = app
        .tensor_filtered
        .iter()
        .filter_map(|&idx| app.tensors.get(idx))
        .map(|row| row.size_bytes)
        .fold(0u64, u64::saturating_add);

    if sections[0].height > 0 {
        let tensor_search = sanitize_single_line(&app.tensor_search);
        let search_part = if app.input_mode == InputMode::Search {
            format!("/{tensor_search}_")
        } else if tensor_search.is_empty() {
            "/:search".to_string()
        } else {
            format!("/{tensor_search}")
        };
        let style = if app.input_mode == InputMode::Search {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        let controls = Paragraph::new(format!(
            "{search_part}  |  Sort: {} (s)  |  Layer: {} (l)  |  {} / {} tensors ({})",
            app.tensor_sort.label(),
            app.active_layer_filter().label(),
            app.tensor_filtered.len(),
            app.tensors.len(),
            fit::format_bytes(filtered_bytes),
        ))
        .style(style)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Tensor Filter & Sort "),
        );
        frame.render_widget(controls, sections[0]);
    }

    if sections[1].height >= 3 {
        let header = Row::new(["NAME", "SHAPE", "DTYPE", "SIZE", "OFFSET"]).style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        );
        let rows: Vec<Row<'_>> = app
            .tensor_filtered
            .iter()
            .filter_map(|&idx| app.tensors.get(idx))
            .map(|row| {
                Row::new([
                    Cell::from(row.name.as_str()),
                    Cell::from(row.shape.as_str()),
                    Cell::from(row.dtype.as_str()),
                    Cell::from(fit::format_bytes(row.size_bytes)),
                    Cell::from(format!("0x{:x}", row.offset)),
                ])
            })
            .collect();

        let row_count = rows.len();
        let table = Table::new(
            rows,
            [
                Constraint::Percentage(42),
                Constraint::Percentage(18),
                Constraint::Length(10),
                Constraint::Length(12),
                Constraint::Length(14),
            ],
        )
        .header(header)
        .row_highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Tensor Breakdown "),
        );

        let mut state = TableState::default();
        if row_count > 0 {
            state.select(Some(app.tensor_selected.min(row_count - 1)));
        }
        frame.render_stateful_widget(table, sections[1], &mut state);
    }
}

/// Opens a `.gguf` file and runs the interactive 3-tab `ratatui` inspector.
pub fn run_tui(path: impl AsRef<Path>) -> Result<()> {
    let path_ref = path.as_ref();
    let gguf = GgufFile::open(path_ref)?;
    let label = path_ref
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .or_else(|| Some(path_ref.display().to_string()));
    let mut app = App::from_gguf(&gguf, label, &FitOptions::default());
    let mut guard = TerminalGuard::enter()?;

    while !app.should_quit {
        guard.terminal.draw(|frame| draw(frame, &app))?;
        if event::poll(Duration::from_millis(100))? {
            if let Event::Key(key) = event::read()? {
                app.handle_key(key);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{align_up, GgmlType, GGUF_MAGIC};

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl_c() -> KeyEvent {
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
    }

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_sample_gguf() -> GgufFile {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        // 4 tensors: global + blk.10 + blk.2 + blk.0 (to verify numeric layer ordering)
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());

        let write_str_kv = |b: &mut Vec<u8>, k: &str, v: &str| {
            write_string(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            write_string(b, v);
        };
        let write_u32_kv = |b: &mut Vec<u8>, k: &str, v: u32| {
            write_string(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        write_str_kv(&mut buf, "general.architecture", "llama");
        write_str_kv(&mut buf, "general.name", "sample-model");
        write_u32_kv(&mut buf, "llama.block_count", 2);
        write_u32_kv(&mut buf, "llama.embedding_length", 64);
        write_u32_kv(&mut buf, "llama.attention.head_count", 4);
        write_string(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&12u64.to_le_bytes());
        for i in 0..12 {
            write_string(&mut buf, &format!("tok{i}"));
        }

        let tensors = [
            ("token_embd.weight", &[32u64, 4][..], GgmlType::F32, 0u64),
            ("blk.10.attn_q.weight", &[32u64][..], GgmlType::Q8_0, 512u64),
            ("blk.2.attn_k.weight", &[32u64][..], GgmlType::Q4_0, 576u64),
            ("blk.0.attn_v.weight", &[32u64][..], GgmlType::F32, 640u64),
        ];
        for (name, dims, ty, off) in tensors {
            write_string(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(ty as u32).to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }
        let start = align_up(buf.len(), 32).unwrap();
        buf.resize(start + 1024, 0);
        GgufFile::from_bytes(buf).unwrap()
    }

    #[test]
    fn handles_tab_navigation_scrolling_and_quit_keys() {
        let gguf = build_sample_gguf();
        let mut app = App::from_gguf(&gguf, Some("sample.gguf".into()), &FitOptions::default());

        assert_eq!(app.active_tab, Tab::Overview);
        app.handle_key(key(KeyCode::Tab));
        assert_eq!(app.active_tab, Tab::Metadata);
        app.handle_key(key(KeyCode::Right));
        assert_eq!(app.active_tab, Tab::Tensors);
        app.handle_key(key(KeyCode::Tab));
        assert_eq!(app.active_tab, Tab::Overview);
        app.handle_key(key(KeyCode::BackTab));
        assert_eq!(app.active_tab, Tab::Tensors);
        app.handle_key(key(KeyCode::Char('2')));
        assert_eq!(app.active_tab, Tab::Metadata);

        app.handle_key(key(KeyCode::Char('j')));
        assert_eq!(app.kv_selected, 1);
        app.handle_key(key(KeyCode::Char('G')));
        assert_eq!(app.kv_selected, app.kv_filtered.len() - 1);
        app.handle_key(key(KeyCode::Char('g')));
        assert_eq!(app.kv_selected, 0);
        app.handle_key(key(KeyCode::PageDown));
        assert_eq!(app.kv_selected, app.kv_filtered.len() - 1);
        app.handle_key(key(KeyCode::PageUp));
        assert_eq!(app.kv_selected, 0);

        app.handle_key(key(KeyCode::Char('q')));
        assert!(app.should_quit);

        let mut app2 = App::from_gguf(&gguf, None, &FitOptions::default());
        app2.handle_key(key(KeyCode::Esc));
        assert!(app2.should_quit);

        let mut app3 = App::from_gguf(&gguf, None, &FitOptions::default());
        app3.handle_key(ctrl_c());
        assert!(app3.should_quit);
    }

    #[test]
    fn handles_metadata_search_preview_and_tensor_sort_layer_filter() {
        let gguf = build_sample_gguf();
        let mut app = App::from_gguf(&gguf, None, &FitOptions::default());

        // Numeric layer ordering: All, Globals, blk.0, blk.2, blk.10
        assert_eq!(
            app.layer_filters,
            vec![
                LayerFilter::All,
                LayerFilter::Globals,
                LayerFilter::Block(0),
                LayerFilter::Block(2),
                LayerFilter::Block(10),
            ]
        );

        // Tab 2 search & expand
        app.handle_key(key(KeyCode::Char('2')));
        app.handle_key(key(KeyCode::Char('/')));
        assert_eq!(app.input_mode, InputMode::Search);
        for c in "tokenizer".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        assert_eq!(app.kv_filtered.len(), 1);
        app.handle_key(key(KeyCode::Enter));
        assert_eq!(app.input_mode, InputMode::Normal);
        app.handle_key(key(KeyCode::Enter));
        assert!(app.kv_preview_expanded);
        app.handle_key(key(KeyCode::Char(' ')));
        assert!(!app.kv_preview_expanded);

        // Re-open search and clear with Esc
        app.handle_key(key(KeyCode::Char('/')));
        app.handle_key(key(KeyCode::Esc));
        assert_eq!(app.input_mode, InputMode::Normal);
        assert!(app.kv_search.is_empty());
        assert_eq!(app.kv_filtered.len(), 6);

        // Tab 3 sort & layer cycling
        app.handle_key(key(KeyCode::Char('3')));
        assert_eq!(app.tensor_sort, TensorSort::OffsetAsc);
        app.handle_key(key(KeyCode::Char('s')));
        assert_eq!(app.tensor_sort, TensorSort::SizeDesc);
        assert_eq!(
            app.tensors[app.tensor_filtered[0]].name,
            "token_embd.weight"
        );

        app.handle_key(key(KeyCode::Char('l')));
        assert_eq!(app.active_layer_filter(), LayerFilter::Globals);
        assert_eq!(app.tensor_filtered.len(), 1);

        app.handle_key(key(KeyCode::Char('l')));
        assert_eq!(app.active_layer_filter(), LayerFilter::Block(0));
        assert_eq!(
            app.tensors[app.tensor_filtered[0]].name,
            "blk.0.attn_v.weight"
        );
    }

    fn buffer_text(terminal: &Terminal<ratatui::backend::TestBackend>) -> String {
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn renders_overview_tab_with_model_gauge_quants_and_matrix() {
        let gguf = build_sample_gguf();
        let opts = FitOptions {
            ram_gb: Some(16.0),
            headroom_pct: Some(75.0),
            ..Default::default()
        };
        let app = App::from_gguf(&gguf, Some("sample.gguf".into()), &opts);
        let backend = ratatui::backend::TestBackend::new(100, 35);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|frame| draw(frame, &app)).unwrap();

        let text = buffer_text(&terminal);
        assert!(text.contains("sample-model"));
        assert!(text.contains("llama"));
        assert!(text.contains("Host RAM"));
        assert!(text.contains("F32"));
        assert!(text.contains("F16 KV"));
        assert!(text.contains("Q8_0 KV"));
        assert!(text.contains("Q4_0 KV"));
        assert!(text.contains("128k"));
    }

    #[test]
    fn renders_metadata_tab_search_and_expandable_array_preview() {
        let gguf = build_sample_gguf();
        let mut app = App::from_gguf(&gguf, Some("sample.gguf".into()), &FitOptions::default());
        app.handle_key(key(KeyCode::Char('2')));
        app.handle_key(key(KeyCode::Char('/')));
        for c in "tokenizer".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        app.handle_key(key(KeyCode::Enter));
        app.handle_key(key(KeyCode::Enter));

        let backend = ratatui::backend::TestBackend::new(100, 32);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|frame| draw(frame, &app)).unwrap();

        let text = buffer_text(&terminal);
        assert!(text.contains("/tokenizer"));
        assert!(text.contains("1 / 6 matches"));
        assert!(text.contains("tokenizer.ggml.tokens"));
        assert!(text.contains("Preview: tokenizer.ggml.tokens"));
        assert!(text.contains("Array length: 12"));

        app.handle_key(key(KeyCode::Char('/')));
        app.handle_key(key(KeyCode::Esc));
        terminal.draw(|frame| draw(frame, &app)).unwrap();
        let cleared = buffer_text(&terminal);
        assert!(cleared.contains("6 / 6 matches"));
    }

    #[test]
    fn renders_tensors_tab_with_columns_sort_layer_and_search() {
        let gguf = build_sample_gguf();
        let mut app = App::from_gguf(&gguf, Some("sample.gguf".into()), &FitOptions::default());
        app.handle_key(key(KeyCode::Char('3')));

        let backend = ratatui::backend::TestBackend::new(110, 28);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|frame| draw(frame, &app)).unwrap();

        let text = buffer_text(&terminal);
        assert!(text.contains("NAME"));
        assert!(text.contains("SHAPE"));
        assert!(text.contains("DTYPE"));
        assert!(text.contains("SIZE"));
        assert!(text.contains("OFFSET"));
        assert!(text.contains("Sort: Offset"));
        assert!(text.contains("Layer: All"));
        assert!(text.contains("token_embd.weight"));
        assert!(text.contains("blk.10.attn_q.weight"));

        // Sort descending by size and filter to blk.2
        app.handle_key(key(KeyCode::Char('s')));
        app.handle_key(key(KeyCode::Char('l'))); // Globals
        app.handle_key(key(KeyCode::Char('l'))); // blk.0
        app.handle_key(key(KeyCode::Char('l'))); // blk.2
        terminal.draw(|frame| draw(frame, &app)).unwrap();
        let filtered_text = buffer_text(&terminal);
        assert!(filtered_text.contains("Sort: Size desc"));
        assert!(filtered_text.contains("Layer: blk.2"));
        assert!(filtered_text.contains("blk.2.attn_k.weight"));
        assert!(filtered_text.contains("1 / 4 tensors"));

        // Search narrows further
        app.handle_key(key(KeyCode::Char('/')));
        for c in "nomatch".chars() {
            app.handle_key(key(KeyCode::Char(c)));
        }
        terminal.draw(|frame| draw(frame, &app)).unwrap();
        assert!(buffer_text(&terminal).contains("0 / 4 tensors"));
    }

    #[test]
    fn overview_ram_gauge_color_matches_exact_fits_tight_oom_boundaries() {
        let gguf = build_sample_gguf();
        let mut app = App::from_gguf(&gguf, Some("sample.gguf".into()), &FitOptions::default());

        let gauge_fg_color = |app: &App| -> Color {
            let backend = ratatui::backend::TestBackend::new(100, 35);
            let mut terminal = Terminal::new(backend).unwrap();
            terminal.draw(|frame| draw(frame, app)).unwrap();
            let buf = terminal.backend().buffer();
            // Gauge lives in top-right panel (x in 61..99, y in 4..9). Look for non-Reset fg on filled bar.
            for y in 4..9 {
                for x in 61..99 {
                    let cell = &buf[(x, y)];
                    if matches!(cell.fg, Color::Green | Color::Yellow | Color::Red) {
                        return cell.fg;
                    }
                    if matches!(cell.bg, Color::Green | Color::Yellow | Color::Red) {
                        return cell.bg;
                    }
                }
            }
            panic!("expected Green/Yellow/Red gauge styling in Host RAM panel");
        };

        // Exact 85% boundary (51 / 60): must be Green (FITS)
        app.weights_bytes = 51;
        app.fit_report.as_mut().unwrap().safe_budget_bytes = 60;
        assert_eq!(gauge_fg_color(&app), Color::Green);

        // Exact 100% boundary (60 / 60): must be Yellow (TIGHT), NOT Red (OOM)
        app.weights_bytes = 60;
        app.fit_report.as_mut().unwrap().safe_budget_bytes = 60;
        assert_eq!(gauge_fg_color(&app), Color::Yellow);

        // Above 100% (61 / 60): must be Red (OOM)
        app.weights_bytes = 61;
        app.fit_report.as_mut().unwrap().safe_budget_bytes = 60;
        assert_eq!(gauge_fg_color(&app), Color::Red);

        // When fit_report is None, fallback safe budget must apply platform default headroom,
        // NOT 100% of host_total_ram_bytes.
        app.fit_report = None;
        app.host_total_ram_bytes = 1000;
        let expected_fallback_budget = fit::compute_safe_budget(1000, fit::default_headroom_pct());
        assert!(expected_fallback_budget < 1000);
        app.weights_bytes = expected_fallback_budget + 1;
        assert_eq!(gauge_fg_color(&app), Color::Red);
        app.weights_bytes = expected_fallback_budget;
        assert_eq!(gauge_fg_color(&app), Color::Yellow);

        // When general.architecture is omitted but llama.* keys succeed in fit, Tab 1 shows "llama".
        let mut no_arch = Vec::new();
        no_arch.extend_from_slice(&GGUF_MAGIC);
        no_arch.extend_from_slice(&3u32.to_le_bytes());
        no_arch.extend_from_slice(&0u64.to_le_bytes());
        no_arch.extend_from_slice(&3u64.to_le_bytes());
        for (k, v) in [
            ("llama.block_count", 2u32),
            ("llama.embedding_length", 64u32),
            ("llama.attention.head_count", 4u32),
        ] {
            write_string(&mut no_arch, k);
            no_arch.extend_from_slice(&4u32.to_le_bytes());
            no_arch.extend_from_slice(&v.to_le_bytes());
        }
        let no_arch_gguf = GgufFile::from_bytes(no_arch).unwrap();
        let no_arch_app = App::from_gguf(&no_arch_gguf, None, &FitOptions::default());
        assert_eq!(no_arch_app.architecture, "llama");
    }

    #[test]
    fn sanitizes_control_ansi_and_bidi_across_helpers_and_all_tabs() {
        let hostile = "X\x1b[31mR\x1b]0;PWN\x07\r\n\t\0\x08\x7f\u{009B}32m\u{202E}\u{2066}Z";
        let single = sanitize_single_line(hostile);
        assert!(!single.chars().any(is_disallowed_tui_char));
        assert!(single.contains("\\r\\n\\t\\0"));
        assert!(single.contains("\\u{1b}"));
        assert!(single.contains("\\u{9b}"));
        assert!(single.contains("\\u{202e}"));
        assert!(single.contains("\\u{2066}"));

        // Printable UTF-8 preserved without outer quotes
        assert_eq!(sanitize_single_line("▁hello🦀"), "▁hello🦀");

        let multi = sanitize_multiline_preview("A\r\nB\tC\rD\0\x1b\u{202E}");
        assert_eq!(multi, "A\nB    C\\rD\\0\\u{1b}\\u{202e}");

        // Compact array scalar string also escapes all disallowed chars
        let compact = format_scalar_compact(&GgufValue::String(hostile.to_string()));
        assert!(!compact.chars().any(is_disallowed_tui_char));

        // Short multi-line string is marked expandable
        let mut short_multiline_buf = Vec::new();
        short_multiline_buf.extend_from_slice(&GGUF_MAGIC);
        short_multiline_buf.extend_from_slice(&3u32.to_le_bytes());
        short_multiline_buf.extend_from_slice(&1u64.to_le_bytes());
        short_multiline_buf.extend_from_slice(&5u64.to_le_bytes());
        let write_str_kv = |b: &mut Vec<u8>, k: &str, v: &str| {
            write_string(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            write_string(b, v);
        };
        write_str_kv(&mut short_multiline_buf, "general.architecture", hostile);
        write_str_kv(&mut short_multiline_buf, "general.name", hostile);
        write_str_kv(&mut short_multiline_buf, "short.multiline", "line1\nline2");
        write_str_kv(&mut short_multiline_buf, hostile, hostile);
        write_string(&mut short_multiline_buf, "arr.hostile");
        short_multiline_buf.extend_from_slice(&9u32.to_le_bytes());
        short_multiline_buf.extend_from_slice(&8u32.to_le_bytes());
        short_multiline_buf.extend_from_slice(&1u64.to_le_bytes());
        write_string(&mut short_multiline_buf, hostile);

        write_string(&mut short_multiline_buf, hostile);
        short_multiline_buf.extend_from_slice(&1u32.to_le_bytes());
        short_multiline_buf.extend_from_slice(&32u64.to_le_bytes());
        short_multiline_buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        short_multiline_buf.extend_from_slice(&0u64.to_le_bytes());
        let start = align_up(short_multiline_buf.len(), 32).unwrap();
        short_multiline_buf.resize(start + 256, 0);

        let gguf = GgufFile::from_bytes(short_multiline_buf).unwrap();
        let mut app = App::from_gguf(&gguf, Some(hostile.to_string()), &FitOptions::default());
        let ml_entry = app
            .kv_entries
            .iter()
            .find(|e| e.key == "short.multiline")
            .unwrap();
        assert!(ml_entry.is_expandable);
        assert_eq!(ml_entry.summary, "line1\\nline2");
        assert_eq!(ml_entry.expanded, "line1\nline2");

        // Direct struct field mutation is still sanitized at render time
        app.title = hostile.to_string();
        app.kv_search = hostile.to_string();
        app.tensor_search = hostile.to_string();

        let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(100, 32)).unwrap();
        for (tab_key, expand) in [('1', false), ('2', true), ('3', false)] {
            app.handle_key(key(KeyCode::Char(tab_key)));
            if expand {
                app.kv_preview_expanded = true;
            }
            terminal.draw(|frame| draw(frame, &app)).unwrap();
            let buf = terminal.backend().buffer();
            for y in 0..buf.area.height {
                for x in 0..buf.area.width {
                    for ch in buf[(x, y)].symbol().chars() {
                        assert!(
                            !is_disallowed_tui_char(ch),
                            "found disallowed char {ch:?} at ({x}, {y}) on tab {tab_key}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn search_mode_ignores_modifiers_and_control_chars_and_parse_layer_index_strict() {
        let gguf = build_sample_gguf();
        let mut app = App::from_gguf(&gguf, None, &FitOptions::default());
        app.handle_key(key(KeyCode::Char('2')));
        app.handle_key(key(KeyCode::Char('/')));
        app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL));
        app.handle_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::ALT));
        app.handle_key(key(KeyCode::Char('\x1b')));
        app.handle_key(key(KeyCode::Char('\n')));
        assert!(app.kv_search.is_empty());

        app.handle_key(key(KeyCode::Char('t')));
        assert_eq!(app.kv_search, "t");

        app.handle_key(key(KeyCode::Esc));
        app.handle_key(key(KeyCode::Char('3')));
        app.handle_key(key(KeyCode::Char('/')));
        app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL));
        app.handle_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::ALT));
        app.handle_key(key(KeyCode::Char('\x1b')));
        assert!(app.tensor_search.is_empty());

        assert_eq!(parse_layer_index("blk.+5.weight"), None);
        assert_eq!(parse_layer_index("blk.-1.weight"), None);
        assert_eq!(parse_layer_index("blk..weight"), None);
        assert_eq!(parse_layer_index("blk.100.weight"), Some(100));
    }

    #[test]
    fn overview_scroll_clamps_to_viewport_when_matrix_fits() {
        let gguf = build_sample_gguf();
        let mut app = App::from_gguf(&gguf, Some("sample.gguf".into()), &FitOptions::default());
        app.handle_key(key(KeyCode::Char('G')));
        assert!(app.overview_scroll > 0);

        let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(200, 60)).unwrap();
        terminal.draw(|frame| draw(frame, &app)).unwrap();
        let text = buffer_text(&terminal);
        assert!(text.contains("2k"));
        assert!(text.contains("128k"));
    }
}
