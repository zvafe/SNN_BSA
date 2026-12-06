//! Tobacco Factory AMR Swarm Dashboard
//! Built with Rune (https://github.com/anomalyco/rune)
//! Provides real-time fleet telemetry, "What robots are thinking" intent visualization,
//! algorithm switching (Greedy, EDF-Hungarian, OR-Tools CP-SAT), and animated batch order injection.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use rune::tok::{self, radius, type_};
use rune::{AppSpec, Color, Cx, El, Tx, col, el, row, text};

const STATE_FILE: &str = "/tmp/factory_state.json";
const CMD_FILE: &str = "/tmp/factory_cmd.json";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RobotState {
    pub id: usize,
    pub name: String,
    pub state: String,
    pub dock: String,
    pub pos: (f32, f32),
    pub distance: f32,
    pub target: String,
    pub thinking: String,
    pub cargo: String,
    pub dwell_sec: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LineBuffer {
    pub buffers: HashMap<String, f32>,
    pub starving: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FactoryState {
    pub timestamp: f64,
    pub elapsed_sec: f32,
    pub active_algorithm: String,
    pub completed_orders: usize,
    pub total_orders: usize,
    pub starvation_time_sec: f32,
    pub total_fleet_dist_m: f32,
    pub lines: HashMap<String, LineBuffer>,
    pub robots: Vec<RobotState>,
    pub recent_events: Vec<String>,
}

impl Default for FactoryState {
    fn default() -> Self {
        let mut lines = HashMap::new();
        let mut l1_b = HashMap::new();
        l1_b.insert("virginia".to_string(), 5.0);
        l1_b.insert("burley".to_string(), 5.0);
        l1_b.insert("casing".to_string(), 5.0);
        lines.insert("primary_line_1".to_string(), LineBuffer { buffers: l1_b, starving: false });

        let mut l2_b = HashMap::new();
        l2_b.insert("virginia".to_string(), 5.0);
        l2_b.insert("oriental".to_string(), 5.0);
        l2_b.insert("casing".to_string(), 5.0);
        lines.insert("primary_line_2".to_string(), LineBuffer { buffers: l2_b, starving: false });

        let robots = (0..5)
            .map(|i| RobotState {
                id: i,
                name: format!("robot_{i}"),
                state: "IDLE".to_string(),
                dock: format!("dock_{i}"),
                pos: (7.2, 1.2 + 0.6 * i as f32),
                distance: 0.0,
                target: format!("dock_{i}"),
                thinking: "Idle in staging berth. Awaiting factory dispatch.".to_string(),
                cargo: "Empty".to_string(),
                dwell_sec: 0.0,
            })
            .collect();

        FactoryState {
            timestamp: 0.0,
            elapsed_sec: 0.0,
            active_algorithm: "Greedy Nearest-Robot".to_string(),
            completed_orders: 0,
            total_orders: 20,
            starvation_time_sec: 0.0,
            total_fleet_dist_m: 0.0,
            lines,
            robots,
            recent_events: vec!["Factory swarm dashboard initialized.".to_string()],
        }
    }
}

pub struct State {
    pub factory: FactoryState,
    pub connected: bool,
    pub last_file_poll: Instant,
    pub last_ui_tick: Instant,
    pub session_start: Instant,
    pub smooth_elapsed: f32,
    pub burst_pressed_at: Option<Instant>,
    pub stress_pressed_at: Option<Instant>,
}

impl Default for State {
    fn default() -> Self {
        let now = Instant::now();
        State {
            factory: FactoryState::default(),
            connected: false,
            last_file_poll: now,
            last_ui_tick: now,
            session_start: now,
            smooth_elapsed: 0.0,
            burst_pressed_at: None,
            stress_pressed_at: None,
        }
    }
}

fn send_cmd(cmd: serde_json::Value) {
    if let Ok(content) = serde_json::to_string(&cmd) {
        let tmp = format!("{CMD_FILE}.tmp");
        if fs::write(&tmp, content).is_ok() {
            let _ = fs::rename(&tmp, CMD_FILE);
        }
    }
}

fn poll(s: &mut State, _t: f64, tx: &mut Tx) -> bool {
    let now = Instant::now();
    let mut needs_redraw = false;

    // 1. Smooth local monotonic elapsed timer update (at 20 Hz, increments smoothly without jumps)
    if s.last_ui_tick.elapsed().as_millis() >= 50 {
        s.last_ui_tick = now;
        s.smooth_elapsed = s.session_start.elapsed().as_secs_f32();
        needs_redraw = true;
    }

    // 2. Poll ROS bridge state file (every 80ms)
    if s.last_file_poll.elapsed().as_millis() >= 80 {
        s.last_file_poll = now;
        if Path::new(STATE_FILE).exists() {
            if let Ok(content) = fs::read_to_string(STATE_FILE) {
                if let Ok(new_state) = serde_json::from_str::<FactoryState>(&content) {
                    s.factory = new_state;
                    s.connected = true;
                    needs_redraw = true;
                }
            }
        }
    }

    // 3. Clear press animation state once duration expires
    if let Some(t) = s.burst_pressed_at {
        if t.elapsed().as_millis() >= 250 {
            s.burst_pressed_at = None;
            needs_redraw = true;
        }
    }
    if let Some(t) = s.stress_pressed_at {
        if t.elapsed().as_millis() >= 250 {
            s.stress_pressed_at = None;
            needs_redraw = true;
        }
    }

    if needs_redraw {
        tx.instant();
    }
    needs_redraw
}

// Swarm robot color palette
fn robot_color(id: usize) -> Color {
    match id % 5 {
        0 => Color { r: 0.20, g: 0.60, b: 1.00, a: 1.0 }, // Blue
        1 => Color { r: 1.00, g: 0.55, b: 0.15, a: 1.0 }, // Orange
        2 => Color { r: 0.25, g: 0.85, b: 0.45, a: 1.0 }, // Green
        3 => Color { r: 0.95, g: 0.25, b: 0.35, a: 1.0 }, // Red
        _ => Color { r: 0.75, g: 0.35, b: 0.95, a: 1.0 }, // Purple
    }
}

fn state_badge_color(state: &str) -> Color {
    match state {
        "IDLE" => Color { r: 0.45, g: 0.50, b: 0.55, a: 1.0 },
        "MOVING_TO_BAY" => Color { r: 0.10, g: 0.70, b: 0.85, a: 1.0 },
        "LOADING" => Color { r: 0.95, g: 0.80, b: 0.15, a: 1.0 },
        "MOVING_TO_INTAKE" => Color { r: 0.30, g: 0.55, b: 0.95, a: 1.0 },
        "UNLOADING" => Color { r: 0.85, g: 0.40, b: 0.85, a: 1.0 },
        "RETURNING_TO_DOCK" => Color { r: 0.20, g: 0.80, b: 0.50, a: 1.0 },
        _ => Color { r: 0.5, g: 0.5, b: 0.5, a: 1.0 },
    }
}

fn view(s: &State, _: &mut Cx<State>) -> El {
    let t = tok::theme(true);
    let f = &s.factory;

    // 1. Header bar
    let title = text("🏭 TOBACCO FACTORY AMR SWARM DASHBOARD")
        .font(type_::TITLE)
        .color(t.text);

    let conn_status = if s.connected {
        text("● BRIDGE LIVE")
            .font(type_::LABEL)
            .color(Color { r: 0.2, g: 0.9, b: 0.4, a: 1.0 })
    } else {
        text("○ STANDBY")
            .font(type_::LABEL)
            .color(Color { r: 0.9, g: 0.7, b: 0.2, a: 1.0 })
    };

    let header = row()
        .w_full()
        .h(42.0)
        .px(16.0)
        .center_y()
        .fill(t.card)
        .radius(radius::SM)
        .child(title)
        .child(el().grow(1.0))
        .child(conn_status);

    // 2. Global KPI Bar (Uses continuous smooth_elapsed)
    let makespan_box = kpi_card("Elapsed Makespan", &format!("{:.1} s", s.smooth_elapsed), t);
    let orders_box = kpi_card("Orders Delivered", &format!("{}/{}", f.completed_orders, f.total_orders), t);
    let starve_color = if f.starvation_time_sec > 0.0 {
        Color { r: 0.95, g: 0.25, b: 0.25, a: 1.0 }
    } else {
        Color { r: 0.25, g: 0.85, b: 0.45, a: 1.0 }
    };
    let starve_box = kpi_card_colored("Starvation Time", &format!("{:.2} s", f.starvation_time_sec), starve_color, t);
    let dist_box = kpi_card("Total Fleet Travel", &format!("{:.2} m", f.total_fleet_dist_m), t);

    let kpis = row()
        .w_full()
        .gap(12.0)
        .child(makespan_box)
        .child(orders_box)
        .child(starve_box)
        .child(dist_box);

    // 3. Control & Action Bar (Algorithm Switcher + Animated Batch Injection)
    let greedy_btn = control_button("⚡ Greedy Nearest", move |s: &mut State| {
        s.factory.active_algorithm = "Greedy Nearest-Robot".to_string();
        send_cmd(serde_json::json!({"cmd": "switch_algorithm", "algorithm": "Greedy Nearest-Robot"}));
    }, f.active_algorithm.contains("Greedy"), t);

    let hungarian_btn = control_button("⚖️ EDF-Hungarian", move |s: &mut State| {
        s.factory.active_algorithm = "EDF-Hungarian".to_string();
        send_cmd(serde_json::json!({"cmd": "switch_algorithm", "algorithm": "EDF-Hungarian"}));
    }, f.active_algorithm.contains("Hungarian"), t);

    let cpsat_btn = control_button("🎯 OR-Tools CP-SAT", move |s: &mut State| {
        s.factory.active_algorithm = "OR-Tools CP-SAT".to_string();
        send_cmd(serde_json::json!({"cmd": "switch_algorithm", "algorithm": "OR-Tools CP-SAT"}));
    }, f.active_algorithm.contains("CP-SAT"), t);

    // Animated batch injection buttons
    let is_burst_anim = s.burst_pressed_at.is_some();
    let burst_btn = animated_action_button(
        if is_burst_anim { "⚡ INJECTED +5!" } else { "📦 +5 Burst Batch" },
        is_burst_anim,
        Color { r: 0.20, g: 0.75, b: 0.40, a: 1.0 }, // Flash green
        Color { r: 0.15, g: 0.28, b: 0.52, a: 1.0 }, // Base blue
        |s: &mut State| {
            s.burst_pressed_at = Some(Instant::now());
            send_cmd(serde_json::json!({"cmd": "inject_batch", "type": "burst"}));
        },
    );

    let is_stress_anim = s.stress_pressed_at.is_some();
    let stress_btn = animated_action_button(
        if is_stress_anim { "🚀 INJECTED +20!" } else { "🚀 +20 Stress Batch" },
        is_stress_anim,
        Color { r: 0.95, g: 0.50, b: 0.15, a: 1.0 }, // Flash orange
        Color { r: 0.25, g: 0.20, b: 0.55, a: 1.0 }, // Base purple
        |s: &mut State| {
            s.stress_pressed_at = Some(Instant::now());
            send_cmd(serde_json::json!({"cmd": "inject_batch", "type": "stress"}));
        },
    );

    let controls = row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(greedy_btn)
        .child(hungarian_btn)
        .child(cpsat_btn)
        .child(el().grow(1.0))
        .child(burst_btn)
        .child(stress_btn);

    // 4. Robot Swarm "What They Are Thinking" Section (Left Column)
    let mut robots_col = col().w(540.0).gap(10.0);
    robots_col = robots_col.child(
        text("SWARM ROBOTS TELEMETRY & INTENT ('WHAT THEY ARE THINKING')")
            .font(type_::SECTION)
            .color(t.text_secondary)
    );

    for r in &f.robots {
        let r_id = r.id;
        let c = robot_color(r_id);
        let s_color = state_badge_color(&r.state);

        // Header: Dot + Name + State Badge + Cargo
        let r_header = row()
            .w_full()
            .gap(8.0)
            .center_y()
            .child(el().size(10.0, 10.0).radius(5.0).fill(c))
            .child(text(r.name.clone()).font(type_::TITLE).color(t.text))
            .child(
                el().px(8.0).py(2.0).radius(radius::SM).fill(s_color).child(
                    text(r.state.clone()).font(type_::LABEL).color(Color { r: 0.05, g: 0.05, b: 0.05, a: 1.0 })
                )
            )
            .child(el().grow(1.0))
            .child(text(format!("📦 {}", r.cargo)).font(type_::LABEL).color(t.text_secondary))
            .child(text(format!("📍 {:.2}m", r.distance)).font(type_::LABEL).color(t.text_secondary));

        // Thinking Bubble
        let thinking_box = row()
            .w_full()
            .px(10.0)
            .py(6.0)
            .radius(radius::SM)
            .fill(Color { r: 0.12, g: 0.14, b: 0.18, a: 1.0 })
            .child(
                text(format!("💭 {}", r.thinking))
                    .font(type_::BODY)
                    .color(Color { r: 0.85, g: 0.90, b: 0.95, a: 1.0 })
            );

        let target_info = text(format!("Active Goal: {}", r.target))
            .font(type_::LABEL)
            .color(t.text_secondary);

        let card = col()
            .w_full()
            .padding(10.0)
            .gap(6.0)
            .fill(t.card)
            .radius(radius::SM)
            .child(r_header)
            .child(thinking_box)
            .child(target_info);

        robots_col = robots_col.child(card);
    }

    // 5. Right Column: Primary Line Buffers & Live Event Log
    let mut sidebar_col = col().grow(1.0).gap(12.0);

    // Primary Lines Box
    let mut lines_box = col().w_full().padding(12.0).gap(8.0).fill(t.card).radius(radius::SM);
    lines_box = lines_box.child(text("PRIMARY TOBACCO INTAKE LINES").font(type_::SECTION).color(t.text_secondary));

    // Primary Line 1
    if let Some(l1) = f.lines.get("primary_line_1") {
        let l1_title = text("Primary Line 1 (Virginia + Burley + Casing)")
            .font(type_::LABEL)
            .color(if l1.starving { Color { r: 0.95, g: 0.25, b: 0.25, a: 1.0 } } else { t.text });
        lines_box = lines_box.child(l1_title);
        for (ing, val) in &l1.buffers {
            lines_box = lines_box.child(buffer_progress(ing, *val, 10.0, t));
        }
    }

    // Primary Line 2
    if let Some(l2) = f.lines.get("primary_line_2") {
        let l2_title = text("Primary Line 2 (Virginia + Oriental + Casing)")
            .font(type_::LABEL)
            .color(if l2.starving { Color { r: 0.95, g: 0.25, b: 0.25, a: 1.0 } } else { t.text });
        lines_box = lines_box.child(l2_title);
        for (ing, val) in &l2.buffers {
            lines_box = lines_box.child(buffer_progress(ing, *val, 10.0, t));
        }
    }

    sidebar_col = sidebar_col.child(lines_box);

    // Live Event Log
    let mut log_box = col().w_full().grow(1.0).padding(12.0).gap(6.0).fill(t.card).radius(radius::SM);
    log_box = log_box.child(text("LIVE DISPATCH & EVENT LOG").font(type_::SECTION).color(t.text_secondary));

    for (idx, ev) in f.recent_events.iter().enumerate() {
        let ev_color = if idx == 0 {
            Color { r: 0.3, g: 0.9, b: 1.0, a: 1.0 } // Highlight latest event
        } else if idx < 3 {
            Color { r: 0.85, g: 0.88, b: 0.92, a: 1.0 }
        } else {
            t.text_secondary
        };
        log_box = log_box.child(text(ev.clone()).font(type_::LABEL).color(ev_color));
    }
    sidebar_col = sidebar_col.child(log_box);

    // Two-column layout
    let main_body = row().w_full().gap(12.0).child(robots_col).child(sidebar_col);

    col()
        .w_full()
        .h_full()
        .padding(16.0)
        .gap(12.0)
        .fill(t.bg)
        .child(header)
        .child(kpis)
        .child(controls)
        .child(main_body)
}

fn kpi_card(title: &'static str, val: &str, t: tok::Theme) -> El {
    kpi_card_colored(title, val, t.text, t)
}

fn kpi_card_colored(title: &'static str, val: &str, color: Color, t: tok::Theme) -> El {
    col()
        .grow(1.0)
        .padding(10.0)
        .gap(4.0)
        .fill(t.card)
        .radius(radius::SM)
        .child(text(title).font(type_::LABEL).color(t.text_secondary))
        .child(text(val.to_string()).font(type_::TITLE).color(color))
}

fn control_button<F>(label: &'static str, action: F, is_active: bool, t: tok::Theme) -> El
where
    F: Fn(&mut State) + 'static,
{
    let fill_color = if is_active {
        tok::accent(0, true)
    } else {
        t.card
    };
    let text_color = if is_active {
        Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 }
    } else {
        t.text
    };

    row()
        .px(12.0)
        .py(8.0)
        .radius(radius::SM)
        .fill(fill_color)
        .center()
        .on_press(action)
        .child(text(label).font(type_::LABEL).color(text_color))
}

fn animated_action_button<F>(label: &'static str, is_pressed: bool, flash_color: Color, base_color: Color, action: F) -> El
where
    F: Fn(&mut State) + 'static,
{
    let (px, py, fill) = if is_pressed {
        (12.0, 6.0, flash_color)
    } else {
        (15.0, 8.0, base_color)
    };

    row()
        .px(px)
        .py(py)
        .radius(radius::SM)
        .fill(fill)
        .center()
        .on_press(action)
        .child(text(label).font(type_::LABEL).color(Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 }))
}

fn buffer_progress(ing: &str, val: f32, max: f32, t: tok::Theme) -> El {
    let pct = (val / max).clamp(0.0, 1.0);
    let bar_w = (180.0 * pct).max(2.0);

    let bar_color = match ing {
        "virginia" => Color { r: 0.95, g: 0.85, b: 0.15, a: 1.0 },
        "burley"   => Color { r: 0.50, g: 0.30, b: 0.15, a: 1.0 },
        "oriental" => Color { r: 0.95, g: 0.45, b: 0.10, a: 1.0 },
        "casing"   => Color { r: 0.70, g: 0.20, b: 0.70, a: 1.0 },
        _ => tok::accent(0, true),
    };

    row()
        .w_full()
        .gap(8.0)
        .center_y()
        .child(text(format!("{ing:>8}")).font(type_::LABEL).color(t.text_secondary))
        .child(
            el().w(180.0).h(6.0).radius(3.0).fill(t.control_off).child(
                el().w(bar_w).h(6.0).radius(3.0).fill(bar_color)
            )
        )
        .child(text(format!("{:.1}u", val)).font(type_::LABEL).color(t.text))
}

fn main() {
    rune::run(AppSpec::<State> {
        poll: Some(poll),
        ..AppSpec::new("Dashboard", (980.0, 720.0), State::default, view)
    });
}
