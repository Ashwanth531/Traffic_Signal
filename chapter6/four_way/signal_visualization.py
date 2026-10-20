# =========================================
# SIGNAL VISUALIZATION  (v4 - individual directions)
# =========================================
# Renders the four-way intersection signal
# visualization and dashboard panels using
# Streamlit components.
#
# Panels:
#   render_intersection_visualization()  - traffic light grid
#   render_phase_panel()                 - phase + countdown + next
#   render_direction_stats()             - per-direction stats card
#   render_intersection_summary()        - per-direction load summary
#   render_signal_decision()             - EXPLAINABLE decision panel
#   render_performance_debug()           - per-direction FPS debug
#
# KEY CHANGE v4:
#   Each of the four directions now has its OWN traffic light shown
#   independently. Only the active direction shows a countdown.
#   The other three always show RED / 0s.
#   No NS/EW pair language in any panel.
# =========================================

import streamlit as st
from .signal_controller import RED, YELLOW, GREEN

DIRECTIONS = ["north", "east", "south", "west"]

# -----------------------------------------
# COLOUR MAP for signal states
# -----------------------------------------
_BULB_ON = {
    RED:    "🔴",
    YELLOW: "🟡",
    GREEN:  "🟢",
}
_BULB_OFF = {
    RED:    "⚫",
    YELLOW: "⚫",
    GREEN:  "⚫",
}

_STATE_COLOUR = {
    RED:    "#ff4444",
    YELLOW: "#ffcc00",
    GREEN:  "#44ff77",
}

_DENSITY_COLOUR = {
    "LOW":    "#44aaff",
    "MEDIUM": "#ffcc00",
    "HIGH":   "#ff4444",
}

_DIR_ICON = {
    "north": "🔼",
    "east":  "▶",
    "south": "🔽",
    "west":  "◀",
}


def _signal_column(direction: str, state: str, countdown: float):
    """
    Render a single traffic light column.

    countdown : shown only if > 0 (i.e., this is the active direction).
                RED directions always show 0s.
    """
    r_icon = _BULB_ON[RED]    if state == RED    else _BULB_OFF[RED]
    y_icon = _BULB_ON[YELLOW] if state == YELLOW else _BULB_OFF[YELLOW]
    g_icon = _BULB_ON[GREEN]  if state == GREEN  else _BULB_OFF[GREEN]

    bg_colour    = _STATE_COLOUR.get(state, "#333")
    cd_str       = f"{int(countdown)}s" if countdown > 0 else "—"
    dir_icon     = _DIR_ICON.get(direction, "")

    st.markdown(
        f"""
        <div style="
            background:{bg_colour}22;
            border:2px solid {bg_colour};
            border-radius:12px;
            padding:12px 8px;
            text-align:center;
            min-width:100px;
        ">
            <div style="font-size:13px;font-weight:700;color:#ddd;margin-bottom:6px;">
                {dir_icon} {direction.upper()}
            </div>
            <div style="font-size:24px;line-height:1.5;">{r_icon}<br>{y_icon}<br>{g_icon}</div>
            <div style="font-size:11px;color:{bg_colour};font-weight:700;margin-top:6px;">
                {state}
            </div>
            <div style="font-size:20px;font-weight:800;color:#fff;margin-top:4px;">
                {cd_str}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_intersection_visualization(signal_state: dict):
    """
    Render the four-way intersection visualization.

    INVARIANT: exactly ONE direction is GREEN/YELLOW.
    The active direction shows remaining countdown.
    The three RED directions show "—".

    Parameters
    ----------
    signal_state : dict
        Output from FourWaySignalController.update()
    """
    signals          = signal_state["signals"]
    remaining        = signal_state["remaining"]
    active_direction = signal_state.get("active_direction")

    st.markdown("#### 🚦 Intersection Signal View")

    def _countdown_for(d: str) -> float:
        """Return remaining time only for the active direction."""
        return remaining if d == active_direction else 0.0

    # ---- North row ----
    _, c_north, _ = st.columns([2, 1, 2])
    with c_north:
        _signal_column("north", signals["north"], _countdown_for("north"))

    # ---- Middle row  (West | Junction | East) ----
    c_west, c_junction, c_east = st.columns([1, 2, 1])
    with c_west:
        _signal_column("west", signals["west"], _countdown_for("west"))
    with c_junction:
        phase_label = signal_state.get("phase_label", "")
        if "GREEN" in phase_label:
            jcolour = "#44ff77"
        elif "YELLOW" in phase_label:
            jcolour = "#ffcc00"
        else:
            jcolour = "#ff4444"

        active_dir = signal_state.get("active_direction")
        junction_label = active_dir.upper() if active_dir else "ALL RED"

        st.markdown(
            f"""
            <div style="
                height:120px;
                background:linear-gradient(135deg,#1a1a2e,#16213e);
                border:2px solid {jcolour}66;
                border-radius:12px;
                display:flex;
                flex-direction:column;
                align-items:center;
                justify-content:center;
                font-size:28px;
                gap:4px;
            ">
                🔀
                <div style="font-size:11px;color:{jcolour};font-weight:700;letter-spacing:1px;">
                    {junction_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_east:
        _signal_column("east", signals["east"], _countdown_for("east"))

    # ---- South row ----
    _, c_south, _ = st.columns([2, 1, 2])
    with c_south:
        _signal_column("south", signals["south"], _countdown_for("south"))


def render_phase_panel(signal_state: dict):
    """Render the current phase + countdown + next phase + per-direction green times."""
    phase_label = signal_state["phase_label"]
    next_label  = signal_state["next_label"]
    remaining   = signal_state["remaining"]
    duration    = signal_state.get("duration", remaining)

    n_green = signal_state.get("north_green_time", signal_state.get("ns_green_time", 15))
    e_green = signal_state.get("east_green_time",  signal_state.get("ew_green_time", 15))
    s_green = signal_state.get("south_green_time", 15)
    w_green = signal_state.get("west_green_time",  15)

    active_dir = signal_state.get("active_direction")

    if "GREEN" in phase_label:
        border = "#44ff77"
    elif "YELLOW" in phase_label:
        border = "#ffcc00"
    else:
        border = "#ff4444"

    st.markdown(
        f"""
        <div style="
            background:{border}15;
            border:2px solid {border};
            border-radius:14px;
            padding:18px 24px;
            text-align:center;
        ">
            <div style="font-size:13px;color:#aaa;text-transform:uppercase;letter-spacing:2px;">
                Current Phase
            </div>
            <div style="font-size:20px;font-weight:800;color:{border};margin:8px 0;">
                {phase_label}
            </div>
            <div style="font-size:48px;font-weight:900;color:#fff;line-height:1;">
                {int(remaining)}
            </div>
            <div style="font-size:13px;color:#aaa;">seconds remaining</div>
            <div style="font-size:11px;color:#666;margin-top:2px;">
                Phase duration: {int(duration)}s (locked)
            </div>
            <hr style="border-color:#444;margin:12px 0;">
            <div style="font-size:12px;color:#aaa;">NEXT →</div>
            <div style="font-size:15px;font-weight:600;color:#ccc;">{next_label}</div>
            <hr style="border-color:#333;margin:10px 0;">
            <div style="font-size:12px;color:#888;text-align:left;line-height:1.8;">
                <b style="color:#aaa;">Adaptive Green Times</b><br>
                🔼 North: <b style="color:#44ff77;">{n_green}s</b>
                &nbsp;|&nbsp;
                ▶ East: <b style="color:#44aaff;">{e_green}s</b>
                &nbsp;|&nbsp;
                🔽 South: <b style="color:#ff9944;">{s_green}s</b>
                &nbsp;|&nbsp;
                ◀ West: <b style="color:#cc88ff;">{w_green}s</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_direction_stats(direction: str, counts: dict, analysis: dict):
    """
    Render a stats card for one direction.

    Parameters
    ----------
    direction : str  e.g. "north"
    counts    : dict  vehicle counts for this direction
    analysis  : dict  {density, smoothed_count, green_time} for this direction
    """
    density        = analysis.get("density",        "LOW")
    smoothed_count = analysis.get("smoothed_count", counts.get("total", 0))
    total          = counts.get("total", 0)
    green_time     = analysis.get("green_time", 15)

    density_color = _DENSITY_COLOUR.get(density, "#aaa")
    dir_icon      = _DIR_ICON.get(direction, "")

    st.markdown(
        f"""
        <div style="
            background:#1a1a2e;
            border:1px solid #333;
            border-left:4px solid {density_color};
            border-radius:10px;
            padding:14px;
            margin-bottom:6px;
        ">
            <div style="font-size:14px;font-weight:700;color:#ddd;margin-bottom:8px;">
                {dir_icon} {direction.upper()} ROAD
            </div>
            <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:4px;font-size:12px;color:#aaa;">
                <span>🚗 Cars: <b>{counts.get("car",0)}</b></span>
                <span>🏍 Moto: <b>{counts.get("motorcycle",0)}</b></span>
                <span>🚲 Bike: <b>{counts.get("bicycle",0)}</b></span>
                <span>🚌 Bus: <b>{counts.get("bus",0)}</b></span>
                <span>🚚 Truck: <b>{counts.get("truck",0)}</b></span>
            </div>
            <div style="margin-top:8px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                <span style="font-size:18px;font-weight:800;color:#fff;">{total}</span>
                <span style="font-size:11px;color:#888;">frame active</span>
                <span style="font-size:12px;color:#666;">(avg: {smoothed_count:.1f})</span>
                <span style="
                    background:{density_color}22;
                    color:{density_color};
                    border:1px solid {density_color};
                    border-radius:6px;
                    padding:2px 10px;
                    font-size:11px;
                    font-weight:700;
                ">{density}</span>
                <span style="
                    background:#44ff7722;
                    color:#44ff77;
                    border:1px solid #44ff7755;
                    border-radius:6px;
                    padding:2px 8px;
                    font-size:11px;
                ">🟢 {green_time}s</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_intersection_summary(
    all_counts: dict,
    all_analysis: dict,
    signal_state: dict,
):
    """
    Render the full intersection status summary bar.

    Shows per-direction vehicle counts, densities, and individual
    green times.  No NS/EW pair grouping.

    Parameters
    ----------
    all_counts   : {direction: counts_dict}
    all_analysis : {direction: {density, smoothed_count, green_time}, ...}
    signal_state : output of FourWaySignalController.update()
    """
    total_all = sum(
        all_counts.get(d, {}).get("total", 0) for d in DIRECTIONS
    )

    active_dir = signal_state.get("active_direction")

    st.markdown("#### 🌐 Intersection Summary")

    cols = st.columns(4)
    for i, d in enumerate(DIRECTIONS):
        c   = all_counts.get(d, {"total": 0})
        a   = all_analysis.get(d, {"density": "LOW"})
        dc  = _DENSITY_COLOUR.get(a.get("density", "LOW"), "#aaa")
        gt  = a.get("green_time", 15)
        sig = signal_state.get("signals", {}).get(d, RED)
        sc  = _STATE_COLOUR.get(sig, "#ff4444")
        icon = _DIR_ICON.get(d, "")

        # Highlight the active direction with a glow border
        extra_border = f"box-shadow:0 0 8px {sc}88;" if d == active_dir else ""

        with cols[i]:
            st.markdown(
                f"""
                <div style="
                    text-align:center;
                    background:#111827;
                    border:2px solid {sc}55;
                    border-radius:10px;
                    padding:10px 4px;
                    {extra_border}
                ">
                    <div style="font-size:12px;color:#aaa;">{icon} {d.upper()}</div>
                    <div style="font-size:24px;font-weight:800;color:#fff;">{c.get("total",0)}</div>
                    <div style="font-size:10px;font-weight:700;color:{dc};">
                        {a.get("density","LOW")}
                    </div>
                    <div style="font-size:10px;color:#555;">
                        avg {a.get("smoothed_count", c.get("total",0)):.1f}
                    </div>
                    <div style="font-size:10px;color:#44ff77;">🟢 {gt}s</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        f"**Total vehicles at intersection:** {total_all} &nbsp;|&nbsp; "
        f"**Phase:** {signal_state.get('phase_label','')} &nbsp;|&nbsp; "
        f"**Remaining:** {int(signal_state.get('remaining',0))}s"
    )


def render_signal_decision(signal_state: dict, all_analysis: dict):
    """
    Render the EXPLAINABLE signal decision panel using 100% native
    Streamlit components (no unsafe HTML). Works reliably inside
    st.empty().container() placeholders.

    Shows WHY each direction gets its specific green time,
    using cumulative unique vehicle counts as the demand metric.
    """
    n_green = signal_state.get("north_green_time", signal_state.get("ns_green_time", 10))
    e_green = signal_state.get("east_green_time",  signal_state.get("ew_green_time", 10))
    s_green = signal_state.get("south_green_time", 10)
    w_green = signal_state.get("west_green_time",  10)

    n_smooth  = all_analysis.get("north", {}).get("smoothed_count", 0.0)
    s_smooth  = all_analysis.get("south", {}).get("smoothed_count", 0.0)
    e_smooth  = all_analysis.get("east",  {}).get("smoothed_count", 0.0)
    w_smooth  = all_analysis.get("west",  {}).get("smoothed_count", 0.0)

    n_density = all_analysis.get("north", {}).get("density", "LOW")
    s_density = all_analysis.get("south", {}).get("density", "LOW")
    e_density = all_analysis.get("east",  {}).get("density", "LOW")
    w_density = all_analysis.get("west",  {}).get("density", "LOW")

    # Cumulative unique totals — the PRIMARY driver of adaptive green times
    unique_totals = all_analysis.get("unique_totals", {})
    n_uniq = unique_totals.get("north", 0)
    e_uniq = unique_totals.get("east",  0)
    s_uniq = unique_totals.get("south", 0)
    w_uniq = unique_totals.get("west",  0)
    total_uniq = n_uniq + e_uniq + s_uniq + w_uniq

    if total_uniq <= 0:
        decision = "Detection warming up — using density labels (LOW=10s, MED=35s, HIGH=60s)"
    else:
        busiest = max(
            [("North", n_uniq), ("East", e_uniq),
             ("South", s_uniq), ("West", w_uniq)],
            key=lambda x: x[1],
        )
        decision = (
            f"{busiest[0]} ({busiest[1]} unique vehicles) has the highest cumulative "
            f"load → gets the longest green time"
        )

    st.markdown("#### 🧠 Adaptive Signal Decision")

    col_nw, col_es = st.columns(2)
    with col_nw:
        st.metric("🔼 North — frame avg",   f"{n_smooth:.1f}", delta=n_density)
        st.metric("🔼 North — unique total", str(n_uniq))
        st.metric("North Green Time",        f"{n_green}s")
        st.metric("◀ West — frame avg",    f"{w_smooth:.1f}", delta=w_density)
        st.metric("◀ West — unique total", str(w_uniq))
        st.metric("West Green Time",         f"{w_green}s")

    with col_es:
        st.metric("▶ East — frame avg",    f"{e_smooth:.1f}", delta=e_density)
        st.metric("▶ East — unique total", str(e_uniq))
        st.metric("East Green Time",         f"{e_green}s")
        st.metric("🔽 South — frame avg",   f"{s_smooth:.1f}", delta=s_density)
        st.metric("🔽 South — unique total", str(s_uniq))
        st.metric("South Green Time",        f"{s_green}s")

    st.info(
        f"📊 **DECISION:** {decision}  \n"
        f"**Timing formula:** green = 10s + (direction unique_total / total unique) × (60−10)s "
        f"— clamped to [10s, 60s]"
    )



def render_performance_debug(
    device:          str,
    inference_size:  int,
    process_every_n: int,
    workers:         dict,
    signal_state:    dict,
):
    """
    Expandable per-direction performance debug panel.

    Parameters
    ----------
    device          : "CUDA" or "CPU"
    inference_size  : e.g. 512
    process_every_n : e.g. 3
    workers         : dict of {direction: VideoWorker}
    signal_state    : dict from FourWaySignalController.update()
    """
    device_colour = "#44ff77" if device == "CUDA" else "#ffcc00"

    with st.expander("⚙️ Performance Debug", expanded=False):

        st.markdown(
            f"""
            <div style="font-size:12px;color:#888;font-family:monospace;
                        background:#0d1117;border-radius:6px;padding:8px 12px;
                        margin-bottom:10px;">
                YOLO Device: <b style="color:{device_colour};">{device}</b>
                &nbsp;|&nbsp;
                Inference Size: <b>{inference_size}px</b>
                &nbsp;|&nbsp;
                YOLO every <b>{process_every_n}</b> frames
                &nbsp;|&nbsp;
                Phase: <b>{signal_state.get('phase_label','—')}</b>
                &nbsp;|&nbsp;
                Remaining: <b>{int(signal_state.get('remaining', 0))}s</b>
                &nbsp;|&nbsp;
                Locked duration: <b>{int(signal_state.get('duration', 0))}s</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cols = st.columns(4)
        for i, (d, w) in enumerate(workers.items()):
            counts, dfps, ifps, cur_frame = w.get_latest_counts()
            sig_state = signal_state.get("signals", {}).get(d, RED)
            sc        = _STATE_COLOUR.get(sig_state, "#ff4444")
            with cols[i]:
                status  = "✅ Active" if not w.finished else "🔴 Ended"
                total_f = getattr(w, "total_frames", "?")
                st.markdown(
                    f"""
                    <div style="
                        background:#111827;border-radius:8px;
                        border:1px solid {sc}55;
                        padding:10px;font-size:11px;
                        font-family:monospace;color:#aaa;
                    ">
                        <b style="color:#ddd;">{d.upper()}</b>
                        <span style="font-size:10px;margin-left:6px;">{status}</span><br>
                        Signal: <b style="color:{sc};">{sig_state}</b><br>
                        Src FPS: <b>{w.source_fps:.1f}</b><br>
                        Read FPS: <b>{dfps:.1f}</b><br>
                        Det FPS: <b>{ifps:.1f}</b><br>
                        Frame: <b>{cur_frame}</b> / {total_f}<br>
                        Active: <b>{counts.get('total', 0)}</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
