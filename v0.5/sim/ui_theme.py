"""Modern Dark (High-Legibility) Design System & Tkinter/ttk Helpers for v0.5."""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Color Tokens (Layered Dark Slate)
# ---------------------------------------------------------------------------
BG_APP = "#0E1117"
BG_CARD = "#161B22"
BG_CANVAS = "#11151C"
BG_INPUT = "#1F2631"
BG_HOVER = "#283140"
BORDER = "#2B3442"
GRID_LINE = "#1B222D"
WALL_FILL = "#1E2633"
WALL_OUTLINE = "#334155"

TEXT_PRIMARY = "#E6EDF3"
TEXT_MUTED = "#8B949E"
TEXT_DISABLED = "#525C6A"

# Semantic Accents
ACCENT_CYAN = "#38BDF8"
ACCENT_CYAN_HOVER = "#0EA5E9"
ACCENT_PRIMARY_BTN = "#0284C7"
ACCENT_PRIMARY_HOVER = "#0EA5E9"
ACCENT_EMERALD = "#22C55E"
ACCENT_EMERALD_BG = "#122B1E"
ACCENT_AMBER = "#F59E0B"
ACCENT_AMBER_BG = "#2D210B"
ACCENT_CORAL = "#F43F5E"
ACCENT_CORAL_BG = "#33141E"
ACCENT_BLUE = "#3B82F6"
ACCENT_BLUE_BG = "#14233C"
ACCENT_VIOLET = "#A855F7"

ROBOT_COLORS = [
    "#F43F5E",  # R0: Coral-Red
    "#38BDF8",  # R1: Cyan-Blue
    "#22C55E",  # R2: Emerald
    "#A855F7",  # R3: Violet
    "#F59E0B",  # R4: Amber
    "#3B82F6",  # R5: Electric Blue
]

_SANS_CANDIDATES = (
    "Inter",
    "Segoe UI",
    "Ubuntu",
    "DejaVu Sans",
    "Nimbus Sans L",
    "Helvetica",
)
_MONO_CANDIDATES = (
    "JetBrains Mono",
    "SF Mono",
    "Fira Code",
    "Consolas",
    "DejaVu Sans Mono",
    "Nimbus Mono L",
    "Courier",
)

_CACHED_SANS: Optional[str] = None
_CACHED_MONO: Optional[str] = None


def _pick_family(candidates: Tuple[str, ...], fallback: str) -> str:
    try:
        avail = {f.lower(): f for f in tkfont.families()}
    except tk.TclError:
        return fallback
    for cand in candidates:
        if cand.lower() in avail:
            return avail[cand.lower()]
    return fallback


FONT_BOOST = 2


def get_font_boost() -> int:
    return FONT_BOOST


def set_font_boost(val: int) -> int:
    global FONT_BOOST
    FONT_BOOST = max(-4, min(10, int(val)))
    return FONT_BOOST


def font_sans(size: int = 10, weight: str = "normal") -> Tuple[str, int, str]:
    global _CACHED_SANS
    if _CACHED_SANS is None:
        _CACHED_SANS = _pick_family(_SANS_CANDIDATES, "TkDefaultFont")
    return (_CACHED_SANS, max(6, size + FONT_BOOST), weight)


def font_mono(size: int = 9, weight: str = "normal") -> Tuple[str, int, str]:
    global _CACHED_MONO
    if _CACHED_MONO is None:
        _CACHED_MONO = _pick_family(_MONO_CANDIDATES, "TkFixedFont")
    return (_CACHED_MONO, max(6, size + FONT_BOOST), weight)


def hex_to_rgb(hex_col: str) -> Tuple[int, int, int]:
    h = hex_col.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def blend_hex(c0: str, c1: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r0, g0, b0 = hex_to_rgb(c0)
    r1, g1, b1 = hex_to_rgb(c1)
    r = int(r0 + (r1 - r0) * t)
    g = int(g0 + (g1 - g0) * t)
    b = int(b0 + (b1 - b0) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def apply_dark_theme(root: tk.Misc) -> ttk.Style:
    """Apply the Modern Dark ttk/Tk theme to ``root``."""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    if isinstance(root, (tk.Tk, tk.Toplevel)):
        root.configure(bg=BG_APP)

    # Darken Combobox dropdown popup listbox & default Tk widget colors
    root.option_add("*TCombobox*Listbox*Background", BG_INPUT)
    root.option_add("*TCombobox*Listbox*Foreground", TEXT_PRIMARY)
    root.option_add("*TCombobox*Listbox*selectBackground", ACCENT_PRIMARY_BTN)
    root.option_add("*TCombobox*Listbox*selectForeground", "#FFFFFF")
    root.option_add("*TCombobox*Listbox*Font", font_sans(9))

    sans_10 = font_sans(10)
    sans_9 = font_sans(9)
    sans_9_bold = font_sans(9, "bold")
    mono_9 = font_mono(9)

    style.configure(".", background=BG_APP, foreground=TEXT_PRIMARY, font=sans_10, borderwidth=0)
    style.configure("TFrame", background=BG_APP)
    style.configure("Card.TFrame", background=BG_CARD)
    style.configure("TLabel", background=BG_CARD, foreground=TEXT_PRIMARY, font=sans_10)
    style.configure("App.TLabel", background=BG_APP, foreground=TEXT_PRIMARY, font=sans_10)
    style.configure("Muted.TLabel", background=BG_CARD, foreground=TEXT_MUTED, font=sans_9)
    style.configure("Mono.TLabel", background=BG_CARD, foreground=TEXT_PRIMARY, font=mono_9)

    # Secondary flat dark button
    style.configure(
        "TButton",
        background=BG_INPUT,
        foreground=TEXT_PRIMARY,
        bordercolor=BORDER,
        lightcolor=BG_INPUT,
        darkcolor=BG_INPUT,
        borderwidth=1,
        relief="flat",
        padding=(10, 5),
        font=sans_9_bold,
        focusthickness=0,
    )
    style.map(
        "TButton",
        background=[("active", BG_HOVER), ("pressed", BG_HOVER), ("disabled", BG_CARD)],
        foreground=[("disabled", TEXT_DISABLED)],
        bordercolor=[("active", ACCENT_CYAN)],
    )

    # Primary cyan-blue action button (Play)
    style.configure(
        "Primary.TButton",
        background=ACCENT_PRIMARY_BTN,
        foreground="#FFFFFF",
        bordercolor=ACCENT_CYAN,
        lightcolor=ACCENT_PRIMARY_BTN,
        darkcolor=ACCENT_PRIMARY_BTN,
        borderwidth=1,
        relief="flat",
        padding=(10, 6),
        font=sans_9_bold,
        focusthickness=0,
    )
    style.map(
        "Primary.TButton",
        background=[("active", ACCENT_PRIMARY_HOVER), ("pressed", ACCENT_PRIMARY_BTN)],
        foreground=[("active", "#FFFFFF")],
    )

    # Pause state button (Amber accent)
    style.configure(
        "Pause.TButton",
        background=ACCENT_AMBER_BG,
        foreground=ACCENT_AMBER,
        bordercolor=ACCENT_AMBER,
        lightcolor=ACCENT_AMBER_BG,
        darkcolor=ACCENT_AMBER_BG,
        borderwidth=1,
        relief="flat",
        padding=(10, 6),
        font=sans_9_bold,
        focusthickness=0,
    )
    style.map(
        "Pause.TButton",
        background=[("active", "#3D2D0E")],
    )

    # Combobox
    style.configure(
        "TCombobox",
        fieldbackground=BG_INPUT,
        background=BG_HOVER,
        foreground=TEXT_PRIMARY,
        arrowcolor=TEXT_PRIMARY,
        bordercolor=BORDER,
        lightcolor=BG_INPUT,
        darkcolor=BG_INPUT,
        borderwidth=1,
        padding=(6, 4),
        font=sans_9,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", BG_INPUT), ("active", BG_HOVER)],
        foreground=[("readonly", TEXT_PRIMARY)],
        selectbackground=[("readonly", BG_INPUT)],
        selectforeground=[("readonly", TEXT_PRIMARY)],
        bordercolor=[("focus", ACCENT_CYAN), ("active", ACCENT_CYAN)],
    )

    # Entry & Spinbox
    style.configure(
        "TEntry",
        fieldbackground=BG_INPUT,
        foreground=TEXT_PRIMARY,
        insertcolor=ACCENT_CYAN,
        bordercolor=BORDER,
        lightcolor=BG_INPUT,
        darkcolor=BG_INPUT,
        borderwidth=1,
        padding=(5, 3),
        font=mono_9,
    )
    style.configure(
        "TSpinbox",
        fieldbackground=BG_INPUT,
        background=BG_HOVER,
        foreground=TEXT_PRIMARY,
        arrowcolor=TEXT_PRIMARY,
        bordercolor=BORDER,
        lightcolor=BG_INPUT,
        darkcolor=BG_INPUT,
        borderwidth=1,
        padding=(4, 3),
        font=mono_9,
    )

    # Scale (Slider)
    style.configure(
        "Horizontal.TScale",
        background=BG_CARD,
        troughcolor=BG_INPUT,
        sliderlength=16,
        sliderthickness=14,
        bordercolor=BORDER,
        lightcolor=ACCENT_CYAN,
        darkcolor=ACCENT_PRIMARY_BTN,
    )
    style.map(
        "Horizontal.TScale",
        background=[("active", BG_CARD)],
    )

    return style


class DarkCard(tk.Frame):
    """Flat dark surface card with 1px subtle border and uppercase header."""

    def __init__(
        self,
        parent: tk.Misc,
        title: Optional[str] = None,
        pad: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER,
            highlightcolor=BORDER,
            highlightthickness=1,
            bd=0,
            **kwargs,
        )
        self.body = tk.Frame(self, bg=BG_CARD, bd=0)
        self.body.pack(fill=tk.BOTH, expand=True, padx=pad, pady=pad)

        if title:
            lbl = tk.Label(
                self.body,
                text=title.upper(),
                bg=BG_CARD,
                fg=TEXT_MUTED,
                font=font_sans(9, "bold"),
                anchor=tk.W,
            )
            lbl.pack(fill=tk.X, pady=(0, 8))


class DarkNotebook(tk.Frame):
    """Modern flat dark tab container with 2px cyan active indicator bar."""

    def __init__(self, parent: tk.Misc, **kwargs: Any) -> None:
        super().__init__(parent, bg=BG_CARD, bd=0, **kwargs)
        self._tab_bar = tk.Frame(self, bg=BG_CARD, bd=0)
        self._tab_bar.pack(fill=tk.X)

        # 1px bottom divider under tab bar
        tk.Frame(self, bg=BORDER, height=1).pack(fill=tk.X)

        self._content = tk.Frame(self, bg=BG_CANVAS, bd=0)
        self._content.pack(fill=tk.BOTH, expand=True)

        self._tabs: List[Dict[str, Any]] = []
        self._active_idx: int = -1
        self._on_tab_change: Optional[Callable[[int], None]] = None

    def bind_tab_change(self, callback: Callable[[int], None]) -> None:
        self._on_tab_change = callback

    def add(self, child: tk.Widget, text: str = "") -> None:
        idx = len(self._tabs)
        btn_wrap = tk.Frame(self._tab_bar, bg=BG_CARD, bd=0)
        btn_wrap.pack(side=tk.LEFT, padx=(0, 2))

        lbl = tk.Label(
            btn_wrap,
            text=text,
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=font_sans(9, "normal"),
            padx=10,
            pady=7,
            cursor="hand2",
        )
        lbl.pack(fill=tk.X)

        indicator = tk.Frame(btn_wrap, bg=BG_CARD, height=2)
        indicator.pack(fill=tk.X)

        lbl.bind("<Button-1>", lambda _e, i=idx: self.select(i))
        lbl.bind("<Enter>", lambda _e, i=idx: self._on_hover(i, True))
        lbl.bind("<Leave>", lambda _e, i=idx: self._on_hover(i, False))

        self._tabs.append({
            "frame": child,
            "wrap": btn_wrap,
            "label": lbl,
            "indicator": indicator,
            "text": text,
        })
        if self._active_idx == -1:
            self.select(0)

    def _on_hover(self, idx: int, entering: bool) -> None:
        if idx == self._active_idx or idx >= len(self._tabs):
            return
        tab = self._tabs[idx]
        tab["label"].configure(
            bg=BG_HOVER if entering else BG_CARD,
            fg=TEXT_PRIMARY if entering else TEXT_MUTED,
        )

    def select(self, tab_id: int) -> None:
        if not (0 <= tab_id < len(self._tabs)):
            return
        for i, tab in enumerate(self._tabs):
            if i == tab_id:
                tab["label"].configure(bg=BG_CANVAS, fg=TEXT_PRIMARY, font=font_sans(9, "bold"))
                tab["indicator"].configure(bg=ACCENT_CYAN)
                tab["frame"].pack(in_=self._content, fill=tk.BOTH, expand=True)
            else:
                tab["label"].configure(bg=BG_CARD, fg=TEXT_MUTED, font=font_sans(9, "normal"))
                tab["indicator"].configure(bg=BG_CARD)
                tab["frame"].pack_forget()
        self._active_idx = tab_id
        if self._on_tab_change is not None:
            self._on_tab_change(tab_id)

    def current_index(self) -> int:
        return self._active_idx
