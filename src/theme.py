"""
Colors and chart style for the dashboard.
Black and white, like a financial news site: black menus with white text,
a white page and white charts, green/red for gains/losses and gold as a highlight.
"""
import plotly.graph_objects as go
import plotly.io as pio

# Page
BG = "#FFFFFF"          # page and chart background (same as config.toml)
SURFACE = "#F5F6F8"     # light grey: inputs and cards on the white page
BORDER = "#E3E5E8"      # card borders and chart gridlines
TEXT = "#111111"
MUTED = "#8A9099"       # secondary text, single-stock dots, SPY line

# Menus (sidebar)
MENU_BG = "#0B0B0B"
MENU_SURFACE = "#1C1C1C"
MENU_TEXT = "#FFFFFF"

# Price strip at the top (on black): brighter green/red so they read well on a dark background
TAPE_UP = "#3DDC84"
TAPE_DOWN = "#FF5C5C"

# Chart colors
INK = "#111111"         # main series: your portfolio, allocation bars
FRONTIER = "#111111"    # efficient frontier line
GREEN = "#0E9F4F"
RED = "#D92D20"
GOLD = "#F2A900"        # highlights: min-variance point, risk contribution
PURPLE = "#7A5AF8"

# Order used when a chart has several series (e.g. backtest strategies)
SERIES = [INK, GREEN, GOLD, PURPLE, MUTED, RED]

# Correlation heatmap: green (move apart) -> white (unrelated) -> red (move together)
DIVERGING = [[0.0, GREEN], [0.5, BG], [1.0, RED]]


def register_plotly_template() -> None:
    """Make every Plotly chart match the app: white background, light grey grid, dark text."""
    template = go.layout.Template(pio.templates["plotly_white"])
    template.layout.update(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Source Sans Pro, sans-serif"),
        colorway=SERIES,
        xaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor="#C9CDD2"),
        yaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor="#C9CDD2"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=INK, font=dict(color=TEXT)),
        dragmode=False,                   # dragging does nothing; zoom with the +/- buttons
    )
    pio.templates["clean"] = template
    pio.templates.default = "clean"


# Plotly toolbar: only one-click actions, so the mouse never gets stuck in a zoom/pan mode
PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["zoom2d", "pan2d", "select2d", "lasso2d", "autoScale2d"],
}

# In the full-screen window: the toolbar is always visible and includes zoom-to-area and pan
FULL_SCREEN_CONFIG = {
    "displaylogo": False,
    "displayModeBar": True,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
}


# Each bar starts 40 ms after the previous one, so the bars grow in a wave
BAR_STAGGER = "\n".join(
    f'[class*="st-key-chart_"] .bars .point:nth-child({i}) path {{ animation-delay: {(i - 1) * 0.04:.2f}s; }}'
    for i in range(2, 21)
)

CSS = f"""
<style>
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap");
@keyframes fadeIn {{
  from {{ opacity: 0; transform: translateY(8px); }}
  to   {{ opacity: 1; transform: none; }}
}}
[role="tabpanel"], [data-baseweb="tab-panel"] {{ animation: fadeIn 0.45s ease-out; }}

[data-testid="stAppViewContainer"] {{ background: {BG}; }}
[data-testid="stHeader"] {{ background: transparent; }}
/* less empty space above the hero: the page starts just under Streamlit's top bar (about 60px) */
[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 3.75rem; }}

/* menus: black with white text */
[data-testid="stSidebar"] {{ background: {MENU_BG}; }}
/* selected stocks in the sidebar: white chips with black text */
[data-testid="stSidebar"] [data-baseweb="tag"],
[data-testid="stSidebar"] [data-tag] {{ background-color: {MENU_TEXT} !important; color: {MENU_BG} !important; }}
[data-testid="stSidebar"] [data-baseweb="tag"] *,
[data-testid="stSidebar"] [data-tag] * {{ color: {MENU_BG} !important; }}
[data-testid="stSidebar"] [data-tag] svg path {{ stroke: {MENU_BG} !important; }}

/* metric cards */
[data-testid="stMetric"] {{
  background: {BG};
  border: 1px solid {BORDER};
  border-radius: 16px;
  padding: 18px 22px;
  transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
  animation: hero-rise 0.6s cubic-bezier(.2,.7,.2,1) both;
}}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {{ animation-delay: .08s; }}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {{ animation-delay: .16s; }}
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {{ animation-delay: .24s; }}
[data-testid="stMetric"]:hover {{
  transform: translateY(-6px);
  border-color: {INK};
  box-shadow: 0 18px 40px rgba(0,0,0,0.14);
}}
[data-testid="stMetricValue"] {{ font-family: "Space Grotesk", sans-serif; }}
[data-testid="stMetricValue"] {{ color: {TEXT}; }}

/* date picker (opens from the black sidebar): white numbers on dark, greyed-out days you can't pick */
[data-testid="stDateInputCalendar"] {{ color: {MENU_TEXT}; }}
[data-testid="stDateInputCalendar"] [role="button"]:not([data-selected]) {{ color: {MENU_TEXT} !important; }}
[data-testid="stDateInputCalendar"] [role="button"][data-disabled] {{ color: rgba(255,255,255,0.3) !important; }}
[data-testid="stDateInputCalendar"] [role="button"][data-outside-month]:not([data-disabled]) {{ color: rgba(255,255,255,0.55) !important; }}
[data-testid="stDateInputCalendar"] [role="button"]:not([data-selected]):not([data-disabled]):hover {{
  background-color: #333333 !important; }}

/* charts: one way to go full screen (our own button), so hide Streamlit's built-in one */
[data-testid="stPlotlyChart"] button[aria-label="Fullscreen"],
[data-testid="stPlotlyChart"] .modebar-btn[data-title="Fullscreen"] {{ display: none !important; }}
/* the full-screen chart window fills almost the whole screen */
div[role="dialog"]:has([data-testid="stPlotlyChart"]) {{ width: 96vw !important; max-width: 96vw !important; }}

/* ---------- hero: the black opening section ---------- */
.hero {{
  position: relative; overflow: hidden; color: {MENU_TEXT};
  background: radial-gradient(120% 90% at 78% 40%, #1d1d21 0%, #050505 62%);
  border-radius: 22px; padding: 18px clamp(18px, 3vw, 40px) 36px; margin: 0 0 18px;
  font-family: "Inter", "Source Sans Pro", sans-serif;
}}
.hero-body {{ display: flex; flex-wrap: wrap; align-items: center; gap: 36px; margin-top: 34px; }}
.hero-text {{ flex: 1 1 380px; min-width: 0; animation: hero-rise 0.8s cubic-bezier(.2,.7,.2,1) both; }}
.hero-kicker {{ font-size: 0.8rem; letter-spacing: .18em; text-transform: uppercase; color: #A1A1AA; }}
.hero .hero-title {{
  font-family: "Space Grotesk", sans-serif; font-weight: 700; color: {MENU_TEXT};
  font-size: clamp(2.3rem, 4vw, 3.8rem); line-height: 1.0; letter-spacing: -0.03em;
  margin: 14px 0 18px; padding: 0;
}}
.hero-sub {{ font-size: 1.12rem; line-height: 1.55; color: #D4D4D8; max-width: 520px; margin: 0 0 18px; }}
.hero-note {{ font-size: 0.85rem; color: #A1A1AA; }}
@keyframes hero-rise {{ from {{ opacity: 0; transform: translateY(22px); }} to {{ opacity: 1; transform: none; }} }}

/* the chart that grows when the page opens */
.hero-chart {{ flex: 1 1 380px; min-width: 0; }}
.hero-chart svg {{ width: 100%; height: 260px; display: block; overflow: visible; }}
.hero-chart-head, .hero-chart-foot {{ display: flex; justify-content: space-between; align-items: baseline;
  gap: 12px; font-size: 0.85rem; color: #A1A1AA; }}
.hero-chart-head {{ margin-bottom: 10px; }}
.hero-chart-foot {{ margin-top: 10px; }}
.hero-final {{ font-family: "Space Grotesk", sans-serif; font-size: 2rem; font-weight: 700; color: {MENU_TEXT};
  animation: hero-pop 2.9s ease both; }}
.hero-caveat {{ margin-top: 12px; font-size: 0.8rem; color: #A1A1AA; }}
.hero-key-mine {{ color: {MENU_TEXT}; font-weight: 500; }}
.hero-key-spy {{ color: #A1A1AA; }}
.hero-grid {{ stroke: #27272A; stroke-width: 1; vector-effect: non-scaling-stroke; }}
.hero-line {{ fill: none; vector-effect: non-scaling-stroke; stroke-linejoin: round;
  stroke-dasharray: 1; animation: hero-draw 2.4s cubic-bezier(.45,.05,.25,1) .3s both; }}
.hero-mine {{ stroke: {MENU_TEXT}; stroke-width: 3; }}
.hero-spy {{ stroke: #71717A; stroke-width: 2; }}
.hero-area {{ animation: hero-wipe 2.4s cubic-bezier(.45,.05,.25,1) .3s both; }}
.hero-dot {{ fill: {MENU_TEXT}; filter: drop-shadow(0 0 8px rgba(255,255,255,.9));
  transform-box: fill-box; transform-origin: center; animation: hero-pop 2.9s ease both; }}
@keyframes hero-draw {{ from {{ stroke-dashoffset: 1; }} to {{ stroke-dashoffset: 0; }} }}
@keyframes hero-wipe {{ from {{ clip-path: inset(0 100% 0 0); }} to {{ clip-path: inset(0 0 0 0); }} }}
@keyframes hero-pop {{ 0%, 85% {{ opacity: 0; transform: scale(.6); }} 100% {{ opacity: 1; transform: none; }} }}

/* moving price strip: a glass bar inside the hero */
.tape {{
  display: flex; align-items: center; gap: 14px; color: {MENU_TEXT};
  background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.16);
  backdrop-filter: blur(14px) saturate(160%); -webkit-backdrop-filter: blur(14px) saturate(160%);
  border-radius: 14px; padding: 10px 16px;
  font-size: 0.92rem; white-space: nowrap; overflow: hidden;
}}
.tape-date {{ color: #A1A1AA; font-size: 0.8rem; flex-shrink: 0; padding-right: 12px;
  border-right: 1px solid rgba(255,255,255,0.18); }}
.tape-window {{ overflow: hidden; flex: 1;
  mask-image: linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent); }}
.tape-track {{ display: inline-block; animation: tape-scroll linear infinite; }}
.tape:hover .tape-track {{ animation-play-state: paused; }}
.tape-item {{ margin-right: 34px; }}
.tape-up {{ color: {TAPE_UP}; }}
.tape-down {{ color: {TAPE_DOWN}; }}
@keyframes tape-scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}

/* charts draw themselves in whenever they update (bars grow, points and lines fade in, growth lines
   draw from left to right). Streamlit redraws a chart from scratch on each change, so the animation
   replays every time the stocks or the strategy change. */
@keyframes grow-x {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes grow-y {{ from {{ transform: scaleY(0); }} to {{ transform: scaleY(1); }} }}
@keyframes fade-in {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
@keyframes reveal {{ from {{ clip-path: inset(0 100% 0 0); }} to {{ clip-path: inset(0 0 0 0); }} }}
[class*="st-key-chart_"] .bars .point path {{ transform-box: fill-box; }}
.st-key-chart_allocation .bars .point path,
.st-key-chart_sectors .bars .point path {{
  transform-origin: left center; animation: grow-x 0.7s cubic-bezier(.2,.8,.2,1) both; }}
.st-key-chart_risk_vs_money .bars .point path {{
  transform-origin: center bottom; animation: grow-y 0.7s cubic-bezier(.2,.8,.2,1) both; }}
{BAR_STAGGER}
[class*="st-key-chart_"] .scatterlayer .points {{ animation: fade-in 0.6s ease-out 0.15s both; }}
.st-key-chart_frontier .scatterlayer .js-line {{ animation: fade-in 0.8s ease-out both; }}
[class*="st-key-chart_growth"] .scatterlayer,
[class*="st-key-chart_drawdown"] .scatterlayer {{ animation: reveal 1.2s cubic-bezier(.3,.7,.3,1) both; }}
.st-key-chart_correlation .heatmaplayer {{ animation: fade-in 0.6s ease-out both; }}

/* stock details window: slides in from the right, like a side panel */
[role="dialog"]:has(.stock-head) {{
  position: fixed !important; top: 0; right: 0; margin: 0 !important;
  width: min(600px, 100vw) !important; max-width: 100vw !important; height: 100vh; max-height: 100vh;
  border-radius: 0 !important; overflow-y: auto; box-shadow: -20px 0 60px rgba(0,0,0,.25);
  background: {BG} !important; z-index: 1000060;
  animation: slide-in 0.35s cubic-bezier(.2,.7,.2,1) both;
}}
@keyframes slide-in {{ from {{ transform: translateX(100%); }} to {{ transform: none; }} }}
.stock-head {{ display: flex; align-items: baseline; gap: 12px; margin-bottom: 4px; }}
.stock-name {{ font-family: "Space Grotesk", sans-serif; font-size: 2rem; font-weight: 700; }}
.stock-ticker {{ color: {MUTED}; font-size: 1rem; }}

/* portfolio check-up: summary strip and insight cards */
.checkup {{ background: {MENU_BG}; color: {MENU_TEXT}; border-radius: 16px; padding: 18px 22px; margin: 8px 0 14px; }}
.checkup-title {{ font-family: "Space Grotesk", sans-serif; font-size: 1.35rem; font-weight: 700; margin-bottom: 10px; }}
.checkup-row {{ display: flex; flex-wrap: wrap; gap: 10px; }}
.checkup-item {{ background: {MENU_SURFACE}; border-radius: 999px; padding: 6px 14px; font-size: .95rem; }}
.checkup-note {{ color: #B8BCC2; font-size: .8rem; margin-top: 10px; }}
.insight-head {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }}
.insight-title {{ color: {MUTED}; font-size: .85rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
.insight-headline {{ font-family: "Space Grotesk", sans-serif; font-size: 1.45rem; font-weight: 700; line-height: 1.25; margin: 6px 0 4px; }}
.light {{ border-radius: 999px; padding: 3px 12px; font-size: .82rem; font-weight: 600; white-space: nowrap; }}
.light-green {{ background: #E6F6EC; color: {GREEN}; }}
.light-yellow {{ background: #FEF5DC; color: #9A6B00; }}
.light-red {{ background: #FDECEA; color: {RED}; }}

/* phones: smaller hero title and tighter page edges */
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"], .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
  .insight-headline {{ font-size: 1.15rem; }}
  .modebar-container {{ display: none; }}      /* chart toolbar covers the chart on a small screen */
}}

/* tabs: black underline on the active tab */
[data-baseweb="tab-highlight"] {{ background-color: {INK}; }}

@media (prefers-reduced-motion: reduce) {{
  [role="tabpanel"], [data-baseweb="tab-panel"] {{ animation: none; }}
  [data-testid="stMetric"], [data-testid="stMetric"]:hover {{ transition: none; transform: none; }}
  .tape-track {{ animation: none; }}
  .hero *, [data-testid="stMetric"], [role="dialog"] {{ animation: none !important; }}
  [class*="st-key-chart_"] * {{ animation: none !important; }}
  .tape-window {{ overflow-x: auto; }}
}}
</style>
"""
