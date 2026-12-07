"""
Opening screen: a short fly-through of a dark trading floor, the name of the system, then the app.

Everything is built from HTML and CSS (no video, no images), so it loads instantly:
a back wall of trading screens with live-looking charts, two side walls, a glowing floor grid,
a scrolling ticker band with real closing prices, and a slow camera push-in.
It is shown once per visit and then slides up to reveal the app.
"""
import numpy as np
import pandas as pd

UP, DOWN = "#3DDC84", "#FF5C5C"
DURATION = 3.6          # seconds of the fly-through
EXIT_AFTER = 2.4        # seconds after the app has drawn its hero before the intro slides away


def _spark(seed: int, w: int = 160, h: int = 60, n: int = 40) -> tuple[str, bool]:
    """A random-walk line for one screen. Returns the SVG points and whether it ended up."""
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0.15, 1.0, n))
    lo, hi = walk.min(), walk.max()
    ys = h - 4 - (walk - lo) / (hi - lo or 1) * (h - 8)
    xs = np.linspace(0, w, n)
    pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in zip(xs, ys))
    return pts, walk[-1] >= walk[0]


def _screen(seed: int, label: str, change: float | None) -> str:
    pts, up = _spark(seed)
    if change is not None:
        up = change >= 0
    color = UP if up else DOWN
    pct = f"{change:+.2%}" if change is not None else ""
    delay = (seed * 0.37) % 2.5
    return (f'<div class="tf-screen" style="animation-delay:{delay:.2f}s">'
            f'<div class="tf-screen-head"><b>{label}</b><span style="color:{color}">{pct}</span></div>'
            f'<svg viewBox="0 0 160 60" preserveAspectRatio="none">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            f'vector-effect="non-scaling-stroke"/></svg></div>')


def build(snap: pd.DataFrame) -> str:
    """HTML for the intro. `snap` has the last closes per ticker (columns: last, change)."""
    quotes = [(t, row["last"], row["change"]) for t, row in snap.iterrows()] if not snap.empty else []
    labels = [q[0] for q in quotes] or ["SPY", "AAPL", "MSFT", "JPM", "XOM", "NEE", "CAT", "HD"]
    changes = {q[0]: q[2] for q in quotes}

    def wall(n: int, start: int) -> str:
        return "".join(_screen(start + i, labels[(start + i) % len(labels)],
                               changes.get(labels[(start + i) % len(labels)])) for i in range(n))

    ticker = "".join(
        f'<span class="tf-q"><b>{"S&amp;P 500" if t == "SPY" else t}</b> {last:,.2f} '
        f'<span style="color:{UP if ch >= 0 else DOWN}">{"▲" if ch >= 0 else "▼"} {ch:+.2%}</span></span>'
        for t, last, ch in quotes)

    return f"""
<style>
.tf-intro {{ position: fixed; inset: 0; z-index: 1000100; overflow: hidden; background: #030405; }}
/* It leaves only once the app is ready (its hero exists), so it also covers the data loading. */
.stApp:has(.hero) .tf-intro {{ animation: tf-out 0.9s cubic-bezier(.7,0,.3,1) {EXIT_AFTER}s forwards; }}
@keyframes tf-out {{ to {{ transform: translateY(-100%); visibility: hidden; }} }}
.tf-room {{ position: absolute; inset: 0; perspective: 900px; perspective-origin: 50% 42%; }}
.tf-world {{ position: absolute; left: 50%; top: 50%; transform-style: preserve-3d;
  animation: tf-dolly {DURATION + 0.9}s cubic-bezier(.25,.1,.25,1) both; }}
@keyframes tf-dolly {{ from {{ transform: translateZ(-240px) rotateY(-2deg); }}
                      to   {{ transform: translateZ(70px) rotateY(1deg); }} }}
.tf-wall {{ position: absolute; display: grid; gap: 14px; padding: 16px; box-sizing: border-box;
  background: linear-gradient(#0b0d10, #07080a); border: 1px solid #15181c; }}
.tf-back {{ width: 1500px; height: 560px; left: -750px; top: -330px; transform: translateZ(-700px);
  grid-template-columns: repeat(6, 1fr); grid-template-rows: 70px repeat(3, 1fr); }}
.tf-left, .tf-right {{ width: 1100px; height: 560px; top: -330px; grid-template-columns: repeat(4, 1fr);
  grid-template-rows: repeat(3, 1fr); }}
.tf-left  {{ left: -1300px; transform: translateZ(-220px) rotateY(62deg); }}
.tf-right {{ left: 200px;  transform: translateZ(-220px) rotateY(-62deg); }}
.tf-band {{ grid-column: 1 / -1; display: flex; align-items: center; overflow: hidden; white-space: nowrap;
  background: #000; border: 1px solid #1e2328; border-radius: 6px; font: 600 22px/1 "Inter", sans-serif;
  color: #e5e7eb; box-shadow: 0 0 24px rgba(61,220,132,.12) inset; }}
.tf-band-track {{ display: inline-block; animation: tf-scroll 14s linear infinite; }}
.tf-q {{ margin-right: 48px; }}
@keyframes tf-scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
.tf-screen {{ background: radial-gradient(120% 120% at 50% 0%, #10161b, #06090b); border: 1px solid #1d242b;
  border-radius: 6px; padding: 8px 10px; display: flex; flex-direction: column; gap: 4px;
  box-shadow: 0 0 18px rgba(80,160,255,.08); animation: tf-flicker 2.6s ease-in-out infinite; }}
.tf-screen-head {{ display: flex; justify-content: space-between; font: 600 13px "Inter", sans-serif; color: #cbd5e1; }}
.tf-screen svg {{ flex: 1; width: 100%; min-height: 0; }}
@keyframes tf-flicker {{ 0%, 100% {{ opacity: .92; }} 50% {{ opacity: .6; }} }}
.tf-floor {{ position: absolute; width: 3000px; height: 2400px; left: -1500px; top: 230px;
  transform: rotateX(90deg) translateZ(0); transform-origin: top;
  background:
    repeating-linear-gradient(90deg, rgba(120,170,255,.16) 0 1px, transparent 1px 120px),
    repeating-linear-gradient(0deg, rgba(120,170,255,.16) 0 1px, transparent 1px 120px);
  mask-image: radial-gradient(60% 55% at 50% 0%, #000 20%, transparent 75%); }}
.tf-desk {{ position: absolute; height: 26px; top: 170px; background: linear-gradient(#1a1e23, #0c0e10);
  border-top: 1px solid #2a3038; border-radius: 4px; }}
.tf-vignette {{ position: absolute; inset: 0; pointer-events: none;
  background: radial-gradient(70% 70% at 50% 45%, transparent 30%, rgba(0,0,0,.85) 100%); }}
.tf-title {{ position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center;
  justify-content: center; text-align: center; color: #fff; pointer-events: none; }}
.tf-kicker {{ font: 500 14px "Inter", sans-serif; letter-spacing: .4em; text-transform: uppercase; color: #a1a1aa;
  animation: tf-in 1s ease .3s both; }}
.tf-name {{ font-family: "Space Grotesk", sans-serif; font-weight: 700; font-size: clamp(2.6rem, 7vw, 6.4rem);
  letter-spacing: -.03em; line-height: 1; margin: 18px 0 20px; text-shadow: 0 0 40px rgba(255,255,255,.25);
  animation: tf-name 1.4s cubic-bezier(.2,.7,.2,1) .5s both; }}
.tf-line {{ height: 2px; width: min(520px, 60vw); background: linear-gradient(90deg, transparent, #fff, transparent);
  transform-origin: center; animation: tf-grow 1.2s cubic-bezier(.2,.7,.2,1) 1.1s both; }}
.tf-tag {{ margin-top: 18px; font: 400 16px "Inter", sans-serif; color: #d4d4d8; animation: tf-in 1s ease 1.5s both; }}
@keyframes tf-in {{ from {{ opacity: 0; transform: translateY(12px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes tf-name {{ from {{ opacity: 0; letter-spacing: .25em; filter: blur(12px); }}
                     to   {{ opacity: 1; letter-spacing: -.03em; filter: blur(0); }} }}
@keyframes tf-grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
/* the hero's own animations wait until the intro has slid away */
.hero.after-intro .hero-text,
.hero.after-intro .hero-line, .hero.after-intro .hero-area,
.hero.after-intro .hero-final, .hero.after-intro .hero-dot {{ animation-delay: {EXIT_AFTER + 0.9}s; }}
@media (prefers-reduced-motion: reduce) {{ .tf-intro {{ display: none; }} }}
</style>
<div class="tf-intro" aria-hidden="true">
  <div class="tf-room"><div class="tf-world">
    <div class="tf-floor"></div>
    <div class="tf-wall tf-back">
      <div class="tf-band"><div class="tf-band-track">{ticker}{ticker}</div></div>
      {wall(18, 0)}
    </div>
    <div class="tf-wall tf-left">{wall(12, 20)}</div>
    <div class="tf-wall tf-right">{wall(12, 40)}</div>
    <div class="tf-desk" style="width:520px; left:-620px; transform: translateZ(80px)"></div>
    <div class="tf-desk" style="width:520px; left:100px; transform: translateZ(80px)"></div>
    <div class="tf-desk" style="width:640px; left:-320px; transform: translateZ(-260px)"></div>
  </div></div>
  <div class="tf-vignette"></div>
  <div class="tf-title">
    <div class="tf-kicker">Welcome to</div>
    <div class="tf-name">Smart Portfolio-Optimizer</div>
    <div class="tf-line"></div>
    <div class="tf-tag">Split your money. See if it would have worked.</div>
  </div>
</div>"""
