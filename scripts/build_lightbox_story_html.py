"""
Build a simple HTML story page that shows your existing PNG plots
from `reports/assets/` with a click-to-enlarge LIGHTBOX (no Plotly needed).

Output:
  reports/golden_age_myth_lightbox.html
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "reports" / "assets"


@dataclass
class ImgBlock:
    filename: str
    title: str
    caption: str


BLOCKS: list[ImgBlock] = [
    ImgBlock(
        "01_movies_ratings_boxplot_by_decade.png",
        "Movies: rating distribution by decade",
        "Boxplots of movie ratings per decade. The box shows the typical range; the line inside is the median.",
    ),
    ImgBlock(
        "02_tv_ratings_boxplot_by_decade.png",
        "TV: rating distribution by decade",
        "Same idea for TV series & miniseries (episodes excluded).",
    ),
    ImgBlock(
        "03_median_ratings_movies_vs_tv.png",
        "Median ratings by decade (Movies vs TV)",
        "Median rating trend over time for movies and TV.",
    ),
    ImgBlock(
        "04_survivorship_bias_vote_thresholds.png",
        "Survivorship bias via vote thresholds",
        "Three panels show how raising the minimum vote count changes decade comparisons.",
    ),
    ImgBlock(
        "05_raw_vs_vote_weighted_means.png",
        "Raw vs vote‑weighted ratings",
        "Comparing simple averages with vote‑weighted averages by decade.",
    ),
    ImgBlock(
        "06_genre_mix_by_decade.png",
        "Genre mix by decade",
        "Stacked bars show how the top genres change over time.",
    ),
    ImgBlock(
        "07_genre_rating_trends.png",
        "Average rating by genre over time",
        "Line chart of average ratings per genre by decade.",
    ),
    ImgBlock(
        "08_content_explosion_counts.png",
        "Content explosion: titles per decade",
        "How many movies are released per decade.",
    ),
    ImgBlock(
        "09_rating_variance_by_decade.png",
        "Rating variance by decade",
        "Variance (spread) of ratings per decade; more volume → wider spread.",
    ),
]


def build_html(out_path: Path) -> None:
    cards_html = []
    for i, b in enumerate(BLOCKS):
        img_path = ASSETS_DIR / b.filename
        if not img_path.exists():
            # Skip missing images gracefully.
            continue
        rel_src = f"assets/{b.filename}"
        cards_html.append(
            f"""
            <section class="card">
              <h2>{b.title}</h2>
              <figure>
                <img class="thumb" src="{rel_src}" alt="{b.title}" data-full="{rel_src}">
                <figcaption>{b.caption}</figcaption>
              </figure>
            </section>
            """.strip()
        )

    cards = "\n".join(cards_html)

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>The Golden Age Myth — Lightbox Story</title>
  <style>
    :root {{
      --bg: #050814;
      --card: rgba(255,255,255,0.06);
      --text: rgba(255,255,255,0.94);
      --muted: rgba(255,255,255,0.78);
      --line: rgba(255,255,255,0.14);
      --accent: #8bd3ff;
      --maxw: 980px;
      --radius: 16px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
      background: radial-gradient(1200px 700px at 20% -10%, rgba(139, 211, 255, 0.22), transparent 55%),
                  radial-gradient(900px 600px at 110% 10%, rgba(163, 255, 200, 0.12), transparent 60%),
                  var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    header {{
      padding: 40px 20px 20px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(to bottom, rgba(255,255,255,0.06), transparent);
    }}
    .wrap {{ max-width: var(--maxw); margin: 0 auto; }}
    h1 {{ font-size: 34px; margin: 0 0 8px; letter-spacing: -0.02em; }}
    .subtitle {{ color: var(--muted); margin: 0; max-width: 70ch; }}
    main {{ padding: 20px; }}
    .card {{
      background: var(--card);
      border-radius: var(--radius);
      border: 1px solid var(--line);
      padding: 16px 16px 12px;
      margin: 14px auto;
      max-width: var(--maxw);
    }}
    h2 {{ margin: 0 0 10px; font-size: 20px; }}
    figcaption {{ margin-top: 8px; color: var(--muted); font-size: 14px; }}
    img.thumb {{
      width: 100%;
      height: auto;
      border-radius: 12px;
      border: 1px solid var(--line);
      cursor: zoom-in;
      background: rgba(0,0,0,0.2);
    }}
    /* Lightbox overlay */
    .lightbox-overlay {{
      position: fixed;
      inset: 0;
      background: rgba(0,0,0,0.85);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 9999;
    }}
    .lightbox-overlay img {{
      max-width: 95vw;
      max-height: 95vh;
      border-radius: 12px;
      box-shadow: 0 18px 50px rgba(0,0,0,0.8);
    }}
    .lightbox-overlay .close {{
      position: fixed;
      top: 16px;
      right: 20px;
      font-size: 28px;
      color: #fff;
      cursor: pointer;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    .hint {{
      margin-top: 8px;
      color: var(--muted);
      font-size: 13px;
    }}
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>The Golden Age Myth — Visual Story</h1>
      <p class="subtitle">
        Click any chart to view it large. Use this page as a visual companion
        to your final notebook/story text.
      </p>
      <p class="hint">Tip: click outside the image or press ESC to close the lightbox.</p>
    </div>
  </header>
  <main>
    {cards}
  </main>

  <!-- Lightbox overlay -->
  <div class="lightbox-overlay" id="lightbox">
    <span class="close" id="lightbox-close">×</span>
    <img id="lightbox-img" src="" alt="Enlarged plot">
  </div>

  <script>
    (function () {{
      const overlay = document.getElementById('lightbox');
      const imgEl = document.getElementById('lightbox-img');
      const closeEl = document.getElementById('lightbox-close');

      function openLightbox(src) {{
        imgEl.src = src;
        overlay.style.display = 'flex';
      }}

      function closeLightbox() {{
        overlay.style.display = 'none';
        imgEl.src = '';
      }}

      document.querySelectorAll('img.thumb').forEach(img => {{
        img.addEventListener('click', () => {{
          const full = img.getAttribute('data-full') || img.src;
          openLightbox(full);
        }});
      }});

      overlay.addEventListener('click', (e) => {{
        if (e.target === overlay || e.target === closeEl) {{
          closeLightbox();
        }}
      }});

      document.addEventListener('keyup', (e) => {{
        if (e.key === 'Escape') {{
          closeLightbox();
        }}
      }});
    }})();
  </script>
</body>
</html>
"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    if not ASSETS_DIR.exists():
        raise FileNotFoundError(f"Assets directory not found: {ASSETS_DIR}")
    out = ROOT / "reports" / "golden_age_myth_lightbox.html"
    build_html(out)
    print(f"Wrote lightbox HTML: {out}")


if __name__ == "__main__":
    main()

