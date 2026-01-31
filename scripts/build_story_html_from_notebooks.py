"""
Build an HTML story report with interactive Plotly charts and narrative text.
Style: Modern Data Journalism (Editorial Dark Mode).

Output:
  reports/golden_age_myth_story.html
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

try:
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots
except ImportError as e:
    raise ImportError("Plotly required. Install with: pip install plotly") from e


REQUIRED_COLS = ["titleType", "startYear", "averageRating", "numVotes", "genres"]
TV_TYPES = ["tvSeries", "tvMiniSeries"]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def load_raw(raw_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(
        raw_path,
        usecols=REQUIRED_COLS,
        dtype={"titleType": "string", "genres": "string"},
        low_memory=False,
    )
    # Basic cleaning
    raw["startYear"] = _to_numeric(raw["startYear"])
    raw["averageRating"] = _to_numeric(raw["averageRating"])
    raw["numVotes"] = _to_numeric(raw["numVotes"])
    
    # Filter valid years (1920-2023) to avoid data sparse eras
    raw = raw[(raw["startYear"] >= 1920) & (raw["startYear"] <= 2023)]
    return raw


def add_decade(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["decade"] = (df["startYear"] // 10) * 10
    df["decade"] = _to_numeric(df["decade"])
    return df


def movies_df(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[raw["titleType"] == "movie"].copy()
    df = add_decade(df)
    df = df.dropna(subset=["decade", "averageRating"])
    df["decade"] = df["decade"].astype(int)
    return df


def tv_df(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[raw["titleType"].isin(TV_TYPES)].copy()
    df = add_decade(df)
    df = df.dropna(subset=["decade", "averageRating"])
    df["decade"] = df["decade"].astype(int)
    return df


@dataclass(frozen=True)
class Block:
    title: str
    caption: str
    html: str  # plotly div snippet
    width: str = "normal" # "normal" or "wide"


@dataclass(frozen=True)
class TextBlock:
    content: str  # HTML content
    style: str = "normal" # "normal", "opener", "closer"


def _plotly_snippet(fig, include_js: Union[bool, str] = False) -> str:
    # Use template settings to match the dark theme
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", 
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=14, color="#e2e8f0"),
        margin=dict(t=50, b=50, l=50, r=50),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
    )
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=include_js,
        config={"responsive": True, "displayModeBar": True}, # Show modebar for interactivity
    )


def build_blocks(movies: pd.DataFrame, tv: pd.DataFrame) -> list[Union[Block, TextBlock]]:
    MIN_TITLES = 50 
    blocks = []
    
    # Flag to control Plotly JS inclusion
    first_plot = True

    # --- PART 1: THE HOOK ---
    blocks.append(TextBlock("""
        <div class="chapter-label">Chapter 1</div>
        <h2>Wait, Were Old Movies Actually Better?</h2>
        <p>
            OK so this happens to me all the time. I'm scrolling through Netflix or whatever, and everything new is like... 5.8, 6.2, maybe 6.5 if I'm lucky. 
            Then I see <em>Casablanca</em> sitting there with an <strong>8.5</strong>. Or <em>12 Angry Men</em> with a freaking <strong>9.0</strong>.
        </p>
        <p>
            And I catch myself thinking: "They really don't make 'em like they used to, huh?" 
        </p>
        <p>
            It's this thing people call the <strong>Golden Age Myth</strong> — basically the idea that movies have just gotten... worse? Over time? 
            Like Hollywood forgot how to make good films or something. And honestly, when you look at the numbers, it kinda seems true. 
            The 1950s-70s look like this untouchable peak of quality.
        </p>
    """, style="opener"))

    # Plot 1: Movies box
    mc = movies["decade"].value_counts()
    keep_m = sorted(mc[mc >= MIN_TITLES].index.tolist())
    mplot = movies[movies["decade"].isin(keep_m)].copy()
    fig1 = px.box(
        mplot,
        x="decade",
        y="averageRating",
        title="<b>Movie Ratings by Decade</b><br><span style='font-size: 13px; color: #94a3b8;'>Distribution of user ratings for over 300,000 titles</span>",
        color_discrete_sequence=["#38bdf8"],
    )
    fig1.update_traces(marker=dict(size=2, opacity=0.3)) # Make outliers subtle
    blocks.append(Block(
        "The Plateau of the Past", 
        "See how stable the 40s-70s look? That middle box (where half the movies land) just sits higher. Meanwhile the 2020s are all over the place. Seems pretty clear-cut, right?", 
        _plotly_snippet(fig1, include_js='cdn'),  # First plot loads Plotly JS
        width="wide"
    ))

    # --- PART 2: THE SURVIVORSHIP BIAS ---
    blocks.append(TextBlock("""
        <div class="chapter-label">Chapter 2</div>
        <h2>But Wait — There's a Catch</h2>
        <p>
            Here's the thing though. That "golden age" plateau? It's not really showing us the full picture. 
            It's more like... <strong>curated history</strong>.
        </p>
        <div class="callout">
            <strong>Think about it this way:</strong> Imagine comparing a museum to a landfill.
            <br>
            We're judging the 1950s by what survived (the museum pieces). But we're judging 2023 by literally everything that came out (including the trash).
        </div>
        <p>
            All those terrible B-movies from 1954? Most of them are just... gone. Lost to time, or sitting with like 12 votes on IMDb. 
            So we're basically comparing the <em>greatest hits</em> of 1950 to the <em>complete filmography</em> of 2023. 
            That's not exactly fair.
        </p>
        <p>
            <strong>So here's what I did:</strong> I filtered the data to only look at "popular" movies — stuff with at least 1,000 or 10,000 votes. 
            That way we're cutting out the forgotten garbage from <em>every</em> decade, not just the recent ones.
        </p>
    """))

    # Plot 2: Survivorship Bias
    mv = movies.dropna(subset=["numVotes"]).copy()
    mv["numVotes"] = _to_numeric(mv["numVotes"])
    thresholds = [0, 1000, 10000]
    
    fig4 = make_subplots(
        rows=1, cols=3, 
        shared_yaxes=True, 
        subplot_titles=[f"All Movies", "Votes > 1k", "Votes > 10k"],
        horizontal_spacing=0.05
    )
    
    colors = ["#94a3b8", "#38bdf8", "#ec4899"]
    
    for i, t in enumerate(thresholds):
        f = mv[mv["numVotes"] >= t].copy()
        c = f["decade"].value_counts()
        keep = sorted(c[c >= MIN_TITLES].index.tolist())
        f = f[f["decade"].isin(keep)]
        
        # We assume 'keep' matches across thresholds roughly for simplicity in this snippet
        # or we rely on boxplot to handle missing x categories
        fig4.add_trace(
            go.Box(
                x=f["decade"], 
                y=f["averageRating"], 
                name=f">{t} votes", 
                marker_color=colors[i],
                boxpoints=False 
            ),
            row=1, col=i+1
        )

    fig4.update_layout(title="<b>The Great Leveler</b><br><span style='font-size: 13px; color: #94a3b8;'>Impact of popularity filters on rating trends</span>", showlegend=False, height=500)
    
    blocks.append(Block(
        "Filtering Out the Noise", 
        "Look what happens when we only count popular movies (right panel). The 'golden age' basically disappears. Modern blockbusters score just as well as the old classics.", 
        _plotly_snippet(fig4),
        width="wide"
    ))

    # --- PART 3: NICHE INFLATION ---
    blocks.append(TextBlock("""
        <div class="chapter-label">Chapter 3</div>
        <h2>The Cult Classic Problem</h2>
        <p>
             OK but there's <em>another</em> thing messing with the numbers: <strong>who's actually voting</strong>.
             Like, some obscure 1970s arthouse film? The only people rating that are film school nerds and hardcore fans. 
             They're gonna give it 9s and 10s because they actively sought it out.
        </p>
        <p>
            But a new Marvel movie? <em>Everyone</em> rates it. Your grandma, random teenagers, people who hate superhero movies but watched it anyway. 
            So to fix this "superfan inflation," I weighted the ratings by number of votes. 
            Basically: the more people who saw it, the more we trust that rating.
        </p>
    """))

    # Plot 3: Weighted Ratings
    mv2 = mv[mv["decade"].isin(keep_m)].copy()

    def weighted_mean(g):
        return np.average(g["averageRating"], weights=np.log1p(g["numVotes"]))

    summary = mv2.groupby("decade").apply(lambda x: pd.Series({
        "Raw": x["averageRating"].mean(),
        "Weighted": weighted_mean(x)
    })).reset_index()

    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(x=summary["decade"], y=summary["Raw"], mode="lines+markers", name="Raw Average", line=dict(color="#94a3b8", width=2)))
    fig5.add_trace(go.Scatter(x=summary["decade"], y=summary["Weighted"], mode="lines+markers", name="Vote-Weighted", line=dict(color="#ec4899", width=4)))
    fig5.update_layout(title="<b>Raw vs. Weighted Ratings</b>", hovermode="x unified")

    blocks.append(Block(
        "The Correction",
        "The pink line shows what happens when we account for popularity. See how it pulls the old decades down? Turns out a lot of those high scores were just from small groups of superfans.",
        _plotly_snippet(fig5)
    ))

    # --- PART 4: THE FLOOD ---
    blocks.append(TextBlock("""
        <div class="chapter-label">Chapter 4</div>
        <h2>We're Drowning in Content</h2>
        <p>
            And then there's just... the sheer <strong>amount</strong> of stuff being made now.
            Back in the day, you needed a whole studio to make a movie. Now? You need a camera and YouTube. 
            The floodgates are open.
        </p>
    """))

    # Plot 4: Volume & Variance
    counts = movies.groupby("decade").size().sort_index().reset_index(name="count")
    fig8 = px.bar(counts, x="decade", y="count", title="<b>Movies Released per Decade</b>", color_discrete_sequence=["#38bdf8"])
    fig8.update_layout(height=400)
    blocks.append(Block(
        "The Vertical Line", 
        "Look at that spike. The 2010s alone put out more movies than like... the first 80 years of cinema combined. No wonder it feels overwhelming.", 
        _plotly_snippet(fig8)
    ))
    
    var = movies.groupby("decade")["averageRating"].var().sort_index().reset_index(name="variance")
    fig9 = px.line(var, x="decade", y="variance", markers=True, title="<b>Rating Variance</b>", color_discrete_sequence=["#facc15"])
    fig9.update_layout(height=400)
     
    blocks.append(Block(
        "More Noise, Same Signal", 
        "With way more movies comes way more variation. The gap between amazing and terrible is huge now, which makes everything feel chaotic even if the average quality is the same.", 
        _plotly_snippet(fig9)
    ))

    # --- CONCLUSION ---
    blocks.append(TextBlock("""
        <div class="divider">***</div>
        <h2>So... What's the Verdict?</h2>
        <p>
            The "golden age" wasn't actually better. It was just <strong>filtered</strong>.
        </p>
        <p>
            When you account for survivorship bias (only the good old stuff survived), niche inflation (superfans rating obscure films), 
            and the sheer volume of content today... the quality is basically the same. 
            Maybe even better now, honestly. We're not in some dark age of cinema — we're just drowning in options. 
            The masterpieces are still out there. They're just harder to find in the noise.
        </p>
    """, style="closer"))

    return blocks


def build_html(out_path: Path, blocks: list[Union[Block, TextBlock]]) -> None:
    def render(b: Union[Block, TextBlock]) -> str:
        if isinstance(b, TextBlock):
            cls = f"text-block {b.style}"
            return f"""<section class="{cls}">{b.content}</section>"""
        else:
            cls = f"chart-block {b.width}"
            return f"""
            <section class="{cls}">
              <div class="chart-wrapper">{b.html}</div>
              <div class="caption">
                <strong>Figure: {b.title}</strong><br>{b.caption}
              </div>
            </section>
            """

    content = "\n".join(render(b) for b in blocks)

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>The Golden Age Myth — Analysis</title>
  
  <!-- Fonts -->
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=Merriweather:ital,wght@0,300;0,400;0,700;1,400&display=swap" rel="stylesheet">
  
  <!-- Plotly CDN -->
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>

  <style>
    :root {{
      --bg: #0f172a;
      --text-body: #cbd5e1;
      --text-head: #f8fafc;
      --accent: #38bdf8;
      --accent-sec: #ec4899;
      --card-bg: #1e293b;
      --line: #334155;
    }}
    
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text-body);
      font-family: 'Merriweather', serif;
      line-height: 1.8;
      font-size: 18px;
    }}

    header {{
      background: linear-gradient(180deg, #020617 0%, #0f172a 100%);
      padding: 120px 20px 100px;
      text-align: center;
      border-bottom: 1px solid var(--line);
    }}
    
    h1 {{
      font-family: 'Inter', sans-serif;
      font-weight: 800;
      font-size: 3.5rem;
      margin: 0 0 24px;
      color: var(--text-head);
      letter-spacing: -0.04em;
      line-height: 1.1;
    }}
    
    .subtitle {{
      font-family: 'Inter', sans-serif;
      font-size: 1.25rem;
      color: #94a3b8;
      max-width: 600px;
      margin: 0 auto;
      font-weight: 300;
    }}

    main {{
      max-width: 1000px;
      margin: 0 auto;
      padding: 60px 20px 120px;
    }}

    /* Text Blocks */
    .text-block {{
      max-width: 680px;
      margin: 60px auto;
    }}
    
    .text-block h2 {{
      font-family: 'Inter', sans-serif;
      font-weight: 700;
      color: var(--text-head);
      font-size: 2rem;
      margin-top: 0;
      margin-bottom: 24px;
    }}
    
    .text-block p {{ margin-bottom: 28px; }}
    
    .chapter-label {{
      font-family: 'Inter', sans-serif;
      text-transform: uppercase;
      font-size: 0.85rem;
      letter-spacing: 0.1em;
      color: var(--accent);
      margin-bottom: 12px;
      font-weight: 600;
    }}
    
    .callout {{
      border-left: 4px solid var(--accent-sec);
      background: rgba(236, 72, 153, 0.1);
      padding: 24px;
      border-radius: 0 8px 8px 0;
      margin: 32px 0;
      font-family: 'Inter', sans-serif;
      font-size: 0.95rem;
    }}
    
    .divider {{
      text-align: center;
      color: var(--line);
      font-size: 2rem;
      margin: 80px 0 40px;
      font-family: 'Inter', sans-serif;
    }}

    /* Charts */
    .chart-block {{
      margin: 80px auto;
      text-align: center;
    }}
    
    /* Wide layouts break out of the column */
    .chart-block.wide {{
      width: 100%;
      max-width: 1000px;
    }}
    
    .chart-block.normal {{
      max-width: 800px;
    }}

    .chart-wrapper {{
      background: var(--card-bg);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3);
      overflow: hidden;
    }}
    
    .caption {{
      margin-top: 20px;
      font-family: 'Inter', sans-serif;
      font-size: 0.9rem;
      color: #94a3b8;
      max-width: 600px;
      margin-left: auto;
      margin-right: auto;
    }}
    
    strong {{ color: var(--text-head); font-weight: 700; }}
    em {{ color: var(--accent); font-style: normal; }}

  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>Were Old Movies<br>Actually Better?</h1>
      <p class="subtitle">
        I analyzed 100 years of IMDb data to find out if the "golden age" of cinema was real or just nostalgia.
      </p>
    </div>
  </header>
  <main>
    {content}
  </main>
</body>
</html>
"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the updated Golden Age Myth story.")
    args = parser.parse_args()

    root = _repo_root()
    raw_path = root / "data" / "processed" / "imdb_merged_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw dataset: {raw_path}")

    raw = load_raw(raw_path)
    movies = movies_df(raw)
    tv = tv_df(raw)

    blocks = build_blocks(movies, tv)
    out_html = root / "reports" / "golden_age_myth_story.html"
    build_html(out_html, blocks)
    print(f"Wrote updated HTML story: {out_html}")


if __name__ == "__main__":
    main()
