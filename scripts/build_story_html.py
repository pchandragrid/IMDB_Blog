"""
Build an HTML story report (with interactive Plotly charts) for:
  "The Golden Age Myth" — were movies/TV really better back then?

Outputs:
  - reports/golden_age_myth.html   (self-contained: interactive charts embedded)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


REQUIRED_COLS = ["titleType", "startYear", "averageRating", "numVotes", "genres"]
TV_TYPES = ["tvSeries", "tvMiniSeries"]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _data_paths(root: Path) -> tuple[Path, Path]:
    raw = root / "data" / "processed" / "imdb_merged_raw.csv"
    out_dir = root / "reports"
    return raw, out_dir


def _to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def load_raw(raw_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(
        raw_path,
        usecols=REQUIRED_COLS,
        dtype={"titleType": "string", "genres": "string"},
        low_memory=False,
    )
    raw["startYear"] = _to_numeric(raw["startYear"])
    raw["averageRating"] = _to_numeric(raw["averageRating"])
    raw["numVotes"] = _to_numeric(raw["numVotes"])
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


def _groups_by_decade(
    df: pd.DataFrame,
    *,
    value_col: str,
    min_titles: int = 20,
) -> tuple[list[np.ndarray], list[str]]:
    groups: list[np.ndarray] = []
    labels: list[str] = []
    for decade, grp in df.groupby("decade"):
        if len(grp) >= min_titles:
            groups.append(grp[value_col].to_numpy())
            labels.append(str(int(decade)))
    return groups, labels


def plot_boxplot_by_decade(
    df: pd.DataFrame,
    *,
    title: str,
    min_titles: int = 20,
) -> str:
    """Returns Plotly HTML div JSON as string."""
    groups, labels = _groups_by_decade(df, value_col="averageRating", min_titles=min_titles)
    
    fig = go.Figure()
    
    for i, (group, label) in enumerate(zip(groups, labels), 1):
        fig.add_trace(go.Box(
            y=group,
            name=label,
            boxpoints=False,
            showlegend=False,
            hovertemplate=f"Decade: {label}<br>Rating: %{{y:.2f}}<extra></extra>",
        ))
    
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="Decade",
        yaxis_title="IMDb Average Rating",
        height=450,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=60, r=20, t=60, b=80),
    )
    
    return json.dumps(fig.to_json(), ensure_ascii=False)


def plot_median_trend(movies: pd.DataFrame, tv: pd.DataFrame) -> str:
    """Returns Plotly HTML div JSON as string."""
    movie_median = movies.groupby("decade")["averageRating"].median().sort_index()
    tv_median = tv.groupby("decade")["averageRating"].median().sort_index()
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=movie_median.index,
        y=movie_median.values,
        mode="lines+markers",
        name="Movies",
        line=dict(width=2.5),
        marker=dict(size=8),
        hovertemplate="Decade: %{x}<br>Median Rating: %{y:.2f}<extra></extra>",
    ))
    
    fig.add_trace(go.Scatter(
        x=tv_median.index,
        y=tv_median.values,
        mode="lines+markers",
        name="TV Series/Miniseries",
        line=dict(width=2.5),
        marker=dict(size=8),
        hovertemplate="Decade: %{x}<br>Median Rating: %{y:.2f}<extra></extra>",
    ))
    
    fig.update_layout(
        title=dict(text="Median Ratings by Decade (Movies vs TV)", x=0.5, xanchor="center"),
        xaxis_title="Decade",
        yaxis_title="Median IMDb Rating",
        height=400,
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(x=0.02, y=0.98),
        margin=dict(l=60, r=20, t=60, b=50),
    )
    
    return json.dumps(fig.to_json(), ensure_ascii=False)


def plot_survivorship_bias(movies: pd.DataFrame, *, min_titles: int = 20) -> str:
    """Returns Plotly HTML div JSON as string."""
    df = movies.dropna(subset=["numVotes"]).copy()
    df["numVotes"] = _to_numeric(df["numVotes"])
    df = df.dropna(subset=["numVotes"])
    
    thresholds = [0, 1000, 10000]
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[f"Ratings by Decade (Movies with Votes ≥ {t:,})" for t in thresholds],
        vertical_spacing=0.08,
        shared_xaxes=True,
    )
    
    for idx, t in enumerate(thresholds, 1):
        filtered = df[df["numVotes"] >= t]
        groups, labels = _groups_by_decade(filtered, value_col="averageRating", min_titles=min_titles)
        
        for i, (group, label) in enumerate(zip(groups, labels), 1):
            fig.add_trace(
                go.Box(
                    y=group,
                    name=label,
                    boxpoints=False,
                    showlegend=False,
                    hovertemplate=f"Decade: {label}<br>Rating: %{{y:.2f}}<extra></extra>",
                ),
                row=idx, col=1
            )
    
    fig.update_layout(
        title=dict(text="Survivorship Bias Revealed by Vote Thresholds", x=0.5, xanchor="center", y=0.98),
        height=900,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=60, r=20, t=100, b=80),
    )
    
    fig.update_xaxes(title_text="Decade", row=3, col=1)
    fig.update_yaxes(title_text="IMDb Rating", row=2, col=1)
    
    return json.dumps(fig.to_json(), ensure_ascii=False)


def plot_vote_weighted_trend(movies: pd.DataFrame, *, min_titles: int = 20) -> str:
    """Returns Plotly HTML div JSON as string."""
    df = movies.dropna(subset=["numVotes"]).copy()
    df["numVotes"] = _to_numeric(df["numVotes"])
    df = df.dropna(subset=["numVotes"])
    
    counts = df["decade"].value_counts()
    keep = counts[counts >= min_titles].index
    df = df[df["decade"].isin(keep)]
    
    def weighted_mean(group: pd.DataFrame) -> float:
        w = np.log1p(group["numVotes"].to_numpy())
        return float(np.average(group["averageRating"].to_numpy(), weights=w))
    
    summary = (
        df.groupby("decade")
        .apply(
            lambda x: pd.Series({
                "raw_mean": x["averageRating"].mean(),
                "vote_weighted_mean": weighted_mean(x),
            })
        )
        .reset_index()
        .sort_values("decade")
    )
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=summary["decade"],
        y=summary["raw_mean"],
        mode="lines+markers",
        name="Raw Mean (Each Title Equal)",
        line=dict(width=2.5),
        marker=dict(size=8),
        hovertemplate="Decade: %{x}<br>Raw Mean: %{y:.2f}<extra></extra>",
    ))
    
    fig.add_trace(go.Scatter(
        x=summary["decade"],
        y=summary["vote_weighted_mean"],
        mode="lines+markers",
        name="Vote-Weighted Mean (Log Votes)",
        line=dict(width=2.5),
        marker=dict(size=8),
        hovertemplate="Decade: %{x}<br>Vote-Weighted Mean: %{y:.2f}<extra></extra>",
    ))
    
    fig.update_layout(
        title=dict(text="Raw vs Vote-Weighted Ratings by Decade (Movies)", x=0.5, xanchor="center"),
        xaxis_title="Decade",
        yaxis_title="IMDb Rating",
        height=400,
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(x=0.02, y=0.98),
        margin=dict(l=60, r=20, t=60, b=50),
    )
    
    return json.dumps(fig.to_json(), ensure_ascii=False)


def plot_genre_distribution_and_trends(
    movies: pd.DataFrame,
    *,
    top_n: int = 8,
) -> tuple[str, str]:
    """Returns (bar_chart_json, trend_chart_json) as strings."""
    df = movies.dropna(subset=["genres"]).copy()
    df["genres"] = df["genres"].astype("string")
    df = df.assign(genres=df["genres"].str.split(",")).explode("genres")
    df["genres"] = df["genres"].astype("string").str.strip()
    df = df.dropna(subset=["genres"])
    
    top_genres = df["genres"].value_counts().head(top_n).index.tolist()
    df = df[df["genres"].isin(top_genres)]
    
    # Stacked bar chart
    genre_counts = (
        df.groupby(["decade", "genres"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    
    fig_bar = go.Figure()
    for genre in top_genres:
        fig_bar.add_trace(go.Bar(
            name=genre,
            x=genre_counts.index,
            y=genre_counts[genre],
            hovertemplate=f"Genre: {genre}<br>Decade: %{{x}}<br>Count: %{{y}}<extra></extra>",
        ))
    
    fig_bar.update_layout(
        title=dict(text=f"Genre Mix by Decade (Top {top_n} Genres)", x=0.5, xanchor="center"),
        xaxis_title="Decade",
        yaxis_title="Number of Movies",
        barmode="stack",
        height=480,
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=20, t=80, b=50),
    )
    
    # Line trend chart
    genre_rating = (
        df.groupby(["decade", "genres"])["averageRating"]
        .mean()
        .reset_index()
        .sort_values(["genres", "decade"])
    )
    
    fig_trend = go.Figure()
    colors = ['#8bd3ff', '#a3ffc8', '#ffd700', '#ff6b6b', '#4ecdc4', '#95e1d3', '#f38181', '#aa96da']
    
    for i, genre in enumerate(top_genres):
        sub = genre_rating[genre_rating["genres"] == genre]
        fig_trend.add_trace(go.Scatter(
            x=sub["decade"],
            y=sub["averageRating"],
            mode="lines+markers",
            name=genre,
            line=dict(width=2, color=colors[i % len(colors)]),
            marker=dict(size=6),
            hovertemplate=f"Genre: {genre}<br>Decade: %{{x}}<br>Avg Rating: %{{y:.2f}}<extra></extra>",
        ))
    
    fig_trend.update_layout(
        title=dict(text="Average Rating Trend by Genre (Movies)", x=0.5, xanchor="center"),
        xaxis_title="Decade",
        yaxis_title="Average IMDb Rating",
        height=420,
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, ncol=4),
        margin=dict(l=60, r=20, t=80, b=50),
    )
    
    return (
        json.dumps(fig_bar.to_json(), ensure_ascii=False),
        json.dumps(fig_trend.to_json(), ensure_ascii=False),
    )


def plot_content_explosion(movies: pd.DataFrame) -> tuple[str, str]:
    """Returns (counts_chart_json, variance_chart_json) as strings."""
    counts = movies.groupby("decade").size().sort_index()
    
    fig_counts = go.Figure()
    fig_counts.add_trace(go.Bar(
        x=counts.index,
        y=counts.values,
        hovertemplate="Decade: %{x}<br>Number of Movies: %{y:,}<extra></extra>",
        marker_color="#8bd3ff",
    ))
    
    fig_counts.update_layout(
        title=dict(text="Content Explosion: Movies Released per Decade", x=0.5, xanchor="center"),
        xaxis_title="Decade",
        yaxis_title="Number of Movies",
        height=420,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=60, r=20, t=60, b=50),
    )
    
    var = movies.groupby("decade")["averageRating"].var().sort_index()
    
    fig_var = go.Figure()
    fig_var.add_trace(go.Scatter(
        x=var.index,
        y=var.values,
        mode="lines+markers",
        line=dict(width=3, color="#a3ffc8"),
        marker=dict(size=10),
        hovertemplate="Decade: %{x}<br>Rating Variance: %{y:.3f}<extra></extra>",
    ))
    
    fig_var.update_layout(
        title=dict(text="Rating Variance by Decade (More Volume → Wider Spread)", x=0.5, xanchor="center"),
        xaxis_title="Decade",
        yaxis_title="Rating Variance",
        height=400,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=60, r=20, t=60, b=50),
    )
    
    return (
        json.dumps(fig_counts.to_json(), ensure_ascii=False),
        json.dumps(fig_var.to_json(), ensure_ascii=False),
    )


@dataclass(frozen=True)
class FigureBlock:
    title: str
    caption: str
    plotly_json: str


def build_html(out_html: Path, blocks: Iterable[FigureBlock]) -> None:
    blocks_html = []
    for b in blocks:
        blocks_html.append(
            f"""
            <section class="card">
              <h3>{b.title}</h3>
              <div class="plot-container" id="plot-{len(blocks_html)}" data-plotly-json='{b.plotly_json}'></div>
              <figcaption>{b.caption}</figcaption>
            </section>
            """.strip()
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>The Golden Age Myth — IMDb Analysis</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    :root {{
      --bg: #0b1020;
      --card: rgba(255,255,255,0.06);
      --text: rgba(255,255,255,0.92);
      --muted: rgba(255,255,255,0.72);
      --line: rgba(255,255,255,0.12);
      --accent: #8bd3ff;
      --maxw: 980px;
      --radius: 16px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji","Segoe UI Emoji";
      background: radial-gradient(1200px 700px at 20% -10%, rgba(139, 211, 255, 0.22), transparent 55%),
                  radial-gradient(900px 600px at 110% 10%, rgba(163, 255, 200, 0.12), transparent 60%),
                  var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    header {{
      padding: 56px 20px 24px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(to bottom, rgba(255,255,255,0.06), transparent);
    }}
    .wrap {{ max-width: var(--maxw); margin: 0 auto; }}
    h1 {{
      font-size: 40px;
      line-height: 1.15;
      margin: 0 0 10px 0;
      letter-spacing: -0.02em;
    }}
    .subtitle {{
      color: var(--muted);
      max-width: 70ch;
      margin: 0;
      font-size: 16px;
    }}
    .pillrow {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 18px; }}
    .pill {{
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.04);
      padding: 8px 12px;
      border-radius: 999px;
      color: var(--muted);
      font-size: 13px;
    }}
    main {{ padding: 24px 20px 52px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 18px 18px 14px;
      margin: 14px 0;
      backdrop-filter: blur(8px);
    }}
    h2 {{
      font-size: 22px;
      margin: 0 0 10px;
      letter-spacing: -0.01em;
    }}
    h3 {{
      font-size: 18px;
      margin: 0 0 10px;
    }}
    p {{ margin: 10px 0; color: var(--muted); }}
    strong {{ color: var(--text); }}
    ul {{ margin: 10px 0 0 18px; color: var(--muted); }}
    a {{ color: var(--accent); }}
    figcaption {{
      margin-top: 10px;
      color: var(--muted);
      font-size: 14px;
    }}
    .plot-container {{
      width: 100%;
      margin: 10px 0;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: rgba(0,0,0,0.18);
      overflow: hidden;
    }}
    .callout {{
      border-left: 3px solid var(--accent);
      padding: 10px 12px;
      background: rgba(139, 211, 255, 0.08);
      border-radius: 12px;
      color: var(--muted);
    }}
    footer {{
      border-top: 1px solid var(--line);
      padding: 22px 20px 30px;
      color: var(--muted);
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 14px;
    }}
    @media (min-width: 920px) {{
      .grid {{ grid-template-columns: 1fr 1fr; }}
    }}
    .loading {{
      text-align: center;
      padding: 40px;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>The Golden Age Myth</h1>
      <p class="subtitle">
        Were movies and TV really "better back then"? This story uses IMDb ratings to show why the past often looks better:
        <strong>survivorship bias</strong>, changes in <strong>voting behavior</strong>, shifting <strong>genre mix</strong>, and the modern <strong>content explosion</strong>.
      </p>
      <div class="pillrow">
        <span class="pill">Dataset: IMDb titles + ratings</span>
        <span class="pill">Unit: titles grouped by decade</span>
        <span class="pill">Key idea: don't compare "best of past" to "all of today"</span>
        <span class="pill">📊 Interactive charts: zoom, pan, hover</span>
      </div>
    </div>
  </header>

  <main>
    <div class="wrap">
      <section class="card">
        <h2>The question</h2>
        <p>
          People often remember older movies/TV as higher quality. But memory is selective: weak titles fade away, while classics remain.
          This project tests whether the "golden age" is real — or a statistical illusion created by what survives and what gets rated.
        </p>
      </section>

      <section class="card">
        <h2>How to use these interactive charts</h2>
        <ul>
          <li><strong>Hover</strong> over data points to see exact values</li>
          <li><strong>Zoom</strong> by dragging to select an area, or use the toolbar</li>
          <li><strong>Pan</strong> by clicking and dragging</li>
          <li><strong>Toggle</strong> series on/off by clicking legend items</li>
          <li><strong>Reset</strong> view using the home icon in the toolbar</li>
          <li><strong>Download</strong> charts as PNG using the camera icon</li>
        </ul>
      </section>

      <div class="grid">
        {blocks_html[0]}
        {blocks_html[1]}
      </div>

      <section class="card">
        <h2>First impression: the past looks better</h2>
        <p class="callout">
          Early decades often appear to have higher "typical" ratings. But that's the trap: older decades are not a full record of everything that was made —
          they're heavily tilted toward what survived and what people still bother to rate.
        </p>
      </section>

      <section class="card">
        {blocks_html[2]}
      </section>

      <section class="card">
        <h2>The key reveal: survivorship bias</h2>
        <p>
          If we require more votes, we compare titles that were actually widely watched. When we do that, the "golden age advantage"
          shrinks dramatically — and often nearly disappears.
        </p>
      </section>

      <section class="card">
        {blocks_html[3]}
      </section>

      <section class="card">
        <h2>Voting volume changes the story</h2>
        <p>
          A decade can look better if many of its titles have few votes (small samples are noisy). Vote-weighting reduces that inflation,
          making decades more comparable.
        </p>
      </section>

      <section class="card">
        {blocks_html[4]}
      </section>

      <section class="card">
        <h2>Genre shifts: we're not comparing the same "menu" over time</h2>
        <p>
          Decades differ in what's popular (drama-heavy eras vs comedy-heavy eras, etc.). If genres have different typical ratings,
          then decade averages can shift even when underlying "quality" hasn't changed.
        </p>
      </section>

      <div class="grid">
        {blocks_html[5]}
        {blocks_html[6]}
      </div>

      <section class="card">
        <h2>The modern era: content explosion and higher variance</h2>
        <p>
          Streaming/OTT massively increases volume. More titles means more extremes: more great content and more forgettable content.
          This wider spread can feel like "quality dropped" when you're just averaging everything.
        </p>
      </section>

      <div class="grid">
        {blocks_html[7]}
        {blocks_html[8]}
      </div>

      <section class="card">
        <h2>Final conclusion</h2>
        <p>
          <strong>The "Golden Age Myth" is largely a statistical illusion.</strong>
          Older decades look better mainly because time filters out weak titles, voting behavior changes across eras,
          genre composition shifts, and modern platforms create an overwhelming volume of content.
        </p>
        <p class="callout">
          Each era produces both exceptional and mediocre titles. The difference is: <strong>history remembers the best</strong>, while modern audiences see everything.
        </p>
      </section>
    </div>
  </main>

  <footer>
    <div class="wrap">
      <p>
        Generated report for "The Golden Age Myth" (IMDb analysis). Charts are interactive — hover, zoom, and explore the data.
      </p>
    </div>
  </footer>

  <script>
    // Render all Plotly charts
    document.addEventListener('DOMContentLoaded', function() {{
      const containers = document.querySelectorAll('.plot-container');
      containers.forEach((container, idx) => {{
        const jsonStr = container.getAttribute('data-plotly-json');
        if (jsonStr) {{
          try {{
            const plotData = JSON.parse(jsonStr);
            Plotly.newPlot(container.id, plotData.data, plotData.layout, {{responsive: true, displayModeBar: true}});
          }} catch (e) {{
            container.innerHTML = '<div class="loading">Error loading chart. Please refresh the page.</div>';
            console.error('Plotly error:', e);
          }}
        }}
      }});
    }});
  </script>
</body>
</html>
"""

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    root = _repo_root()
    raw_path, reports_dir = _data_paths(root)
    
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw dataset: {raw_path}")

    print("Loading data...")
    raw = load_raw(raw_path)
    movies = movies_df(raw)
    tv = tv_df(raw)
    print(f"Loaded {len(movies):,} movies and {len(tv):,} TV titles")

    print("Generating interactive charts...")
    
    # Generate all plots
    p1_json = plot_boxplot_by_decade(movies, title="Movie Rating Distribution by Decade")
    p2_json = plot_boxplot_by_decade(tv, title="TV Rating Distribution by Decade (Series & Miniseries)")
    p3_json = plot_median_trend(movies, tv)
    p4_json = plot_survivorship_bias(movies)
    p5_json = plot_vote_weighted_trend(movies)
    p6_json, p7_json = plot_genre_distribution_and_trends(movies, top_n=8)
    p8_json, p9_json = plot_content_explosion(movies)

    blocks = [
        FigureBlock(
            title="Movies: rating distribution by decade",
            caption="Boxplots show the spread of IMDb ratings per decade (middle line ≈ typical rating). Hover to see exact values, zoom to explore specific decades.",
            plotly_json=p1_json,
        ),
        FigureBlock(
            title="TV: rating distribution by decade",
            caption="TV series/miniseries ratings by decade. (Episodes are excluded to avoid distorting the decade mix.)",
            plotly_json=p2_json,
        ),
        FigureBlock(
            title="Median ratings over time (Movies vs TV)",
            caption="A decade-by-decade view of the 'typical' title. Useful, but still vulnerable to survivorship and vote effects. Click legend items to toggle series.",
            plotly_json=p3_json,
        ),
        FigureBlock(
            title="Survivorship bias revealed (vote thresholds)",
            caption="As we restrict to widely voted titles, the 'golden age advantage' shrinks: we stop comparing 'best of the past' to 'all of today'. Scroll through the three panels to see the effect.",
            plotly_json=p4_json,
        ),
        FigureBlock(
            title="Raw vs vote-weighted ratings (movies)",
            caption="Vote-weighting reduces inflation from small-vote titles and makes decades more comparable. Toggle lines via the legend.",
            plotly_json=p5_json,
        ),
        FigureBlock(
            title="Genre mix by decade (movies)",
            caption="Decades don't produce the same mix of genres. A changing menu changes averages even if 'quality' stays similar. Hover to see counts per genre.",
            plotly_json=p6_json,
        ),
        FigureBlock(
            title="Average rating trend by genre (movies)",
            caption="Genres have different typical ratings. Shifts in what's popular can move decade averages. Toggle genres on/off to compare.",
            plotly_json=p7_json,
        ),
        FigureBlock(
            title="Content explosion: how many movies are released",
            caption="Modern decades have far more titles. This increases how often audiences encounter mediocre content.",
            plotly_json=p8_json,
        ),
        FigureBlock(
            title="Variance (spread) of ratings by decade",
            caption="More volume creates more extremes: more great content and more poor/forgettable content at the same time.",
            plotly_json=p9_json,
        ),
    ]

    out_html = reports_dir / "golden_age_myth.html"
    build_html(out_html, blocks)

    print(f"✅ Wrote interactive report: {out_html}")


if __name__ == "__main__":
    main()
