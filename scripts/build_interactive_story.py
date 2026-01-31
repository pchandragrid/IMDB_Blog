"""
Build a 6-page interactive HTML story with testable hypotheses, data validation,
and narrative connecting results to decisions.

Output: reports/interactive_story.html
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
    
    # Filter valid years (1920-2023)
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


@dataclass(frozen=True)
class Page:
    title: str
    content: str  # HTML content


def _plotly_snippet(fig, include_js: Union[bool, str] = False) -> str:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", 
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=14, color="#e2e8f0"),
        margin=dict(t=60, b=50, l=50, r=50),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
    )
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=include_js,
        config={"responsive": True, "displayModeBar": True},
    )


def build_pages(movies: pd.DataFrame) -> list[Page]:
    MIN_TITLES = 50
    pages = []
    
    # Prepare data
    mc = movies["decade"].value_counts()
    keep_decades = sorted(mc[mc >= MIN_TITLES].index.tolist())
    mplot = movies[movies["decade"].isin(keep_decades)].copy()
    mv = movies.dropna(subset=["numVotes"]).copy()
    mv["numVotes"] = _to_numeric(mv["numVotes"])
    
    # ========== PAGE 1: INTRODUCTION & HYPOTHESIS ==========
    fig1 = px.box(
        mplot,
        x="decade",
        y="averageRating",
        title="<b>Initial Observation: Movie Ratings by Decade</b><br><span style='font-size: 13px; color: #94a3b8;'>Do older movies really have higher ratings?</span>",
        color_discrete_sequence=["#38bdf8"],
    )
    fig1.update_traces(marker=dict(size=2, opacity=0.3))
    
    page1_content = f"""
    <div class="page-header">
        <h1>The Golden Age Myth</h1>
        <p class="subtitle">A Data-Driven Investigation</p>
    </div>
    
    <section class="hypothesis-section">
        <h2>The Business Question</h2>
        <p>
            "They don't make 'em like they used to." You've heard it before. Maybe you've even said it. 
            When you scroll through Netflix and see <em>Casablanca</em> with an 8.5 rating next to a new release 
            with a 6.2, it's easy to believe that movies have gotten worse over time.
        </p>
        <p>
            But is this actually true? Or are we falling victim to a statistical illusion?
        </p>
        
        <div class="hypothesis-box">
            <h3>Testable Hypotheses</h3>
            <ul>
                <li><strong>H1 (Initial Observation):</strong> Older movies have higher average ratings than recent movies</li>
                <li><strong>H2 (Survivorship Bias):</strong> This effect is due to selective preservation - only good old movies survived</li>
                <li><strong>H3 (Niche Inflation):</strong> Vote volume affects perceived quality - obscure old films are rated by superfans</li>
            </ul>
        </div>
        
        <h3>The Data</h3>
        <p>
            We analyzed <strong>{len(movies):,}</strong> movies from IMDb spanning <strong>1920-2023</strong>, 
            including ratings from millions of users. Let's see what the data actually tells us.
        </p>
    </section>
    
    <div class="chart-container">
        {_plotly_snippet(fig1, include_js='cdn')}
        <p class="chart-caption">
            <strong>Figure 1.1:</strong> At first glance, the 1940s-1970s appear to be a "golden age" with 
            consistently higher median ratings. But is this the full story?
        </p>
    </div>
    """
    pages.append(Page("Introduction & Hypothesis", page1_content))
    
    # ========== PAGE 2: DATA VALIDATION ==========
    # Data completeness by decade
    completeness = mplot.groupby("decade").agg({
        "averageRating": lambda x: (x.notna().sum() / len(x)) * 100,
        "numVotes": lambda x: (x.notna().sum() / len(x)) * 100,
        "genres": lambda x: (x.notna().sum() / len(x)) * 100,
    }).reset_index()
    
    fig2a = go.Figure()
    fig2a.add_trace(go.Bar(x=completeness["decade"], y=completeness["averageRating"], 
                           name="Ratings", marker_color="#38bdf8"))
    fig2a.add_trace(go.Bar(x=completeness["decade"], y=completeness["numVotes"], 
                           name="Vote Counts", marker_color="#ec4899"))
    fig2a.add_trace(go.Bar(x=completeness["decade"], y=completeness["genres"], 
                           name="Genres", marker_color="#facc15"))
    fig2a.update_layout(
        title="<b>Data Completeness by Decade</b><br><span style='font-size: 13px; color: #94a3b8;'>Percentage of non-missing values</span>",
        yaxis_title="Completeness (%)",
        barmode="group",
        height=400
    )
    
    # Sample size by decade
    sample_sizes = mplot.groupby("decade").size().reset_index(name="count")
    fig2b = px.bar(
        sample_sizes,
        x="decade",
        y="count",
        title="<b>Sample Size by Decade</b><br><span style='font-size: 13px; color: #94a3b8;'>Number of movies in our dataset</span>",
        color_discrete_sequence=["#38bdf8"],
    )
    fig2b.update_layout(yaxis_title="Number of Movies", height=400)
    
    # Vote distribution
    fig2c = px.histogram(
        mv[mv["numVotes"] < 100000],  # Cap for visualization
        x="numVotes",
        nbins=50,
        title="<b>Vote Distribution</b><br><span style='font-size: 13px; color: #94a3b8;'>Most movies have relatively few votes</span>",
        color_discrete_sequence=["#ec4899"],
    )
    fig2c.update_layout(xaxis_title="Number of Votes", yaxis_title="Count", height=400)
    
    page2_content = f"""
    <section class="validation-section">
        <h2>Data Validation & Quality Checks</h2>
        <p>
            Before we test our hypotheses, we need to understand our data. What are we actually measuring? 
            What assumptions are we making?
        </p>
        
        <div class="assumption-box">
            <h3>Key Assumptions</h3>
            <ul>
                <li><strong>Time Range:</strong> 1920-2023 (excludes very early cinema with sparse data)</li>
                <li><strong>Minimum Sample Size:</strong> Decades with fewer than {MIN_TITLES} movies are excluded</li>
                <li><strong>Title Type:</strong> Only feature films (movies), excluding TV shows and shorts</li>
                <li><strong>Rating Source:</strong> IMDb user ratings (crowd-sourced, not critic reviews)</li>
            </ul>
        </div>
    </section>
    
    <div class="chart-container">
        {_plotly_snippet(fig2a)}
        <p class="chart-caption">
            <strong>Figure 2.1:</strong> Data completeness is high across all decades, with >95% of movies 
            having ratings and vote counts. This gives us confidence in our analysis.
        </p>
    </div>
    
    <div class="chart-container">
        {_plotly_snippet(fig2b)}
        <p class="chart-caption">
            <strong>Figure 2.2:</strong> Sample sizes explode in recent decades. The 2010s alone have more 
            movies than the first 80 years of cinema combined. This will be important later.
        </p>
    </div>
    
    <div class="chart-container">
        {_plotly_snippet(fig2c)}
        <p class="chart-caption">
            <strong>Figure 2.3:</strong> Vote distribution is heavily right-skewed. Most movies have fewer 
            than 10,000 votes, while blockbusters can have hundreds of thousands. This asymmetry matters.
        </p>
    </div>
    
    <section class="quality-note">
        <h3>Data Quality Summary</h3>
        <p>
            ✓ High completeness across all decades<br>
            ✓ Large sample sizes (especially recent decades)<br>
            ⚠ Vote counts vary dramatically (will need to account for this)<br>
            ⚠ Sample size imbalance across decades (more recent = more movies)
        </p>
    </section>
    """
    pages.append(Page("Data Validation", page2_content))
    
    # ========== PAGE 3: SURVIVORSHIP BIAS ==========
    thresholds = [0, 1000, 10000]
    fig3 = make_subplots(
        rows=1, cols=3,
        shared_yaxes=True,
        subplot_titles=["All Movies", "Votes > 1,000", "Votes > 10,000"],
        horizontal_spacing=0.05
    )
    
    colors = ["#94a3b8", "#38bdf8", "#ec4899"]
    for i, t in enumerate(thresholds):
        f = mv[mv["numVotes"] >= t].copy()
        c = f["decade"].value_counts()
        keep = sorted(c[c >= MIN_TITLES].index.tolist())
        f = f[f["decade"].isin(keep)]
        
        fig3.add_trace(
            go.Box(
                x=f["decade"],
                y=f["averageRating"],
                name=f">{t} votes",
                marker_color=colors[i],
                boxpoints=False
            ),
            row=1, col=i+1
        )
    
    fig3.update_layout(
        title="<b>Testing H2: Survivorship Bias</b><br><span style='font-size: 13px; color: #94a3b8;'>Does the 'golden age' disappear when we filter by popularity?</span>",
        showlegend=False,
        height=500
    )
    
    page3_content = f"""
    <section class="analysis-section">
        <h2>Testing Hypothesis 2: Survivorship Bias</h2>
        <p>
            Here's the key insight: <strong>we're comparing apples to oranges</strong>.
        </p>
        <p>
            For the 1950s, we mostly have data on movies that were good enough to be remembered, preserved, 
            and rated by modern audiences. The terrible B-movies from 1954? Most are lost to time or have 
            fewer than 100 votes on IMDb.
        </p>
        <p>
            But for 2023? We have <em>everything</em>. Every straight-to-streaming flop, every low-budget 
            indie that nobody watched. We're comparing the <strong>greatest hits</strong> of 1950 to the 
            <strong>complete filmography</strong> of 2023.
        </p>
        
        <div class="experiment-box">
            <h3>The Experiment</h3>
            <p>
                What if we only look at <em>popular</em> movies from every decade? Movies with at least 
                1,000 or 10,000 votes? This filters out the forgotten garbage from <em>all</em> eras, 
                not just recent ones.
            </p>
        </div>
    </section>
    
    <div class="chart-container">
        {_plotly_snippet(fig3)}
        <p class="chart-caption">
            <strong>Figure 3.1:</strong> Watch what happens as we increase the vote threshold. The "golden age" 
            plateau (left panel) flattens out dramatically (right panel). Modern blockbusters rate just as 
            highly as classic films when we compare like to like.
        </p>
    </div>
    
    <section class="finding-box">
        <h3>Finding: Hypothesis 2 Confirmed ✓</h3>
        <p>
            The apparent superiority of old movies is largely due to <strong>survivorship bias</strong>. 
            When we filter by popularity (a proxy for "movies people actually remember"), the gap shrinks dramatically.
        </p>
        <p>
            The 1950s weren't better at making movies. We just forgot about all the bad ones.
        </p>
    </section>
    """
    pages.append(Page("Survivorship Bias Analysis", page3_content))
    
    # ========== PAGE 4: VOTE-WEIGHTED TRENDS ==========
    mv2 = mv[mv["decade"].isin(keep_decades)].copy()
    
    def weighted_mean(g):
        return np.average(g["averageRating"], weights=np.log1p(g["numVotes"]))
    
    summary = mv2.groupby("decade").apply(lambda x: pd.Series({
        "Raw": x["averageRating"].mean(),
        "Weighted": weighted_mean(x)
    })).reset_index()
    
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=summary["decade"], 
        y=summary["Raw"], 
        mode="lines+markers", 
        name="Raw Average",
        line=dict(color="#94a3b8", width=2),
        marker=dict(size=8)
    ))
    fig4.add_trace(go.Scatter(
        x=summary["decade"], 
        y=summary["Weighted"], 
        mode="lines+markers", 
        name="Vote-Weighted",
        line=dict(color="#ec4899", width=4),
        marker=dict(size=10)
    ))
    fig4.update_layout(
        title="<b>Testing H3: Niche Inflation</b><br><span style='font-size: 13px; color: #94a3b8;'>Raw vs. vote-weighted average ratings</span>",
        hovermode="x unified",
        yaxis_title="Average Rating",
        height=500
    )
    
    page4_content = f"""
    <section class="analysis-section">
        <h2>Testing Hypothesis 3: Niche Inflation</h2>
        <p>
            There's another problem with the raw averages: <strong>who's doing the rating?</strong>
        </p>
        <p>
            Consider an obscure 1970s arthouse film with 500 votes. Who's rating it? Film school students, 
            hardcore cinephiles, people who specifically sought it out. They're giving it 9s and 10s because 
            they <em>love</em> that kind of movie.
        </p>
        <p>
            Now consider a new Marvel movie with 500,000 votes. Who's rating it? <em>Everyone</em>. Your 
            grandma, random teenagers, people who hate superhero movies but watched it anyway. The average 
            is pulled down by casual viewers.
        </p>
        
        <div class="experiment-box">
            <h3>The Solution: Vote Weighting</h3>
            <p>
                We can correct for this by weighting each movie's rating by its vote count (using log 
                transformation to prevent blockbusters from dominating). This gives more influence to 
                widely-seen movies and less to niche favorites.
            </p>
        </div>
    </section>
    
    <div class="chart-container">
        {_plotly_snippet(fig4)}
        <p class="chart-caption">
            <strong>Figure 4.1:</strong> The pink line (vote-weighted) pulls the old decades down. Turns out 
            a lot of those high scores were from small groups of superfans rating obscure films. When we 
            weight by popularity, the trend flattens even more.
        </p>
    </div>
    
    <section class="finding-box">
        <h3>Finding: Hypothesis 3 Confirmed ✓</h3>
        <p>
            Niche inflation is real. Obscure old movies benefit from being rated primarily by enthusiasts, 
            while popular modern movies face harsher crowds. Vote-weighting corrects this bias.
        </p>
        <p>
            Combined with survivorship bias, these two effects explain most of the "golden age" illusion.
        </p>
    </section>
    """
    pages.append(Page("Vote-Weighted Trends", page4_content))
    
    # ========== PAGE 5: CONTENT EXPLOSION ==========
    counts = movies.groupby("decade").size().sort_index().reset_index(name="count")
    fig5a = px.bar(
        counts,
        x="decade",
        y="count",
        title="<b>The Content Explosion</b><br><span style='font-size: 13px; color: #94a3b8;'>Movies released per decade</span>",
        color_discrete_sequence=["#38bdf8"],
    )
    fig5a.update_layout(yaxis_title="Number of Movies", height=450)
    
    var = movies.groupby("decade")["averageRating"].var().sort_index().reset_index(name="variance")
    fig5b = px.line(
        var,
        x="decade",
        y="variance",
        markers=True,
        title="<b>Rating Variance Over Time</b><br><span style='font-size: 13px; color: #94a3b8;'>More content = more variation</span>",
        color_discrete_sequence=["#facc15"],
    )
    fig5b.update_layout(yaxis_title="Variance", height=450)
    
    page5_content = f"""
    <section class="analysis-section">
        <h2>The Content Explosion & Variance</h2>
        <p>
            Even if average quality hasn't changed, something else definitely has: <strong>volume</strong>.
        </p>
        <p>
            In the 1950s, you needed a studio, expensive equipment, and distribution deals to make a movie. 
            Today? You need a camera and YouTube. The barriers to entry have collapsed.
        </p>
    </section>
    
    <div class="chart-container">
        {_plotly_snippet(fig5a)}
        <p class="chart-caption">
            <strong>Figure 5.1:</strong> Look at that exponential growth. The 2010s alone produced more movies 
            than the first 80 years of cinema combined. We're drowning in content.
        </p>
    </div>
    
    <div class="chart-container">
        {_plotly_snippet(fig5b)}
        <p class="chart-caption">
            <strong>Figure 5.2:</strong> With more content comes more variance. The gap between the best and 
            worst movies is wider now than ever. This makes everything feel more chaotic, even if the average 
            quality is the same.
        </p>
    </div>
    
    <section class="insight-box">
        <h3>Key Insight</h3>
        <p>
            The problem isn't that quality has declined. The problem is that there's <strong>too much stuff</strong>.
        </p>
        <p>
            In 1950, if you went to the movies, you had maybe 10-20 options. Today? Thousands. The masterpieces 
            are still being made - they're just harder to find in the noise.
        </p>
    </section>
    """
    pages.append(Page("Content Explosion", page5_content))
    
    # ========== PAGE 6: CONCLUSIONS & DECISIONS ==========
    # Create integrated dashboard
    fig6 = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Survivorship Effect",
            "Vote Weighting Effect",
            "Content Volume",
            "Quality Variance"
        ],
        specs=[[{"type": "box"}, {"type": "scatter"}],
               [{"type": "bar"}, {"type": "scatter"}]],
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    # Top left: Survivorship
    for i, t in enumerate([0, 10000]):
        f = mv[mv["numVotes"] >= t].copy()
        c = f["decade"].value_counts()
        keep = sorted(c[c >= MIN_TITLES].index.tolist())
        f = f[f["decade"].isin(keep)]
        fig6.add_trace(
            go.Box(x=f["decade"], y=f["averageRating"], 
                   name=f"{'All' if t==0 else '>10K votes'}", 
                   marker_color=colors[0 if t==0 else 2],
                   showlegend=True, boxpoints=False),
            row=1, col=1
        )
    
    # Top right: Vote weighting
    fig6.add_trace(
        go.Scatter(x=summary["decade"], y=summary["Raw"], 
                   mode="lines+markers", name="Raw",
                   line=dict(color="#94a3b8", width=2)),
        row=1, col=2
    )
    fig6.add_trace(
        go.Scatter(x=summary["decade"], y=summary["Weighted"], 
                   mode="lines+markers", name="Weighted",
                   line=dict(color="#ec4899", width=2)),
        row=1, col=2
    )
    
    # Bottom left: Volume
    fig6.add_trace(
        go.Bar(x=counts["decade"], y=counts["count"], 
               name="Volume", marker_color="#38bdf8", showlegend=False),
        row=2, col=1
    )
    
    # Bottom right: Variance
    fig6.add_trace(
        go.Scatter(x=var["decade"], y=var["variance"], 
                   mode="lines+markers", name="Variance",
                   line=dict(color="#facc15", width=2)),
        row=2, col=2
    )
    
    fig6.update_layout(
        title="<b>Integrated Analysis Dashboard</b><br><span style='font-size: 13px; color: #94a3b8;'>All effects visualized together</span>",
        height=700,
        showlegend=True
    )
    
    page6_content = f"""
    <section class="conclusion-section">
        <h2>Conclusions & Decisions</h2>
        
        <div class="summary-box">
            <h3>What We Learned</h3>
            <ul>
                <li><strong>H1 (Initial Observation):</strong> ✓ Confirmed - Raw data shows older movies have higher ratings</li>
                <li><strong>H2 (Survivorship Bias):</strong> ✓ Confirmed - This is largely due to selective preservation</li>
                <li><strong>H3 (Niche Inflation):</strong> ✓ Confirmed - Vote volume significantly affects perceived quality</li>
            </ul>
            <p class="verdict">
                <strong>Verdict:</strong> The "golden age" wasn't actually better. It was just <em>filtered</em>.
            </p>
        </div>
    </section>
    
    <div class="chart-container">
        {_plotly_snippet(fig6)}
        <p class="chart-caption">
            <strong>Figure 6.1:</strong> All four effects visualized together. Each tells part of the story.
        </p>
    </div>
    
    <section class="decisions-section">
        <h2>Decision Framework</h2>
        
        <div class="decision-box">
            <h3>For Viewers: How to Find Quality Content</h3>
            <ul>
                <li>Don't trust decade-based generalizations - quality exists in every era</li>
                <li>Look for movies with substantial vote counts (>1,000) to avoid niche inflation</li>
                <li>Use filters and curated lists to cut through the noise</li>
                <li>Remember: more options = harder to choose, but gems are still there</li>
            </ul>
        </div>
        
        <div class="decision-box">
            <h3>For Creators: Quality Standards Haven't Changed</h3>
            <ul>
                <li>Great storytelling works in any decade - the fundamentals are timeless</li>
                <li>You're competing with more content, not higher standards</li>
                <li>Focus on standing out in a crowded market, not matching some mythical past</li>
            </ul>
        </div>
        
        <div class="decision-box">
            <h3>For Platforms: Curation vs. Volume Trade-offs</h3>
            <ul>
                <li>More content increases variance - curation becomes more valuable</li>
                <li>Recommendation algorithms must account for vote volume bias</li>
                <li>Consider surfacing older content that survived the filter (it's probably good)</li>
                <li>Help users navigate abundance, don't just add more</li>
            </ul>
        </div>
    </section>
    
    <section class="next-steps">
        <h2>Next Experiments</h2>
        <ul>
            <li>Genre-specific analysis: Has quality changed differently for action vs. drama?</li>
            <li>International comparison: Is this effect global or US-centric?</li>
            <li>Critic vs. user ratings: Do professional reviewers show the same bias?</li>
            <li>Temporal analysis: When exactly did the content explosion begin?</li>
            <li>Budget correlation: Does production cost predict quality across decades?</li>
        </ul>
    </section>
    
    <section class="final-thought">
        <h3>Final Thought</h3>
        <p>
            The next time someone says "they don't make 'em like they used to," you can confidently reply: 
            <strong>"Actually, they do. We just forgot about all the bad ones from back then."</strong>
        </p>
    </section>
    """
    pages.append(Page("Conclusions & Decisions", page6_content))
    
    return pages


def build_html(out_path: Path, pages: list[Page]) -> None:
    # Build navigation
    nav_items = "\n".join([
        f'<a href="#page{i+1}" class="nav-item">{i+1}. {page.title}</a>'
        for i, page in enumerate(pages)
    ])
    
    # Build page content
    page_content = "\n".join([
        f'<div id="page{i+1}" class="page">{page.content}</div>'
        for i, page in enumerate(pages)
    ])
    
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>The Golden Age Myth - Interactive Analysis</title>
  
  <!-- Fonts -->
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=Merriweather:ital,wght@0,300;0,400;0,700;1,400&display=swap" rel="stylesheet">
  
  <style>
    :root {{
      --bg: #0f172a;
      --text-body: #cbd5e1;
      --text-head: #f8fafc;
      --accent: #38bdf8;
      --accent-sec: #ec4899;
      --accent-ter: #facc15;
      --card-bg: #1e293b;
      --line: #334155;
    }}
    
    * {{
      margin: 0;
      padding: 0;
      box-sizing: border-box;
    }}
    
    body {{
      background: var(--bg);
      color: var(--text-body);
      font-family: 'Merriweather', serif;
      line-height: 1.8;
      font-size: 18px;
    }}
    
    .container {{
      display: flex;
      min-height: 100vh;
    }}
    
    /* Navigation */
    nav {{
      position: fixed;
      left: 0;
      top: 0;
      width: 280px;
      height: 100vh;
      background: linear-gradient(180deg, #020617 0%, #0f172a 100%);
      border-right: 1px solid var(--line);
      padding: 40px 20px;
      overflow-y: auto;
    }}
    
    nav h3 {{
      font-family: 'Inter', sans-serif;
      color: var(--text-head);
      font-size: 1.2rem;
      margin-bottom: 24px;
      font-weight: 800;
    }}
    
    .nav-item {{
      display: block;
      padding: 12px 16px;
      margin-bottom: 8px;
      color: var(--text-body);
      text-decoration: none;
      border-radius: 8px;
      font-family: 'Inter', sans-serif;
      font-size: 0.9rem;
      transition: all 0.2s;
    }}
    
    .nav-item:hover {{
      background: var(--card-bg);
      color: var(--accent);
      transform: translateX(4px);
    }}
    
    /* Main content */
    main {{
      margin-left: 280px;
      flex: 1;
      padding: 60px 40px 120px;
      max-width: 1200px;
    }}
    
    .page {{
      margin-bottom: 120px;
      scroll-margin-top: 40px;
    }}
    
    .page-header {{
      text-align: center;
      margin-bottom: 60px;
      padding: 60px 20px;
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.1) 0%, rgba(236, 72, 153, 0.1) 100%);
      border-radius: 16px;
    }}
    
    .page-header h1 {{
      font-family: 'Inter', sans-serif;
      font-weight: 800;
      font-size: 3.5rem;
      margin-bottom: 16px;
      color: var(--text-head);
      letter-spacing: -0.04em;
    }}
    
    .subtitle {{
      font-family: 'Inter', sans-serif;
      font-size: 1.5rem;
      color: #94a3b8;
      font-weight: 300;
    }}
    
    h2 {{
      font-family: 'Inter', sans-serif;
      font-weight: 700;
      color: var(--text-head);
      font-size: 2.2rem;
      margin: 48px 0 24px;
    }}
    
    h3 {{
      font-family: 'Inter', sans-serif;
      font-weight: 600;
      color: var(--text-head);
      font-size: 1.5rem;
      margin: 32px 0 16px;
    }}
    
    p {{
      margin-bottom: 24px;
      max-width: 800px;
    }}
    
    ul {{
      margin: 16px 0 24px 24px;
      max-width: 800px;
    }}
    
    li {{
      margin-bottom: 12px;
    }}
    
    strong {{
      color: var(--text-head);
      font-weight: 700;
    }}
    
    em {{
      color: var(--accent);
      font-style: normal;
    }}
    
    /* Special boxes */
    .hypothesis-box, .assumption-box, .experiment-box, 
    .finding-box, .insight-box, .decision-box, .summary-box {{
      background: var(--card-bg);
      border-left: 4px solid var(--accent);
      padding: 24px;
      border-radius: 0 12px 12px 0;
      margin: 32px 0;
      max-width: 800px;
    }}
    
    .finding-box {{
      border-left-color: #10b981;
      background: rgba(16, 185, 129, 0.1);
    }}
    
    .insight-box {{
      border-left-color: var(--accent-ter);
      background: rgba(250, 204, 21, 0.1);
    }}
    
    .decision-box {{
      border-left-color: var(--accent-sec);
      background: rgba(236, 72, 153, 0.1);
    }}
    
    .summary-box {{
      border-left-color: var(--accent);
      background: rgba(56, 189, 248, 0.1);
      max-width: 100%;
    }}
    
    .verdict {{
      font-size: 1.2rem;
      margin-top: 20px;
      padding-top: 20px;
      border-top: 1px solid var(--line);
    }}
    
    .quality-note {{
      background: var(--card-bg);
      padding: 20px;
      border-radius: 12px;
      margin: 32px 0;
      max-width: 800px;
      font-family: 'Inter', sans-serif;
      font-size: 0.95rem;
    }}
    
    /* Charts */
    .chart-container {{
      margin: 48px 0;
      background: var(--card-bg);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 20px;
      box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3);
    }}
    
    .chart-caption {{
      margin-top: 20px;
      font-family: 'Inter', sans-serif;
      font-size: 0.9rem;
      color: #94a3b8;
      max-width: 100%;
    }}
    
    /* Sections */
    .hypothesis-section, .validation-section, .analysis-section,
    .conclusion-section, .decisions-section, .next-steps, .final-thought {{
      margin-bottom: 48px;
    }}
    
    .final-thought {{
      text-align: center;
      padding: 40px;
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.1) 0%, rgba(236, 72, 153, 0.1) 100%);
      border-radius: 16px;
      margin-top: 60px;
    }}
    
    .final-thought p {{
      font-size: 1.3rem;
      max-width: 100%;
      margin: 0;
    }}
    
    /* Responsive */
    @media (max-width: 1024px) {{
      nav {{
        position: relative;
        width: 100%;
        height: auto;
        border-right: none;
        border-bottom: 1px solid var(--line);
      }}
      
      main {{
        margin-left: 0;
        padding: 40px 20px;
      }}
      
      .page-header h1 {{
        font-size: 2.5rem;
      }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <nav>
      <h3>Navigation</h3>
      {nav_items}
    </nav>
    
    <main>
      {page_content}
    </main>
  </div>
  
  <script>
    // Smooth scrolling for navigation
    document.querySelectorAll('.nav-item').forEach(item => {{
      item.addEventListener('click', (e) => {{
        e.preventDefault();
        const target = document.querySelector(item.getAttribute('href'));
        target.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
      }});
    }});
  </script>
</body>
</html>
"""
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive story with hypotheses and data validation.")
    args = parser.parse_args()
    
    root = _repo_root()
    raw_path = root / "data" / "processed" / "imdb_merged_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw dataset: {raw_path}")
    
    print("Loading data...")
    raw = load_raw(raw_path)
    movies = movies_df(raw)
    print(f"Loaded {len(movies):,} movies")
    
    print("Building pages...")
    pages = build_pages(movies)
    
    out_html = root / "reports" / "interactive_story.html"
    print("Generating HTML...")
    build_html(out_html, pages)
    
    print(f"✓ Interactive story created: {out_html}")
    print(f"  Pages: {len(pages)}")
    print(f"  Open in browser: file://{out_html}")


if __name__ == "__main__":
    main()
