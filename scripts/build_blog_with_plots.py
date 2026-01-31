"""
Build blog.html with embedded interactive Plotly charts.

Reads the blog.html template and injects plots into appropriate sections.
Output: reports/blog_with_plots.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _plotly_snippet(fig, include_js: bool | str = False) -> str:
    """Generate Plotly HTML snippet with dark theme styling."""
    # Apply dark theme to match blog
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(31,31,31,0.5)",  # Match .box background
        plot_bgcolor="rgba(0,0,0,0.3)",
        font=dict(family="Arial, Helvetica, sans-serif", size=13, color="#f5f5f5"),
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


def generate_plots(movies: pd.DataFrame, tv: pd.DataFrame) -> dict[str, str]:
    """Generate all plots and return as HTML snippets."""
    MIN_TITLES = 50
    plots = {}

    # Plot 1: Movie ratings by decade (box plot)
    mc = movies["decade"].value_counts()
    keep_m = sorted(mc[mc >= MIN_TITLES].index.tolist())
    mplot = movies[movies["decade"].isin(keep_m)].copy()
    
    fig1 = px.box(
        mplot,
        x="decade",
        y="averageRating",
        title="<b>Movie Ratings by Decade</b><br><span style='font-size: 12px; color: #00e5ff;'>Distribution of ratings across 100 years</span>",
        color_discrete_sequence=["#ffd700"],
    )
    fig1.update_traces(marker=dict(size=2, opacity=0.3))
    fig1.update_layout(height=500)
    plots["ratings_box"] = _plotly_snippet(fig1, include_js='cdn')

    # Plot 2: Survivorship Bias (3-panel comparison)
    mv = movies.dropna(subset=["numVotes"]).copy()
    mv["numVotes"] = _to_numeric(mv["numVotes"])
    thresholds = [0, 1000, 10000]
    
    fig2 = make_subplots(
        rows=1, cols=3,
        shared_yaxes=True,
        subplot_titles=["All Movies", "Votes > 1k", "Votes > 10k"],
        horizontal_spacing=0.05
    )
    
    colors = ["#94a3b8", "#00e5ff", "#ffd700"]
    
    for i, t in enumerate(thresholds):
        f = mv[mv["numVotes"] >= t].copy()
        c = f["decade"].value_counts()
        keep = sorted(c[c >= MIN_TITLES].index.tolist())
        f = f[f["decade"].isin(keep)]
        
        fig2.add_trace(
            go.Box(
                x=f["decade"],
                y=f["averageRating"],
                name=f">{t} votes",
                marker_color=colors[i],
                boxpoints=False
            ),
            row=1, col=i+1
        )
    
    fig2.update_layout(
        title="<b>Survivorship Bias Effect</b><br><span style='font-size: 12px; color: #00e5ff;'>How popularity filters change the trend</span>",
        showlegend=False,
        height=500
    )
    plots["survivorship"] = _plotly_snippet(fig2)

    # Plot 3: Vote-weighted ratings
    mv2 = mv[mv["decade"].isin(keep_m)].copy()
    
    def weighted_mean(g):
        return np.average(g["averageRating"], weights=np.log1p(g["numVotes"]))
    
    summary = mv2.groupby("decade").apply(lambda x: pd.Series({
        "Raw": x["averageRating"].mean(),
        "Weighted": weighted_mean(x)
    }), include_groups=False).reset_index()
    
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=summary["decade"], y=summary["Raw"],
        mode="lines+markers", name="Raw Average",
        line=dict(color="#94a3b8", width=2)
    ))
    fig3.add_trace(go.Scatter(
        x=summary["decade"], y=summary["Weighted"],
        mode="lines+markers", name="Vote-Weighted",
        line=dict(color="#00e5ff", width=4)
    ))
    fig3.update_layout(
        title="<b>Raw vs. Vote-Weighted Ratings</b><br><span style='font-size: 12px; color: #00e5ff;'>Correcting for niche inflation</span>",
        hovermode="x unified",
        height=450
    )
    plots["weighted"] = _plotly_snippet(fig3)

    # Plot 4: Content volume over time
    counts = movies.groupby("decade").size().sort_index().reset_index(name="count")
    fig4 = px.bar(
        counts, x="decade", y="count",
        title="<b>Movies Released per Decade</b><br><span style='font-size: 12px; color: #00e5ff;'>The content explosion</span>",
        color_discrete_sequence=["#ffd700"]
    )
    fig4.update_layout(height=450)
    plots["volume"] = _plotly_snippet(fig4)

    # Plot 5: Rating variance
    var = movies.groupby("decade")["averageRating"].var().sort_index().reset_index(name="variance")
    fig5 = px.line(
        var, x="decade", y="variance", markers=True,
        title="<b>Rating Variance Over Time</b><br><span style='font-size: 12px; color: #00e5ff;'>More content = more variation</span>",
        color_discrete_sequence=["#00e5ff"]
    )
    fig5.update_layout(height=400)
    plots["variance"] = _plotly_snippet(fig5)

    return plots


def inject_plots_into_blog(blog_path: Path, plots: dict[str, str], output_path: Path) -> None:
    """Read blog.html and inject plots into appropriate sections."""
    html = blog_path.read_text(encoding="utf-8")
    
    # Add Plotly CDN to head
    plotly_cdn = '    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>\n'
    html = html.replace('</head>', f'{plotly_cdn}</head>')
    
    # Add plot container styling
    plot_style = """
        .plot-container {
            margin: 30px 0;
            padding: 20px;
            background: rgba(31, 31, 31, 0.5);
            border-radius: 10px;
            border: 1px solid rgba(255, 215, 0, 0.2);
        }
    """
    html = html.replace('</style>', f'{plot_style}    </style>')
    
    # Inject plots into sections
    # 1. After "What We Analyzed" section
    plot1_html = f'\n        <div class="plot-container">{plots["ratings_box"]}</div>'
    html = html.replace(
        '            <p>This was not just opinion — it was <span class="highlight">data-driven analysis</span>.</p>\n        </div>\n    </section>',
        f'            <p>This was not just opinion — it was <span class="highlight">data-driven analysis</span>.</p>\n        </div>{plot1_html}\n    </section>'
    )
    
    # 2. After "What the Data Showed" section
    plot2_html = f'\n        <div class="plot-container">{plots["survivorship"]}</div>'
    html = html.replace(
        '            <p>So the past looks better because only the <span class="highlight">survivors</span> remain.</p>\n        </div>\n    </section>',
        f'            <p>So the past looks better because only the <span class="highlight">survivors</span> remain.</p>\n        </div>{plot2_html}\n    </section>'
    )
    
    # 3. After "Genre Shift Over Time" section
    plot3_html = f'\n        <div class="plot-container">{plots["weighted"]}</div>'
    html = html.replace(
        '            <p>It\'s not "worse" — it\'s just <span class="highlight">different audience demand</span>.</p>\n        </div>\n    </section>',
        f'            <p>It\'s not "worse" — it\'s just <span class="highlight">different audience demand</span>.</p>\n        </div>{plot3_html}\n    </section>'
    )
    
    # 4. After "The OTT Explosion" section
    plot4_html = f'\n        <div class="plot-container">{plots["volume"]}</div>\n        <div class="plot-container">{plots["variance"]}</div>'
    html = html.replace(
        '            <p>Quality didn\'t fall — <span class="highlight">quantity increased</span>.</p>\n        </div>\n    </section>',
        f'            <p>Quality didn\'t fall — <span class="highlight">quantity increased</span>.</p>\n        </div>{plot4_html}\n    </section>'
    )
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build blog with embedded plots")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing processed data files",
    )
    parser.add_argument(
        "--blog-template",
        type=Path,
        default=Path("reports/blog.html"),
        help="Path to blog HTML template",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/blog_with_plots.html"),
        help="Output path for blog with plots",
    )
    args = parser.parse_args()

    # Load data
    movies = pd.read_csv(args.data_dir / "movies_features.csv")
    tv = pd.read_csv(args.data_dir / "tv_features.csv")

    print("Generating plots...")
    plots = generate_plots(movies, tv)

    print("Injecting plots into blog...")
    inject_plots_into_blog(args.blog_template, plots, args.output)

    print(f"✓ Created blog with plots: {args.output}")


if __name__ == "__main__":
    main()
