# -*- coding: utf-8 -*-
"""
Daily 3x3 PDF dashboards + global PDFs (vector)
- Colors: PPO=red, SAC=green, DDPG=blue
- Markers: PPO='*', SAC='s', DDPG='^'
- Episode compaction for readability
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ---------------- Paths ----------------
BASE_DIR  = r"C:\Users\User\Desktop\Quantum\results"
CHART_DIR = r"C:\Users\User\Desktop\Quantum\charts"
os.makedirs(CHART_DIR, exist_ok=True)

FILES = [
    ("PPO",  os.path.join(BASE_DIR, "ppo_results.csv")),
    ("SAC",  os.path.join(BASE_DIR, "sac_results.csv")),
    ("DDPG", os.path.join(BASE_DIR, "ddpg_results.csv")),
]

COLORS  = {"PPO": "red", "SAC": "green", "DDPG": "blue"}
MARKERS = {"PPO": "*", "SAC": "s", "DDPG": "^"}

# metrics we try to plot (skip if missing)
METRICS = ["reward", "energy_j", "cpu_util_pct"]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.6,
    "savefig.format": "pdf",
    "font.size": 11,
})

# -------------- IO & prep --------------
def _prep_df(agent_name: str, path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["agent_name"] = agent_name
    if "episode" in df.columns:
        df["episode"] = pd.to_numeric(df["episode"], errors="coerce")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for m in METRICS:
        if m in df.columns:
            df[m] = pd.to_numeric(df[m], errors="coerce")
    return df

def load_all() -> pd.DataFrame:
    dfs = []
    for agent, path in FILES:
        if os.path.exists(path):
            dfs.append(_prep_df(agent, path))
        else:
            print(f"Missing file: {path}")
    if not dfs:
        raise SystemExit("No CSV files found.")
    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["episode"])
    df["agent_name"] = pd.Categorical(df["agent_name"], categories=["PPO","SAC","DDPG"], ordered=True)
    return df.reset_index(drop=True)

# -------------- helpers --------------
def compact_series_by_episode(df, y, bins=300):
    """
    Compact a (episode, y) series by integer binning to at most ~bins points.
    Returns ep_mean, y_mean for plotting thin lines (no shading).
    """
    if df.empty or y not in df.columns:
        return None, None
    d = df[["episode", y]].dropna()
    if d.empty:
        return None, None
    ep = d["episode"]
    # compute bin width so we get <= bins bins
    width = max(1, int(np.ceil((ep.max() - ep.min() + 1) / max(1, bins))))
    ep_bin = ((ep - ep.min()) // width).astype(int)
    agg = d.groupby(ep_bin, as_index=False).agg(
        ep=("episode", "mean"),
        y=("{}".format(y), "mean"),
    ).sort_values("ep")
    return agg["ep"].to_numpy(), agg["y"].to_numpy()

def line_by_agent(ax, df, xcol, ycol, xlabel, ylabel, title, bins=300):
    if ycol not in df.columns:
        ax.text(0.5, 0.5, f"No '{ycol}'", ha="center", va="center")
        ax.set_axis_off()
        return
    drawn = False
    for a, sub in df.groupby("agent_name", sort=False):
        sub = sub.dropna(subset=[xcol, ycol]).sort_values(xcol)
        if sub.empty:
            continue
        # compact by episode for clarity
        ep, val = compact_series_by_episode(sub.rename(columns={xcol: "episode"}), ycol, bins=bins)
        if ep is None:
            continue
        ax.plot(ep, val, color=COLORS[a], marker=MARKERS[a], markersize=3,
                markevery=max(1, len(ep)//20), linewidth=1.8, label=a)
        drawn = True
    if not drawn:
        ax.text(0.5, 0.5, f"No valid '{ycol}' data", ha="center", va="center")
        ax.set_axis_off()
        return
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, pad=8)
    ax.grid(True, linewidth=0.6, alpha=0.4); ax.legend(frameon=False)

def hexbin_density(ax, df, xcol, ycol, title, gridsize=50):
    if (xcol not in df.columns) or (ycol not in df.columns):
        ax.text(0.5, 0.5, f"No '{xcol}'/'{ycol}'", ha="center", va="center")
        ax.set_axis_off()
        return
    d = df[[xcol, ycol]].dropna()
    if d.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center"); ax.set_axis_off(); return
    hb = ax.hexbin(d[xcol], d[ycol], gridsize=gridsize, cmap="viridis", mincnt=1)
    ax.set_xlabel(xcol); ax.set_ylabel(ycol); ax.set_title(title, pad=8)
    cbar = plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("density")

def workload_box(ax, df, metric, title):
    """Box plot per workload, colored by agent (clearer than violin for review)."""
    if ("workload_pattern" not in df.columns) or (metric not in df.columns):
        ax.text(0.5, 0.5, "No workload/metric", ha="center", va="center"); ax.set_axis_off(); return
    d = df[["workload_pattern","agent_name",metric]].dropna()
    if d.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center"); ax.set_axis_off(); return
    # Simple manual boxplots grouped by workload; agents as separate boxes side-by-side.
    workloads = list(dict.fromkeys(d["workload_pattern"]))
    positions = np.arange(len(workloads))
    width = 0.2
    for i, agent in enumerate(["PPO","SAC","DDPG"]):
        sub = d[d["agent_name"] == agent]
        data = [sub[sub["workload_pattern"] == w][metric].dropna().to_numpy() for w in workloads]
        pos = positions + (i-1)*width
        bp = ax.boxplot(data, positions=pos, widths=width*0.9, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[agent]); patch.set_alpha(0.4)
        for med in bp["medians"]:
            med.set_color(COLORS[agent]); med.set_linewidth(1.8)
    ax.set_xticks(positions); ax.set_xticklabels(workloads, rotation=30, ha="right")
    ax.set_title(title, pad=8); ax.set_xlabel("workload_pattern"); ax.set_ylabel(metric)
    # Legend
    handles = [plt.Line2D([0],[0], color=COLORS[a], marker=MARKERS[a], linestyle="-", label=a) for a in ["PPO","SAC","DDPG"]]
    ax.legend(handles=handles, frameon=False)
    ax.grid(True, linewidth=0.5, alpha=0.3)

def correlation_heatmap(ax, df, cols, title):
    use = [c for c in cols if c in df.columns]
    if len(use) < 2:
        ax.text(0.5, 0.5, "Not enough numeric columns", ha="center", va="center"); ax.set_axis_off(); return
    d = df[use].dropna()
    if d.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center"); ax.set_axis_off(); return
    corr = d.corr()
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(use))); ax.set_xticklabels(use, rotation=45, ha="right")
    ax.set_yticks(range(len(use))); ax.set_yticklabels(use)
    ax.set_title(title, pad=8)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iat[i,j]:.2f}", ha="center", va="center", fontsize=8, color="black")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("corr")

def trend_by_phase(ax, df, metric, title):
    """Split episode into 5 equal phases for the day and plot phase-averaged lines by agent."""
    if metric not in df.columns:
        ax.text(0.5, 0.5, "No metric", ha="center", va="center"); ax.set_axis_off(); return
    d = df[["episode","agent_name",metric]].dropna()
    if d.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center"); ax.set_axis_off(); return
    # 5 equal phases by episode range in this day
    q = np.linspace(0, 1, 6)
    edges = np.quantile(d["episode"], q)
    edges[0] -= 1e-9; edges[-1] += 1e-9
    d["phase_bin"] = pd.cut(d["episode"], bins=edges, labels=["Early","Mid","Extended","Pre-Final","Final"])
    for a, sub in d.groupby("agent_name", sort=False):
        g = sub.groupby("phase_bin")[metric].mean()
        ax.plot(g.index.astype(str), g.values, color=COLORS[a], marker=MARKERS[a], linewidth=1.8, label=a)
    ax.set_title(title, pad=8); ax.set_xlabel("Phase"); ax.set_ylabel(metric)
    ax.grid(True, linewidth=0.6, alpha=0.4); ax.legend(frameon=False)

def pair_scatter(ax, df, xcol, ycol, title):
    """Agent colored scatter with legend and light regression lines."""
    if (xcol not in df.columns) or (ycol not in df.columns):
        ax.text(0.5, 0.5, "Missing columns", ha="center", va="center"); ax.set_axis_off(); return
    d = df[["agent_name", xcol, ycol]].dropna()
    if d.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center"); ax.set_axis_off(); return
    for a, sub in d.groupby("agent_name", sort=False):
        # downsample heavy scatters
        if len(sub) > 2000:
            sub = sub.sample(2000, random_state=0)
        ax.scatter(sub[xcol], sub[ycol], s=8, alpha=0.5, color=COLORS[a], marker=MARKERS[a], label=a)
        # thin regression line
        try:
            coeff = np.polyfit(sub[xcol], sub[ycol], 1)
            xs = np.linspace(sub[xcol].min(), sub[xcol].max(), 100)
            ax.plot(xs, coeff[0]*xs+coeff[1], color=COLORS[a], linewidth=1.2)
        except Exception:
            pass
    ax.set_xlabel(xcol); ax.set_ylabel(ycol); ax.set_title(title, pad=8)
    ax.legend(frameon=False); ax.grid(True, linewidth=0.5, alpha=0.3)

# -------------- Global quick PDFs --------------
def make_global_pdfs(df):
    # Reward
    fig, ax = plt.subplots(figsize=(10,5))
    line_by_agent(ax, df, "episode", "reward", "Episode", "Reward", "Reward Over Episodes", bins=600)
    fig.tight_layout(); fig.savefig(os.path.join(CHART_DIR, "reward_global.pdf")); plt.close(fig)
    # Energy
    fig, ax = plt.subplots(figsize=(10,5))
    line_by_agent(ax, df, "episode", "energy_j", "Episode", "Energy (J)", "Energy Over Episodes", bins=600)
    fig.tight_layout(); fig.savefig(os.path.join(CHART_DIR, "energy_global.pdf")); plt.close(fig)
    # CPU
    fig, ax = plt.subplots(figsize=(10,5))
    line_by_agent(ax, df, "episode", "cpu_util_pct", "Episode", "CPU (%)", "CPU Over Episodes", bins=600)
    fig.tight_layout(); fig.savefig(os.path.join(CHART_DIR, "cpu_global.pdf")); plt.close(fig)
    # Correlation (all)
    fig, ax = plt.subplots(figsize=(7,6))
    correlation_heatmap(ax, df, METRICS, "Correlation (All Data)")
    fig.tight_layout(); fig.savefig(os.path.join(CHART_DIR, "correlation_global.pdf")); plt.close(fig)

# -------------- Daily 3×3 dashboard per day --------------
def make_daily_dashboards(df):
    if "date" not in df.columns or df["date"].dropna().empty:
        print(" No usable 'date' column; skipping daily dashboards.")
        return
    df["date_only"] = df["date"].dt.date
    days = sorted(df["date_only"].dropna().unique())
    if not days:
        print(" No valid dates; skipping daily dashboards.")
        return

    for day in days:
        d = df[df["date_only"] == day].copy()
        pdf_path = os.path.join(CHART_DIR, f"day_{day}.pdf")
        with PdfPages(pdf_path) as pdf:
            # one page, 3x3
            fig, axes = plt.subplots(3, 3, figsize=(18, 12))
            # Row 1: compacted lines
            line_by_agent(axes[0,0], d.rename(columns={"episode":"episode"}), "episode", "reward",
                          "Episode", "Reward", f"Reward – {day}", bins=250)
            line_by_agent(axes[0,1], d.rename(columns={"episode":"episode"}), "episode", "energy_j",
                          "Episode", "Energy (J)", f"Energy – {day}", bins=250)
            line_by_agent(axes[0,2], d.rename(columns={"episode":"episode"}), "episode", "cpu_util_pct",
                          "Episode", "CPU (%)", f"CPU – {day}", bins=250)

            # Row 2: density + workload distribution
            hexbin_density(axes[1,0], d, "episode", "reward", f"Reward Density – {day}", gridsize=45)
            hexbin_density(axes[1,1], d, "episode", "energy_j", f"Energy Density – {day}", gridsize=45)
            workload_box(axes[1,2], d, "energy_j", f"Energy by Workload – {day}")

            # Row 3: correlation + pair + phase trend
            correlation_heatmap(axes[2,0], d, METRICS, f"Correlation – {day}")
            pair_scatter(axes[2,1], d, "energy_j", "reward", f"Reward vs Energy – {day}")
            trend_by_phase(axes[2,2], d, "reward", f"Reward by Phase – {day}")

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        print(f"Saved 3x3 dashboard: {pdf_path}")

# -------------- Run --------------
if __name__ == "__main__":
    df_all = load_all()
    make_global_pdfs(df_all)
    make_daily_dashboards(df_all)
    print(f"\n Charts saved in: {os.path.abspath(CHART_DIR)}")
