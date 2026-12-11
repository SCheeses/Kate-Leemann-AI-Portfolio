"""Plotting helpers. Static figures use matplotlib; interactive versions use
plotly when available. Every function returns the figure and can save it."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

PALETTE = ["#2a6f97", "#e07a5f", "#3d9970", "#9c6ade", "#f2a541", "#6c757d", "#c44536", "#468faf"]


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(cm: pd.DataFrame, title="Confusion matrix", path=None):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, path)


def plot_topic_words(topic_modeler, n_words=8, path=None):
    k = topic_modeler.n_topics
    cols = min(5, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
    names = topic_modeler.vectorizer.get_feature_names_out()
    for t in range(rows * cols):
        ax = axes[t // cols][t % cols]
        if t >= k:
            ax.axis("off")
            continue
        comp = topic_modeler.model.components_[t]
        idx = comp.argsort()[::-1][:n_words][::-1]
        ax.barh([names[i] for i in idx], comp[idx] / comp.sum(), color=PALETTE[t % len(PALETTE)])
        ax.set_title(f"Topic {t}", fontsize=10)
        ax.tick_params(labelsize=8)
    fig.suptitle(f"Top words per topic ({topic_modeler.method.upper()})")
    fig.tight_layout()
    return _save(fig, path)


def plot_heatmap(df: pd.DataFrame, title="", cmap="YlGnBu", fmt="{:.2f}", path=None):
    fig, ax = plt.subplots(figsize=(1.1 * df.shape[1] + 3, 0.5 * df.shape[0] + 2))
    im = ax.imshow(df.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(df.shape[1]), df.columns, rotation=45, ha="right")
    ax.set_yticks(range(df.shape[0]), df.index)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            ax.text(j, i, fmt.format(df.values[i, j]), ha="center", va="center", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, path)


def plot_trend(timeline: pd.DataFrame, x="period", y="mean", anomalies=None, title="Trend", path=None):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    xs = timeline[x].astype(str)
    ax.plot(xs, timeline[y], marker="o", color=PALETTE[0])
    if anomalies is not None and "anomaly" in anomalies:
        a = anomalies[anomalies["anomaly"]]
        ax.scatter(a[x].astype(str), a[y], color=PALETTE[6], s=80, zorder=3, label="anomaly")
        ax.legend()
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return _save(fig, path)


def plot_entity_network(G: nx.Graph, top_n=30, title="Entity network", path=None):
    nodes = [n for n, _ in sorted(G.degree(weight="weight"), key=lambda x: -x[1])[:top_n]]
    H = G.subgraph(nodes)
    colors = {"PERSON": PALETTE[0], "ORG": PALETTE[1], "GPE": PALETTE[2], "LOC": PALETTE[2],
              "EVENT": PALETTE[3], "PRODUCT": PALETTE[4]}
    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(H, seed=42, k=0.8)
    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.3,
                           width=[0.5 + np.log1p(H[u][v]["weight"]) for u, v in H.edges])
    nx.draw_networkx_nodes(H, pos, ax=ax, node_color=[colors.get(H.nodes[n]["label"], "#999") for n in H],
                           node_size=[80 + 40 * H.nodes[n]["mentions"] for n in H], alpha=0.85)
    nx.draw_networkx_labels(H, pos, ax=ax, font_size=8)
    ax.set_title(title + " (blue=person, orange=org, green=place)")
    ax.axis("off")
    return _save(fig, path)


def interactive_topic_map(doc_topic, labels, categories=None):
    """2-D projection of documents coloured by dominant topic (plotly, optional)."""
    try:
        import plotly.express as px
    except ImportError:
        return None
    from sklearn.decomposition import PCA
    xy = PCA(n_components=2, random_state=42).fit_transform(doc_topic)
    frame = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1],
                          "topic": [labels[k] for k in doc_topic.argmax(axis=1)]})
    if categories is not None:
        frame["category"] = list(categories)
    return px.scatter(frame, x="x", y="y", color="topic", hover_data=frame.columns, title="Articles by topic")
