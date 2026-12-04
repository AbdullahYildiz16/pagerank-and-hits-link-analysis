import networkx as nx
import numpy as np
from matplotlib.figure import Figure

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#333333"
MUTED = "#8a8a8a"
GRID = "#e6e6e6"


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT, fontsize=9)


def _figure(width=7.0, height=4.0):
    return Figure(figsize=(width, height), dpi=110, layout="constrained")


def draw_graph(graph, scores=None, ax=None, title=None):
    fig = None
    if ax is None:
        fig = _figure(5.0, 4.0)
        ax = fig.add_subplot()

    G = nx.DiGraph()
    G.add_nodes_from(range(graph.n_nodes))
    rows, cols = np.nonzero(graph.adjacency)
    G.add_edges_from(zip(rows.tolist(), cols.tolist()))
    if graph.n_nodes <= 3:
        pos = nx.circular_layout(G)
    elif graph.n_nodes <= 30:
        pos = nx.kamada_kawai_layout(G.to_undirected())
    else:
        pos = nx.spring_layout(G, seed=3)

    if scores is None:
        sizes = np.full(graph.n_nodes, 600.0)
    else:
        s = np.asarray(scores, dtype=float)
        top = s.max() if s.max() > 0 else 1.0
        sizes = 200 + 1600 * s / top

    dead = set(graph.dead_ends())
    trap = {i for t in graph.spider_traps() for i in t}
    edge_colors = [COLORS[1] if i in dead else COLORS[6] if i in trap else "white" for i in G.nodes]

    small = graph.n_nodes <= 30
    nx.draw_networkx_edges(
        G, pos, ax=ax, edge_color=MUTED, width=1.0 if small else 0.4,
        arrows=True, arrowsize=12 if small else 5, node_size=sizes,
        connectionstyle="arc3,rad=0.12", alpha=0.9 if small else 0.4,
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=sizes, node_color=COLORS[0],
        edgecolors=edge_colors, linewidths=3.0,
    )
    if small:
        nx.draw_networkx_labels(
            G, pos, ax=ax, labels=dict(enumerate(graph.labels)),
            font_color="white", font_size=10, font_weight="bold",
        )
    ax.set_axis_off()
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")

    handles = []
    if dead:
        handles.append(ax.scatter([], [], s=80, c=COLORS[0], edgecolors=COLORS[1], linewidths=2.5, label="Dead end"))
    if trap:
        handles.append(ax.scatter([], [], s=80, c=COLORS[0], edgecolors=COLORS[6], linewidths=2.5, label="Spider trap"))
    if handles:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=8, frameon=False)
    return fig


def plot_example_graphs(graphs):
    fig = _figure(3.2 * len(graphs), 3.3)
    axes = fig.subplots(1, len(graphs))
    for ax, (name, g) in zip(np.atleast_1d(axes), graphs.items()):
        draw_graph(g, ax=ax, title=name)
    return fig


def plot_convergence(errors_by_label, title="Yakınsama", tol=None, theory=None):
    fig = _figure()
    ax = fig.add_subplot()
    for k, (label, errors) in enumerate(errors_by_label.items()):
        color = COLORS[k % len(COLORS)]
        t = np.arange(1, len(errors) + 1)
        ax.semilogy(t, np.maximum(errors, 1e-17), color=color, linewidth=2, label=label)
        if theory and label in theory:
            ax.semilogy(t, errors[0] * theory[label] ** (t - 1), color=color,
                        linewidth=1, linestyle="--", alpha=0.8)
    if tol:
        ax.axhline(tol, color=MUTED, linewidth=1, linestyle=":")
        ax.text(0.99, tol, f"tol = {tol:g}", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", color=MUTED, fontsize=8)
    _style(ax, title, "İterasyon", "L1 hatası  ||r(t+1) − r(t)||₁")
    ax.legend(frameon=False, fontsize=9)
    if theory:
        ax.text(0.99, 0.98, "kesikli: teorik e(0)·αᵗ", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=MUTED)
    return fig


def plot_mass(mass_by_label, title="Toplam PageRank kütlesi"):
    fig = _figure()
    ax = fig.add_subplot()
    for k, (label, mass) in enumerate(mass_by_label.items()):
        ax.plot(np.arange(len(mass)), mass, color=COLORS[k % len(COLORS)], linewidth=2, label=label)
        ax.annotate(f"{mass[-1]:.3f}", (len(mass) - 1, mass[-1]), xytext=(4, 0),
                    textcoords="offset points", color=TEXT, fontsize=8, va="center")
    ax.set_ylim(-0.05, 1.1)
    _style(ax, title, "İterasyon", "Σ rᵢ")
    ax.legend(frameon=False, fontsize=9)
    return fig


def plot_score_bars(labels, scores_by_label, title="PageRank skorları", ylabel="Skor"):
    fig = _figure()
    ax = fig.add_subplot()
    n_groups = len(scores_by_label)
    x = np.arange(len(labels))
    width = 0.8 / n_groups
    for k, (label, scores) in enumerate(scores_by_label.items()):
        ax.bar(x + (k - (n_groups - 1) / 2) * width, scores, width=width * 0.92,
               color=COLORS[k % len(COLORS)], label=label)
    ax.set_xticks(x, labels)
    _style(ax, title, "Düğüm", ylabel)
    ax.grid(False, axis="x")
    ax.legend(frameon=False, fontsize=9)
    return fig


def plot_score_history(result, title=None, max_nodes=8):
    fig = _figure()
    ax = fig.add_subplot()
    history = result.history
    order = np.argsort(-history[-1])[:max_nodes]
    for k, i in enumerate(order):
        ax.plot(np.arange(len(history)), history[:, i], color=COLORS[k % len(COLORS)],
                linewidth=2, label=result.labels[i])
    _style(ax, title or f"Skorların değişimi ({result.mode})", "İterasyon", "rᵢ(t)")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    return fig


def plot_trap_share(share_by_label, title="Spider trap'teki kütle payı", max_iter=None):
    fig = _figure()
    ax = fig.add_subplot()
    for k, (label, share) in enumerate(share_by_label.items()):
        share = np.asarray(share[: max_iter + 1] if max_iter else share)
        ax.plot(np.arange(len(share)), share, color=COLORS[k % len(COLORS)], linewidth=2, label=label)
        ax.annotate(f"{share[-1]:.3f}", (len(share) - 1, share[-1]), xytext=(4, 0),
                    textcoords="offset points", color=TEXT, fontsize=8, va="center")
    ax.set_ylim(-0.05, 1.1)
    _style(ax, title, "İterasyon", "Tuzak payı")
    ax.legend(frameon=False, fontsize=9)
    return fig


def plot_hits_convergence(result, title="HITS yakınsaması"):
    return plot_convergence(
        {"Authority": result.authority_errors, "Hub": result.hub_errors}, title=title
    )


def plot_hits_scores(result, title="HITS skorları"):
    return plot_score_bars(
        result.labels, {"Authority": result.authorities, "Hub": result.hubs},
        title=title, ylabel="Skor (||·||₂ = 1)",
    )
