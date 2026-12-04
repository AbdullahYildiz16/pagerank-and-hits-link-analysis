import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from graph import WebGraph, example_graph, random_graph
from hits import HITS
from pagerank import MODES, PageRank
from plots import (
    plot_convergence, plot_example_graphs, plot_hits_convergence, plot_hits_scores,
    plot_mass, plot_score_bars, plot_score_history, plot_trap_share, draw_graph,
)

RESULTS = Path(__file__).parent / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

ALPHA = 0.85
TOL = 1e-8
MODE_NAMES = {"naive": "Naif (M r)", "teleport": "Sadece teleport", "google": "Google matrisi (G r)"}


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=150)


def save_table(df, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.6g")
    return df


def run_all_modes(graph, alpha=ALPHA, max_iter=1000):
    return {m: PageRank(alpha=alpha, mode=m, tol=TOL, max_iter=max_iter).run(graph) for m in MODES}


def mode_table(graph_name, results, extra=None):
    rows = []
    for mode, res in results.items():
        row = {
            "grafik": graph_name,
            "mod": mode,
            "iterasyon": res.iterations,
            "yakinsadi": res.converged,
            "toplam_kutle": res.scores.sum(),
        }
        if extra:
            row.update(extra(res))
        row.update({f"r_{label}": s for label, s in zip(res.labels, res.scores)})
        rows.append(row)
    return pd.DataFrame(rows)


def experiment_dead_end():
    tables = []
    for name in ["Dead End (m çıkışsız)", "Küçük web (dead end + spider trap)"]:
        g = example_graph(name)
        results = run_all_modes(g)
        tables.append(mode_table(name, results))
        if name.startswith("Dead End"):
            save_figure(plot_mass({MODE_NAMES[m]: r.mass for m, r in results.items()},
                                  title="D1 · Dead end grafiğinde toplam kütle Σr"), "d1_dead_end_mass")
            save_figure(plot_score_bars(g.labels, {MODE_NAMES[m]: r.scores for m, r in results.items()},
                                        title="D1 · Dead end grafiğinde son skorlar"), "d1_dead_end_scores")
    return save_table(pd.concat(tables, ignore_index=True), "d1_dead_end")


def experiment_spider_trap():
    g = example_graph("Spider Trap (m -> m)")
    results = run_all_modes(g)
    save_figure(plot_score_history(results["naive"], title="D2 · Spider trap, naif yöntem: rᵢ(t)"),
                "d2_spider_trap_naive_history")
    save_figure(plot_score_history(results["google"], title=f"D2 · Spider trap, Google matrisi (α = {ALPHA}): rᵢ(t)"),
                "d2_spider_trap_google_history")
    save_figure(plot_score_bars(g.labels, {MODE_NAMES[m]: r.scores for m, r in results.items()},
                                title="D2 · Spider trap grafiğinde son skorlar"), "d2_spider_trap_scores")

    def trap_extra(graph):
        trap = [i for t in graph.spider_traps() for i in t]
        return lambda res: {"tuzak_payi": res.scores[trap].sum() / res.scores.sum()}

    tables = [mode_table("Spider Trap (m -> m)", results, trap_extra(g))]

    web = example_graph("Küçük web (dead end + spider trap)")
    web_results = run_all_modes(web)
    trap = [i for t in web.spider_traps() for i in t]
    shares = {MODE_NAMES[m]: r.history[:, trap].sum(axis=1) / np.maximum(r.history.sum(axis=1), 1e-300)
              for m, r in web_results.items()}
    save_figure(plot_trap_share(shares, title="D2 · Küçük web: {F, H} tuzağındaki kütle payı", max_iter=120),
                "d2_web_trap_share")
    tables.append(mode_table("Küçük web (dead end + spider trap)", web_results, trap_extra(web)))
    return save_table(pd.concat(tables, ignore_index=True), "d2_spider_trap")


def with_spider_traps(graph, groups):
    A = graph.adjacency.copy()
    for group in groups:
        A[group, :] = 0.0
        for k, node in enumerate(group):
            A[node, group[(k + 1) % len(group)]] = 1.0
    return WebGraph(A, graph.labels)


def second_eigenvalue(graph, alpha):
    vals = np.sort(np.abs(np.linalg.eigvals(graph.google_matrix(alpha))))[::-1]
    return float(vals[1])


def observed_rate(errors, tail=50):
    e = np.asarray(errors[-tail:])
    e = e[e > 0]
    if len(e) < 2:
        return float("nan")
    return float(np.exp(np.mean(np.diff(np.log(e)))))


def experiment_alpha(n=100, p=0.05, seed=42, alphas=(0.50, 0.85, 0.99), repeats=5):
    base = random_graph(n, p, seed=seed)
    graphs = {
        "er": (f"ER(N={n}, p={p}, seed={seed})", base),
        "trap": (f"ER(N={n}, p={p}, seed={seed}) + 2 spider trap", with_spider_traps(base, [[0, 1], [2, 3, 4]])),
    }
    rows = []
    for key, (name, g) in graphs.items():
        errors, theory = {}, {}
        for alpha in alphas:
            model = PageRank(alpha=alpha, mode="google", tol=TOL, max_iter=20000, keep_history=False)
            res = model.run(g)
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                model.run(g)
                times.append(time.perf_counter() - start)
            lam2 = second_eigenvalue(g, alpha)
            label = f"α = {alpha:.2f}"
            errors[label] = res.errors
            theory[label] = alpha
            rows.append({
                "grafik": name,
                "alpha": alpha,
                "lambda2": lam2,
                "gozlenen_oran": observed_rate(res.errors),
                "iterasyon": res.iterations,
                "yakinsadi": res.converged,
                "tahmin_lambda2": math.ceil(math.log(TOL / res.errors[0]) / math.log(lam2)) + 1,
                "ust_sinir_alpha": math.ceil(math.log(TOL / res.errors[0]) / math.log(alpha)) + 1,
                "sure_ms": 1000 * float(np.median(times)),
                "ilk3": ", ".join(lbl for lbl, _ in res.ranking()[:3]),
            })
        save_figure(plot_convergence(errors, title=f"D3 · α ve yakınsama: {name}", tol=TOL, theory=theory),
                    f"d3_alpha_convergence_{key}")
    return save_table(pd.DataFrame(rows), "d3_alpha")


def experiment_hits():
    g = example_graph("Küçük web (dead end + spider trap)")
    res = HITS(tol=TOL).run(g)
    pr = PageRank(alpha=ALPHA, tol=TOL).run(g)
    save_figure(plot_hits_convergence(res, title="D5 · HITS yakınsaması (küçük web)"), "d5_hits_convergence")
    save_figure(plot_hits_scores(res, title="D5 · HITS hub ve authority skorları (küçük web)"), "d5_hits_scores")
    table = pd.DataFrame({
        "dugum": g.labels,
        "authority": res.authorities,
        "hub": res.hubs,
        "pagerank": pr.scores,
        "giris_derecesi": g.in_degrees().astype(int),
        "cikis_derecesi": g.out_degrees().astype(int),
    })
    save_table(table, "d5_hits_scores")
    save_table(pd.DataFrame([{"iterasyon": res.iterations, "yakinsadi": res.converged,
                              "son_hata": res.errors[-1]}]), "d5_hits_summary")
    return table


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    examples = {name: example_graph(name) for name in
                ["Temel (y, a, m)", "Dead End (m çıkışsız)", "Spider Trap (m -> m)"]}
    save_figure(plot_example_graphs(examples), "d0_example_graphs")
    save_figure(draw_graph(example_graph("Küçük web (dead end + spider trap)"),
                           title="Küçük web (G: dead end, {F, H}: spider trap)"), "d0_web_graph")

    experiments = [
        ("D1 · Dead end", experiment_dead_end),
        ("D2 · Spider trap", experiment_spider_trap),
        ("D3 · Alpha ve yakınsama", experiment_alpha),
        ("D5 · HITS", experiment_hits),
    ]
    for title, func in experiments:
        print(f"\n=== {title} ===")
        print(func().to_string(index=False))
    print(f"\nFigürler: {FIGURES}\nTablolar: {TABLES}")


if __name__ == "__main__":
    main()
