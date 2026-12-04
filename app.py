import pandas as pd
import streamlit as st

from graph import EXAMPLE_GRAPHS, GraphError, WebGraph, example_graph, random_graph
from hits import HITS
from pagerank import MODES, PageRank
from plots import (
    draw_graph, plot_convergence, plot_hits_convergence, plot_hits_scores,
    plot_mass, plot_score_bars, plot_score_history,
)

MODE_NAMES = {"naive": "Naif (M r)", "teleport": "Sadece teleport", "google": "Google matrisi (G r)"}
SMALL = 20

st.set_page_config(page_title="Link Analizi Simülatörü", layout="wide")


def build_graph():
    source = st.sidebar.radio("Grafik kaynağı", ["Hazır örnek", "Rastgele (Erdős–Rényi)", "Dosya yükle"])
    if source == "Hazır örnek":
        name = st.sidebar.selectbox("Örnek grafik", list(EXAMPLE_GRAPHS), index=4)
        return example_graph(name)
    if source == "Rastgele (Erdős–Rényi)":
        n = st.sidebar.slider("Düğüm sayısı N", 5, 200, 15)
        p = st.sidebar.slider("Kenar olasılığı p", 0.01, 0.5, 0.15, step=0.01)
        seed = st.sidebar.number_input("Seed", min_value=0, value=42, step=1)
        return random_graph(n, p, seed=int(seed))
    uploaded = st.sidebar.file_uploader("Kenar listesi (her satır: kaynak hedef)", type=["txt", "csv", "tsv"])
    if uploaded is None:
        st.info("Kenar listesi dosyası yükleyin. Her satır `kaynak hedef` biçiminde olmalı; `#` ile başlayan satırlar atlanır.")
        st.stop()
    return WebGraph.from_edge_list_text(uploaded.getvalue().decode("utf-8"))


def ranking_table(labels, scores, column="Skor"):
    df = pd.DataFrame({"Düğüm": labels, column: scores}).sort_values(column, ascending=False)
    df.insert(0, "Sıra", range(1, len(df) + 1))
    return df.reset_index(drop=True)


def show_run_metrics(res):
    c1, c2, c3 = st.columns(3)
    c1.metric("İterasyon", res.iterations)
    c2.metric("Yakınsadı mı?", "Evet" if res.converged else "Hayır")
    c3.metric("Σ r", f"{res.scores.sum():.4f}")


st.title("Link Analizi Simülatörü")
st.caption("PageRank (Power Iteration + teleportation) ve HITS (hub / authority) simülasyonu")

st.sidebar.header("Grafik")
try:
    graph = build_graph()
except GraphError as exc:
    st.error(f"Grafik oluşturulamadı: {exc}")
    st.stop()

st.sidebar.header("Parametreler")
alpha = st.sidebar.slider("Sönümleme faktörü α", 0.0, 1.0, 0.85, step=0.01,
                          help="Linki takip etme olasılığı, 1 − α teleport olasılığı")
tol = st.sidebar.select_slider("Tolerans", options=[1e-4, 1e-6, 1e-8, 1e-10], value=1e-8,
                               format_func=lambda x: f"{x:g}", help="İki iterasyon arasındaki L1 farkı bu değerin altına inince durulur")
max_iter = st.sidebar.number_input("Maksimum iterasyon", min_value=10, max_value=20000, value=1000, step=100,
                                   help="Yakınsamazsa en fazla bu kadar iterasyon yapılır")

dead = graph.dead_ends()
traps = graph.spider_traps()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Düğüm (N)", graph.n_nodes)
c2.metric("Kenar |E|", graph.n_edges)
c3.metric("Dead end", len(dead))
c4.metric("Spider trap", len(traps))

results = {m: PageRank(alpha=alpha, mode=m, tol=tol, max_iter=int(max_iter)).run(graph) for m in MODES}

tab_graph, tab_compare, tab_pr, tab_hits = st.tabs(["Grafik", "Naif vs Düzeltilmiş", "PageRank", "HITS"])

with tab_graph:
    left, right = st.columns([2, 1])
    left.pyplot(draw_graph(graph, scores=results["google"].scores, title="Düğüm boyutu ∝ PageRank (Google matrisi)"))
    with right:
        st.markdown("**Dead end düğümleri**")
        st.write(", ".join(graph.labels[i] for i in dead) or "Yok")
        st.markdown("**Spider trap'ler**")
        st.write("; ".join("{" + ", ".join(graph.labels[i] for i in t) + "}" for t in traps) or "Yok")
        if graph.n_nodes <= SMALL:
            st.markdown("**Komşuluk matrisi A**")
            st.dataframe(pd.DataFrame(graph.adjacency.astype(int), index=graph.labels, columns=graph.labels))

with tab_compare:
    st.markdown(
        "Naif yöntem `r = M r` ile düzeltilmiş yöntem `r = G r` yan yana. "
        "Dead end kütleyi sızdırır (Σr → 0), spider trap ise kütlenin tamamını toplar. "
        f"Google matrisi `G = α S + (1 − α)/N` (α = {alpha:.2f}) iki sorunu birlikte çözer."
    )
    col_naive, col_google = st.columns(2)
    for col, mode in ((col_naive, "naive"), (col_google, "google")):
        with col:
            st.subheader(MODE_NAMES[mode])
            show_run_metrics(results[mode])
            st.pyplot(draw_graph(graph, scores=results[mode].scores))
            st.dataframe(ranking_table(graph.labels, results[mode].scores), hide_index=True, height=250)
    st.pyplot(plot_mass({MODE_NAMES[m]: r.mass for m, r in results.items()}))
    if graph.n_nodes <= SMALL:
        st.pyplot(plot_score_bars(graph.labels, {MODE_NAMES[m]: r.scores for m, r in results.items()},
                                  title="Son skorlar, üç mod"))

with tab_pr:
    mode = st.radio("Mod", MODES, index=2, format_func=MODE_NAMES.get, horizontal=True)
    res = results[mode]
    show_run_metrics(res)
    left, right = st.columns([1, 2])
    left.dataframe(ranking_table(graph.labels, res.scores), hide_index=True, height=400)
    right.pyplot(plot_convergence({MODE_NAMES[mode]: res.errors}, title="Yakınsama", tol=tol))
    if graph.n_nodes <= SMALL:
        st.pyplot(plot_score_history(res))
    with st.expander("α = 0.50 / 0.85 / 0.99 yakınsama karşılaştırması"):
        errors, theory, rows = {}, {}, []
        for a in (0.50, 0.85, 0.99):
            r = PageRank(alpha=a, tol=tol, max_iter=20000, keep_history=False).run(graph)
            errors[f"α = {a:.2f}"] = r.errors
            theory[f"α = {a:.2f}"] = a
            rows.append({"α": a, "İterasyon": r.iterations, "Yakınsadı": r.converged})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.pyplot(plot_convergence(errors, title="α'nın yakınsamaya etkisi", tol=tol, theory=theory))

with tab_hits:
    try:
        hres = HITS(tol=tol, max_iter=int(max_iter)).run(graph)
    except GraphError as exc:
        st.error(str(exc))
    else:
        c1, c2 = st.columns(2)
        c1.metric("İterasyon", hres.iterations)
        c2.metric("Yakınsadı mı?", "Evet" if hres.converged else "Hayır")
        table = pd.DataFrame({"Düğüm": hres.labels, "Authority": hres.authorities, "Hub": hres.hubs})
        left, right = st.columns([1, 2])
        left.dataframe(table.sort_values("Authority", ascending=False), hide_index=True, height=400)
        right.pyplot(plot_hits_convergence(hres))
        if graph.n_nodes <= SMALL:
            st.pyplot(plot_hits_scores(hres))
