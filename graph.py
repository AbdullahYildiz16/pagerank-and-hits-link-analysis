"""Grafik Oluşturma ve Matris Modülü.

Web grafiğini komşuluk (adjacency) matrisi olarak tutar ve PageRank / HITS
için gereken geçiş matrisi M ile Google matrisi G'yi üretir.

Gösterim:
    A[i, j] = 1  <=>  i -> j bağlantısı var
    d_i = sum_j A[i, j]   (i düğümünün çıkış derecesi)
"""

from collections import deque
from pathlib import Path

import numpy as np


class GraphError(ValueError):
    """Geçersiz grafik girdisinde fırlatılan hata."""


class WebGraph:
    """Yönlü web bağlantı grafiği.

    Düğümler 0..N-1 indeksleriyle tutulur, `labels` ise ekranda gösterilen
    isimlerdir. Kenar ağırlığı yoktur, A ikili (0/1) bir matristir.
    """

    def __init__(self, adjacency, labels=None):
        """Komşuluk matrisinden grafik oluşturur.

        A, N x N boyutlu ve elemanları 0 ya da 1 olan bir matris olmalıdır.
        """
        try:
            A = np.array(adjacency, dtype=float)
        except (TypeError, ValueError) as exc:
            raise GraphError(f"Komşuluk matrisi sayısal olmalı: {exc}") from exc

        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise GraphError(f"Komşuluk matrisi kare olmalı, gelen boyut: {A.shape}")
        if A.shape[0] == 0:
            raise GraphError("Grafikte en az bir düğüm olmalı.")
        if not np.all(np.isin(A, (0.0, 1.0))):
            raise GraphError("Komşuluk matrisi yalnızca 0 ve 1 içerebilir.")

        n = A.shape[0]
        if labels is None:
            labels = [str(i) for i in range(n)]
        labels = [str(x) for x in labels]
        if len(labels) != n:
            raise GraphError(f"{n} düğüm var ama {len(labels)} etiket verildi.")
        if len(set(labels)) != n:
            raise GraphError("Düğüm etiketleri benzersiz olmalı.")

        self.adjacency = A
        self.labels = labels
        self._index = {label: i for i, label in enumerate(labels)}

    @classmethod
    def from_edges(cls, edges, labels=None):
        """Kenar listesinden grafik oluşturur.

        edges: [(kaynak, hedef), ...]. `labels` verilmezse düğümler kenarlarda
        ilk görüldükleri sırayla numaralanır. Aynı kenar iki kez yazılırsa tek
        kenar sayılır.
        """
        edges = list(edges)
        if labels is None:
            labels = []
            for u, v in edges:
                for node in (str(u), str(v)):
                    if node not in labels:
                        labels.append(node)
        labels = [str(x) for x in labels]
        if not labels:
            raise GraphError("Kenar listesi boş, grafik oluşturulamadı.")

        index = {label: i for i, label in enumerate(labels)}
        A = np.zeros((len(labels), len(labels)))
        for u, v in edges:
            u, v = str(u), str(v)
            if u not in index or v not in index:
                raise GraphError(f"Kenar ({u} -> {v}) tanımsız bir düğüm içeriyor.")
            A[index[u], index[v]] = 1.0
        return cls(A, labels)

    @classmethod
    def from_edge_list_text(cls, text):
        """Metin halindeki kenar listesinden grafik oluşturur.

        Her satır `kaynak hedef` biçimindedir (boşluk, sekme veya virgülle
        ayrılmış). Boş satırlar ve `#` ile başlayan satırlar atlanır. Tek
        kelimelik satır, çıkışı olmayan bir düğüm olarak eklenir.
        """
        edges, labels = [], []
        for line_no, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) > 2:
                raise GraphError(f"{line_no}. satır hatalı: '{line}' (beklenen: kaynak hedef)")
            for node in parts:
                if node not in labels:
                    labels.append(node)
            if len(parts) == 2:
                edges.append((parts[0], parts[1]))
        if not labels:
            raise GraphError("Dosyada hiç düğüm bulunamadı.")
        return cls.from_edges(edges, labels)

    @classmethod
    def from_file(cls, path):
        """Kenar listesi dosyasını okuyup grafik oluşturur."""
        path = Path(path)
        if not path.is_file():
            raise GraphError(f"Dosya bulunamadı: {path}")
        return cls.from_edge_list_text(path.read_text(encoding="utf-8"))

    @property
    def n_nodes(self):
        """Düğüm sayısı N."""
        return self.adjacency.shape[0]

    @property
    def n_edges(self):
        """Kenar sayısı |E| = sum_ij A[i, j]."""
        return int(self.adjacency.sum())

    def index_of(self, label):
        """Etiketi verilen düğümün indeksini döndürür."""
        if label not in self._index:
            raise GraphError(f"'{label}' adında bir düğüm yok.")
        return self._index[label]

    def edges(self):
        """Kenarları (kaynak etiketi, hedef etiketi) listesi olarak döndürür."""
        rows, cols = np.nonzero(self.adjacency)
        return [(self.labels[i], self.labels[j]) for i, j in zip(rows, cols)]

    def out_degrees(self):
        """Çıkış dereceleri: d_i = sum_j A[i, j]."""
        return self.adjacency.sum(axis=1)

    def in_degrees(self):
        """Giriş dereceleri: sum_i A[i, j]."""
        return self.adjacency.sum(axis=0)

    def dead_ends(self):
        """Dead end düğümlerinin indeksleri: d_i = 0 olan düğümler.

        Bu düğümlerde rastgele gezgin gidecek yer bulamaz, M'nin ilgili sütunu
        sıfır olur ve PageRank kütlesi her adımda dışarı sızar.
        """
        return [int(i) for i in np.flatnonzero(self.out_degrees() == 0)]

    def _reachable_from(self, start):
        """BFS ile start düğümünden ulaşılabilen düğüm kümesi (start dahil)."""
        seen = {start}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for nxt in np.flatnonzero(self.adjacency[node]):
                nxt = int(nxt)
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return seen

    def spider_traps(self):
        """Spider trap'leri (örümcek kapanlarını) bulur.

        Spider trap, dışarıya hiç bağlantı vermeyen kapalı bir düğüm kümesidir
        (terminal güçlü bağlı bileşen). Bir küme C için:
            her i in C için  Reach(i) = C
        ve C içinde en az bir kenar varsa (|C| > 1 veya öz-döngü) C bir
        tuzaktır. Grafiğin tamamı tek bileşense bu tuzak sayılmaz.
        Çıkışı olmayan tek düğüm tuzak değil, dead end'dir.
        """
        reach = [self._reachable_from(i) for i in range(self.n_nodes)]
        traps, assigned = [], set()
        for i in range(self.n_nodes):
            if i in assigned:
                continue
            component = {j for j in reach[i] if i in reach[j]}
            assigned |= component
            closed = reach[i] == component
            has_edge = len(component) > 1 or self.adjacency[i, i] == 1
            if closed and has_edge and len(component) < self.n_nodes:
                traps.append(sorted(component))
        return traps

    def transition_matrix(self):
        """Sütun-stokastik geçiş matrisi M.

            M[j, i] = 1 / d_i   (i -> j ise),  aksi halde 0

        r(t+1) = M r(t) bir adımlık rastgele yürüyüştür. Dead end sütunları
        sıfır kalır, bu yüzden M tam olarak stokastik değildir.
        """
        d = self.out_degrees()
        safe_d = np.where(d > 0, d, 1.0)
        return (self.adjacency / safe_d[:, None]).T

    def stochastic_matrix(self):
        """Dead end'leri düzeltilmiş geçiş matrisi S.

            S = M + (1/N) * 1 * e^T,   e_i = 1  (i dead end ise)

        Yani dead end sütunları 1/N ile doldurulur; gezgin bu düğümlerden her
        sayfaya eşit olasılıkla atlar. S'nin her sütununun toplamı 1'dir.
        """
        S = self.transition_matrix()
        S[:, self.dead_ends()] = 1.0 / self.n_nodes
        return S

    def google_matrix(self, alpha=0.85):
        """Google matrisi G.

            G = alpha * S + (1 - alpha) / N * 1 * 1^T

        alpha: linki takip etme olasılığı, (1 - alpha): teleport olasılığı.
        G sütun-stokastik, pozitif ve indirgenemezdir; bu yüzden tek bir
        durağan dağılımı vardır (Perron-Frobenius).
        """
        if not 0.0 <= alpha <= 1.0:
            raise GraphError(f"alpha [0, 1] aralığında olmalı, gelen: {alpha}")
        n = self.n_nodes
        return alpha * self.stochastic_matrix() + (1.0 - alpha) / n

    def __repr__(self):
        return f"WebGraph(N={self.n_nodes}, |E|={self.n_edges})"


def _graph_basic():
    """Kitaptaki üç sayfalık örnek (y, a, m); dead end ve tuzak yok."""
    return WebGraph.from_edges(
        [("y", "y"), ("y", "a"), ("a", "y"), ("a", "m"), ("m", "a")],
        labels=["y", "a", "m"],
    )


def _graph_dead_end():
    """m düğümünün hiç çıkış bağlantısı yok (dead end)."""
    return WebGraph.from_edges(
        [("y", "y"), ("y", "a"), ("a", "y"), ("a", "m")],
        labels=["y", "a", "m"],
    )


def _graph_spider_trap():
    """m düğümü yalnızca kendine bağlanıyor (tek düğümlü spider trap)."""
    return WebGraph.from_edges(
        [("y", "y"), ("y", "a"), ("a", "y"), ("a", "m"), ("m", "m")],
        labels=["y", "a", "m"],
    )


def _graph_periodic():
    """1 <-> 2 <-> 3 zinciri; periyodu 2 olduğu için naif yöntem salınır."""
    return WebGraph.from_edges(
        [("1", "2"), ("2", "1"), ("2", "3"), ("3", "2")],
        labels=["1", "2", "3"],
    )


def _graph_web():
    """Sekiz sayfalık küçük web: G dead end, {F, H} spider trap."""
    return WebGraph.from_edges(
        [
            ("A", "B"), ("A", "C"), ("B", "C"), ("B", "D"), ("C", "A"),
            ("C", "E"), ("D", "A"), ("D", "E"), ("E", "F"), ("E", "G"),
            ("F", "H"), ("H", "F"),
        ],
        labels=list("ABCDEFGH"),
    )


EXAMPLE_GRAPHS = {
    "Temel (y, a, m)": _graph_basic,
    "Dead End (m çıkışsız)": _graph_dead_end,
    "Spider Trap (m -> m)": _graph_spider_trap,
    "Periyodik zincir (1-2-3)": _graph_periodic,
    "Küçük web (dead end + spider trap)": _graph_web,
}


def example_graph(name):
    """Hazır örnek grafiklerden birini döndürür (bkz. EXAMPLE_GRAPHS)."""
    if name not in EXAMPLE_GRAPHS:
        raise GraphError(f"Bilinmeyen örnek grafik: '{name}'. Seçenekler: {list(EXAMPLE_GRAPHS)}")
    return EXAMPLE_GRAPHS[name]()


def random_graph(n, p, seed=None, self_loops=False):
    """Erdős–Rényi yönlü rastgele grafik G(n, p).

    Her (i, j) sıralı çifti için i -> j kenarı birbirinden bağımsız olarak
    p olasılığıyla eklenir:  P(A[i, j] = 1) = p.
    Beklenen kenar sayısı n * (n - 1) * p (öz-döngüsüz).
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise GraphError(f"n pozitif bir tam sayı olmalı, gelen: {n}")
    if not 0.0 <= p <= 1.0:
        raise GraphError(f"p [0, 1] aralığında olmalı, gelen: {p}")
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < p).astype(float)
    if not self_loops:
        np.fill_diagonal(A, 0.0)
    return WebGraph(A)
