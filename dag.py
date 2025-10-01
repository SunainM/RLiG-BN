import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from pgmpy.models import DiscreteBayesianNetwork


class DAG:
    def __init__(self, var_names, k=2):
        """
        var_names : list[str]  node names in fixed order
        k         : int        max in-degree constraint
        """
        self.vars = list(var_names)
        self.d = len(self.vars)
        self.k = int(k)
        # adj[i,j] = 1 means i -> j
        self.adj = np.zeros((self.d, self.d), dtype=int)

    # ---------- internal helpers ----------
    def _nx_graph(self, adj=None):
        A = self.adj if adj is None else adj
        G = nx.DiGraph()
        G.add_nodes_from(range(self.d))
        for i in range(self.d):
            for j in range(self.d):
                if A[i, j] == 1:
                    G.add_edge(i, j)
        return G

    def _is_dag(self, adj=None):
        return nx.is_directed_acyclic_graph(self._nx_graph(self.adj if adj is None else adj))

    def _indegree(self, adj=None):
        A = self.adj if adj is None else adj
        return A.sum(axis=0)

    def _can_add(self, i, j):
        if i == j or self.adj[i, j] == 1:
            return False
        if self._indegree()[j] >= self.k:
            return False
        A2 = self.adj.copy()
        A2[i, j] = 1
        return self._is_dag(A2)

    def _can_remove(self, i, j):
        return self.adj[i, j] == 1  # removing never creates cycles

    def _can_reverse(self, i, j):
        """
        Feasibility check to reverse i->j into j->i under DAG + in-degree<=k.
        """
        if i == j or self.adj[i, j] != 1:
            return False

        # Temporarily remove i->j, then try j->i
        A2 = self.adj.copy()
        A2[i, j] = 0

        # in-degree check for node i (it will gain parent j)
        indeg = A2.sum(axis=0)
        if indeg[i] >= self.k:
            return False

        A2[j, i] = 1
        return self._is_dag(A2)

    # ---------- public API ----------
    def add_edge(self, u, v):
        """
        Add edge u->v if feasible (no cycle, in-degree<=k, not duplicate).
        u,v can be names or indices. Returns True if added, else False.
        """
        i = self.vars.index(u) if isinstance(u, str) else int(u)
        j = self.vars.index(v) if isinstance(v, str) else int(v)
        if self._can_add(i, j):
            self.adj[i, j] = 1
            return True
        return False

    def reverse_edge(self, u, v):
        """
        Reverse edge u->v to v->u if feasible. Returns True if reversed, else False.
        u,v can be names or indices.
        """
        i = self.vars.index(u) if isinstance(u, str) else int(u)
        j = self.vars.index(v) if isinstance(v, str) else int(v)
        if not self._can_reverse(i, j):
            return False
        self.adj[i, j] = 0
        self.adj[j, i] = 1
        return True

    def remove_edge(self, u, v):
        """
        Remove edge u->v if it exists. Returns True if removed, else False.
        """
        i = self.vars.index(u) if isinstance(u, str) else int(u)
        j = self.vars.index(v) if isinstance(v, str) else int(v)
        if self._can_remove(i, j):
            self.adj[i, j] = 0
            return True
        return False

    def visualize(self, layout="spring", figsize=(3, 3), k=1.2, seed=42):
        """
        Draw the DAG. layout in {"spring","circular","shell","spectral"}.
        'k' only affects spring_layout (larger => more spacing).
        """
        G = nx.DiGraph()
        G.add_nodes_from(self.vars)
        for i in range(self.d):
            for j in range(self.d):
                if self.adj[i, j] == 1:
                    G.add_edge(self.vars[i], self.vars[j])

        if layout == "spring":
            pos = nx.spring_layout(G, seed=seed, k=(
                k if k is not None else None))
        elif layout == "circular":
            pos = nx.circular_layout(G)
        elif layout == "shell":
            pos = nx.shell_layout(G)
        elif layout == "spectral":
            pos = nx.spectral_layout(G)
        else:
            pos = nx.spring_layout(G, seed=seed)

        plt.figure(figsize=figsize)
        nx.draw(
            G, pos, with_labels=True,
            node_size=1500, node_color="lightblue",
            arrowsize=18, font_size=12
        )
        plt.axis("off")
        plt.show()

    # convenience
    def edges(self):
        return [(self.vars[i], self.vars[j]) for i in range(self.d) for j in range(self.d) if self.adj[i, j] == 1]

    def is_dag(self):
        return self._is_dag()

    def to_pgmpy(self):
        edges = [(self.vars[i], self.vars[j]) for i in range(self.d)
                 for j in range(self.d) if self.adj[i, j] == 1]
        return DiscreteBayesianNetwork(edges)
