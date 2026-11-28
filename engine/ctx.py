"""RowCtx: everything a block needs to process a set of rows (prefill chunk or token tree) and to commit."""
import torch
from dev import DEV, CUDA, sync  # noqa: F401


class TreeShape:
    """Static token-tree topology shared by all users: par[i] < i (par[0] = -1, row 0 = root = last committed-but-
    unprocessed token).  Builds the per-node root paths (for recurrent blocks), depths and conv windows."""

    def __init__(self, par, device=DEV):
        self.par = list(par)
        N = self.N = len(par)
        dep, paths = [], []
        for i in range(N):
            p, path = i, []
            while p >= 0:
                path.append(p)
                p = self.par[p]
            path.reverse()
            paths.append(path)
            dep.append(len(path) - 1)
        self.dep_l, self.paths_l = dep, paths
        self.maxd = max(dep)
        self.MAXL = self.maxd + 1
        P = torch.zeros(N, self.MAXL, dtype=torch.int32)
        for i, pa in enumerate(paths):
            P[i, :len(pa)] = torch.tensor(pa, dtype=torch.int32)
            P[i, len(pa):] = pa[-1]
        self.paths = P.to(device)
        self.plen = torch.tensor([len(p) for p in paths], dtype=torch.int32, device=device)
        self.dep = torch.tensor(dep, dtype=torch.long, device=device)
        self.par_t = torch.tensor(par, dtype=torch.int32, device=device)
        kids = set(p for p in self.par if p >= 0)
        self.leaves = [i for i in range(N) if i not in kids]
        self.lpaths = self.paths[self.leaves].contiguous()
        A = torch.zeros(N, N, dtype=torch.bool)
        for i, pa in enumerate(paths):
            A[i, pa] = True
        self.anc = A.to(device)
        self.lplen = self.plen[self.leaves].contiguous()
        self._cidx = {}
        self.device = device

    def cidx(self, K):
        """(N, K) indices into [conv_state (K-1 rows) | tree rows (N)] of each node's conv window, oldest first."""
        if K not in self._cidx:
            idx = torch.zeros(self.N, K, dtype=torch.long)
            for i, pa in enumerate(self.paths_l):
                seq = list(range(K - 1)) + [K - 1 + r for r in pa]
                idx[i] = torch.tensor(seq[-K:])
            self._cidx[K] = idx.to(self.device)
        return self._cidx[K]


def chain(n):
    return TreeShape([-1] + list(range(n - 1)))


class RowCtx:
    """mode 'prefill': b, pos0.  mode 'tree': B, N, lens (B,) int32 committed lengths, shape (TreeShape).
    After acceptance: acc_path (B, MAXL) int32 rows root..leaf (padded with leaf), acc_len (B,), leaf (B,) long."""

    def __init__(self, mode, **kw):
        self.mode = mode
        self.scratch = {}  # per-forward cross-layer state for plug-in blocks (P27 R4: e.g. DSA top-k reuse)
        self.__dict__.update(kw)

    @staticmethod
    def tree(shape, lens, B):
        c = RowCtx("tree", B=B, N=shape.N, lens=lens, shape=shape, maxd=shape.maxd)
        c.par = shape.par_t[None].expand(B, -1).contiguous()
        c.paths = shape.paths[None].expand(B, -1, -1).contiguous()
        c.plen = shape.plen[None].expand(B, -1).contiguous()
        c.orow = torch.arange(shape.N, dtype=torch.int32, device=lens.device)[None].expand(B, -1).contiguous()
        c.pos = lens.long()[:, None] + shape.dep[None]
        c.lpaths = shape.lpaths[None].expand(B, -1, -1).contiguous()
        c.lplen = shape.lplen[None].expand(B, -1).contiguous()
        return c

    def cidx_for(self, K):
        return self.shape.cidx(K)

    def set_accept(self, leaf):
        """leaf (B,) long local row of the deepest accepted node."""
        self.leaf = leaf
        self.acc_path = self.paths[torch.arange(self.B, device=leaf.device), leaf]  # (B, MAXL)
        self.acc_len = self.plen.gather(1, leaf[:, None].to(torch.long))[:, 0]
