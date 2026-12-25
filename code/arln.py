"""ARLN pilot: Adaptive Recursive Liquid Network and baselines (small CPU-scale study).

Models
  dense   : n non-shared transformer layers (baselines B1, B2)
  arln    : prelude -> shared core looped N times -> coda, with options
            gate   : liquid gated residual step  s <- s + g*(u - s)
            mem    : K chunk-causal memory slots (Section 3 of the spec)
            delta  : 'basis' (Delta low-rank update), 'film' (activation-only), None
            perpass: fixed per-pass LoRA (Relaxed Recursive Transformers style, B4)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_cache(T, hd, device):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class LowRankBasis(nn.Module):
    """Sum_j c_j B_j A_j applied to h, only where mask is 1."""

    def __init__(self, din, dout, J, r):
        super().__init__()
        self.A = nn.Parameter(torch.randn(J * r, din) / math.sqrt(din))
        self.B = nn.Parameter(torch.zeros(dout, J * r))
        self.r = r

    def forward(self, h, coef, mask):
        u = h @ self.A.t()
        c = coef.repeat_interleave(self.r, dim=-1)[:, None, :]
        return (u * c * mask) @ self.B.t()


class Block(nn.Module):
    def __init__(self, d, H, mem=False, J=0, r=2, P=0):
        super().__init__()
        self.d, self.H = d, H
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.mem = mem
        if mem:
            self.lnm = nn.LayerNorm(d)
            self.mq, self.mk, self.mv, self.mo = (nn.Linear(d, d) for _ in range(4))
        self.J = J
        if J:
            self.dup, self.ddown = LowRankBasis(d, 4 * d, J, r), LowRankBasis(4 * d, d, J, r)
        self.P = P
        if P:
            self.pA_up = nn.Parameter(torch.randn(P, r, d) / math.sqrt(d))
            self.pB_up = nn.Parameter(torch.zeros(P, 4 * d, r))
            self.pA_dn = nn.Parameter(torch.randn(P, r, 4 * d) / math.sqrt(4 * d))
            self.pB_dn = nn.Parameter(torch.zeros(P, d, r))

    def forward(self, x, rope, M=None, L=None, delta=None, p=None):
        B, T, d = x.shape
        hd = d // self.H
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, T, 3, self.H, hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d))
        if M is not None:  # each token reads the memory of its own chunk (built from earlier chunks)
            C = T // L
            h = self.lnm(x)
            qm = self.mq(h).view(B, C, L, d)
            att = torch.softmax(qm @ self.mk(M).transpose(-1, -2) / math.sqrt(d), -1)
            x = x + self.mo((att @ self.mv(M)).view(B, T, d))
        h = self.ln2(x)
        u = self.up(h)
        if delta is not None:
            u = u + self.dup(h, *delta)
        if p is not None:
            pi = min(p, self.P - 1)
            u = u + (h @ self.pA_up[pi].t()) @ self.pB_up[pi].t()
        z = F.gelu(u)
        y = self.down(z)
        if delta is not None:
            y = y + self.ddown(z, *delta)
        if p is not None:
            y = y + (z @ self.pA_dn[pi].t()) @ self.pB_dn[pi].t()
        return x + y


class Dense(nn.Module):
    def __init__(self, vin, vout, d=128, H=4, n=6):
        super().__init__()
        self.emb = nn.Embedding(vin, d)
        self.blocks = nn.ModuleList(Block(d, H) for _ in range(n))
        self.lnf, self.head = nn.LayerNorm(d), nn.Linear(d, vout)
        self.d, self.H = d, H

    def forward(self, x, **kw):
        rope = rope_cache(x.shape[1], self.d // self.H, x.device)
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, rope)
        return self.head(self.lnf(h)), {}


class ARLN(nn.Module):
    def __init__(self, vin, vout, d=128, H=4, n_pre=2, n_core=2, n_coda=2, gate=True, mem=True,
                 K=8, L=32, delta=None, J=8, r=2, perpass=0, rho=0.5):
        super().__init__()
        self.d, self.H, self.K, self.L = d, H, K, L
        self.gate, self.mem, self.delta, self.perpass, self.rho = gate, mem, delta, perpass, rho
        self.emb = nn.Embedding(vin, d)
        self.pre = nn.ModuleList(Block(d, H) for _ in range(n_pre))
        self.win = nn.Linear(2 * d, d)
        self.core = nn.ModuleList(Block(d, H, mem=mem, J=J if delta == 'basis' else 0, r=r, P=perpass)
                                  for _ in range(n_core))
        self.coda = nn.ModuleList(Block(d, H) for _ in range(n_coda))
        self.lnf, self.head = nn.LayerNorm(d), nn.Linear(d, vout)
        if gate:
            self.wg = nn.Linear(3 * d if mem else 2 * d, d)
        if mem:
            self.m0 = nn.Parameter(torch.randn(K, d) * 0.02)
            self.wq, self.wk, self.wv = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.wz = nn.Linear(2 * d, d)
            self.lnM = nn.LayerNorm(d)
        if delta is not None:
            assert mem, 'Delta is conditioned on memory'
            out = J if delta == 'basis' else 2 * d
            self.gen = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, out))

    def readout(self, s, rope):
        for b in self.coda:
            s = b(s, rope)
        return self.head(self.lnf(s))

    def mem_update(self, M, s):
        B, T, d = s.shape
        C, L = T // self.L, self.L
        sc = s.view(B, C, L, d)
        att = torch.softmax(self.wq(M) @ self.wk(sc).transpose(-1, -2) / math.sqrt(d), -1)
        S = att @ self.wv(sc)                                    # summary of each chunk
        cnt = torch.arange(1, C + 1, device=s.device, dtype=s.dtype).view(1, C, 1, 1)
        prev = torch.cat([torch.zeros_like(S[:, :1]), (S.cumsum(1) / cnt)[:, :-1]], 1)  # chunks < c only
        z = torch.sigmoid(self.wz(torch.cat([M, prev], -1)))
        return self.lnM((1 - z) * M + z * prev)

    def delta_args(self, M, T):
        """Coefficients from memory at the split chunk (built only from the prefix); applied to the continuation."""
        C = T // self.L
        cs = C // 2
        pooled = M[:, cs].mean(1)                                # B,d
        mask = torch.zeros(1, T, 1, device=M.device)
        mask[:, cs * self.L:] = 1.0
        return torch.tanh(self.gen(pooled)) * self.rho, mask

    def forward(self, x, N=8, k_grad=None, s0_std=0.5, aux=False, exit_eps=None):
        B, T = x.shape
        rope = rope_cache(T, self.d // self.H, x.device)
        e = self.emb(x)
        for b in self.pre:
            e = b(e, rope)
        s = torch.randn_like(e) * s0_std
        M = self.m0.expand(B, T // self.L, self.K, self.d) if self.mem else None
        info = {}
        active = torch.ones(B, T, 1, device=x.device) if exit_eps else None
        passes_used = torch.zeros(B, T, device=x.device) if exit_eps else None
        prev_logp = None
        start_grad = 0 if (k_grad is None or not self.training) else max(0, N - k_grad)
        aux_logits = None
        for t in range(N):
            ctx = torch.enable_grad() if (t >= start_grad and torch.is_grad_enabled()) else torch.no_grad()
            with ctx:
                if t == start_grad and start_grad > 0:
                    s = s.detach()
                    M = M.detach() if M is not None else None
                dargs = None
                h = self.win(torch.cat([s, e], -1))
                if self.delta is not None:
                    coef, mask = self.delta_args(M, T)
                    if self.delta == 'basis':
                        dargs = (coef, mask)
                    else:  # FiLM: activation-only conditioning with the same generator
                        g_, b_ = coef.chunk(2, -1)
                        h = h * (1 + g_[:, None, :] * mask) + b_[:, None, :] * mask
                for blk in self.core:
                    h = blk(h, rope, M=M, L=self.L, delta=dargs, p=t if self.perpass else None)
                if self.gate:
                    feats = [s, e]
                    if self.mem:
                        feats.append(M.mean(2).repeat_interleave(self.L, dim=1))
                    g = torch.sigmoid(self.wg(torch.cat(feats, -1)))
                    s_new = s + g * (h - s)
                else:
                    s_new = h
                if exit_eps:
                    s_new = torch.where(active.bool(), s_new, s)
                    passes_used += active[..., 0]
                s = s_new
                if self.mem:
                    M = self.mem_update(M, s)
                if aux and t == N - 2:
                    aux_logits = self.readout(s, rope)
                if exit_eps:
                    logp = F.log_softmax(self.readout(s, rope), -1)
                    if prev_logp is not None:
                        kl = (logp.exp() * (logp - prev_logp)).sum(-1, keepdim=True)
                        active = active * (kl > exit_eps).float()
                    prev_logp = logp
        info['aux_logits'] = aux_logits
        if exit_eps:
            info['passes_used'] = passes_used
        return self.readout(s, rope), info


def sample_passes(mean=8, cap=20, gen=None):
    sigma2 = 0.5
    tau = torch.normal(math.log(mean) - sigma2 / 2, math.sqrt(sigma2), (1,), generator=gen).item()
    n = int(torch.poisson(torch.tensor([math.exp(tau)]), generator=gen).item()) + 1
    return min(n, cap)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
