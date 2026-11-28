"""Research question 4: are GNN explanations stable and faithful?

A 2-layer GCN is trained on the labeled nodes bought by an active-learning run (read from
results/<dataset>/selected/*.npy), using sampled neighbourhoods so it scales to large graphs.
GNNExplainer (torch_geometric.explain) then explains the predictions for a sample of test
nodes. Each node's computation graph is sampled once with a fixed per-node seed, so the same
edges are explained for every model, which makes explanations directly comparable.

Measured per explained node (k = number of top-ranked edges):
  * necessity   : remove the k top edges. Prediction flip rate and drop in predicted-class
                  probability, versus removing k random edges (control).
  * sufficiency : keep only the k top edges. How often the prediction survives, versus k random edges.
  * plausibility: share of top edges whose neighbour has the same true class as the explained node,
                  versus all edges in the neighbourhood. True labels are used for this evaluation only.
  * stability   : overlap (Jaccard of top-k edge sets, and Spearman rank correlation of edge
                  masks) between two training seeds, and between consecutive label budgets,
                  versus the overlap expected by chance.
"""
from __future__ import annotations

import argparse
import os
import time
import zlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon

from .data import cached_features, load_dataset
from .run import parse_budgets


class ExplainGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        from torch_geometric.nn import GCNConv

        self.c1, self.c2, self.p = GCNConv(in_dim, hidden), GCNConv(hidden, out_dim), dropout

    def forward(self, x, edge_index, edge_weight=None):
        h = F.dropout(F.relu(self.c1(x, edge_index, edge_weight)), self.p, self.training)
        return self.c2(h, edge_index, edge_weight)


def sample_subgraph(indptr, indices, seeds, fanouts, rng):
    """Sampled computation graph: directed edges neighbour -> node, one block per hop.

    Returns (global node ids sorted, edge_index [2,E] in local ids, positions of the seeds).
    """
    seeds = np.asarray(seeds, dtype=np.int64)
    src_all, dst_all, frontier = [], [], seeds
    for f in fanouts:
        start = indptr[frontier]
        deg = indptr[frontier + 1] - start
        has = deg > 0
        fr, st, dg = frontier[has], start[has], deg[has]
        if len(fr) == 0:
            break
        offs = (rng.random((len(fr), f)) * dg[:, None]).astype(np.int64)
        nb = indices[st[:, None] + offs]
        src_all.append(nb.reshape(-1))
        dst_all.append(np.repeat(fr, f))
        frontier = np.unique(nb)
    if src_all:
        pairs = np.unique(np.stack([np.concatenate(src_all), np.concatenate(dst_all)], 1), axis=0)
    else:
        pairs = np.zeros((0, 2), np.int64)
    nodes = np.unique(np.concatenate([seeds, pairs.reshape(-1)]))
    local = np.searchsorted(nodes, pairs)
    ei = torch.from_numpy(np.ascontiguousarray(local.T)).long()
    return nodes, ei, np.searchsorted(nodes, seeds)


def train_gcn(X, indptr, indices, labeled, labels, num_classes, a, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ExplainGCN(X.shape[1], a.hidden, num_classes, a.dropout).train()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    y = torch.as_tensor(labels, dtype=torch.long)
    bs = min(a.batch_size, len(labeled))
    for _ in range(a.train_steps):
        b = rng.choice(len(labeled), bs, replace=False)
        nodes, ei, pos = sample_subgraph(indptr, indices, labeled[b], a.fanouts, rng)
        out = model(X[torch.from_numpy(nodes)], ei)[pos]
        loss = F.cross_entropy(out, y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def _probs(model, x, ei, center, keep=None):
    if keep is not None:
        ei = ei[:, torch.from_numpy(keep)]
    with torch.no_grad():
        return F.softmax(model(x, ei)[center], dim=-1).numpy()


def _probs_masked(model, x, ei, center, keep):
    """'mask' protocol: multiply the messages of dropped edges by 0 AFTER normalisation (what GNNExplainer optimises),
    instead of deleting the edges and renormalising degrees (the 'remove' protocol used by _probs)."""
    from torch_geometric.explain.algorithm.utils import clear_masks, set_masks
    set_masks(model, torch.as_tensor(keep, dtype=torch.float32), ei, apply_sigmoid=False)
    try:
        with torch.no_grad():
            return F.softmax(model(x, ei)[center], dim=-1).numpy()
    finally:
        clear_masks(model)


def _eval(model, x, ei, center, keep, protocol):
    return _probs(model, x, ei, center, keep) if protocol == "remove" else _probs_masked(model, x, ei, center, keep)


def occlusion_scores(model, x, ei, center, protocol):
    E = ei.shape[1]
    p0 = _probs(model, x, ei, center)
    pred = int(p0.argmax())
    out, keep = np.zeros(E), np.ones(E, bool)
    for j in range(E):
        keep[j] = False
        out[j] = p0[pred] - _eval(model, x, ei, center, keep, protocol)[pred]
        keep[j] = True
    return out


def gradient_scores(model, x, ei, center, steps=1):
    """Edge attribution from gradients w.r.t. edge weights: steps=1 is saliency at weight 1;
    steps>1 is integrated gradients from 0 to 1 (Riemann midpoints). Signed: positive = supports the prediction."""
    E = ei.shape[1]
    with torch.no_grad():
        pred = int(model(x, ei)[center].argmax())
    total = torch.zeros(E)
    alphas = [1.0] if steps == 1 else [(i + 0.5) / steps for i in range(steps)]
    for a in alphas:
        w = torch.full((E,), a, requires_grad=True)
        model(x, ei, w)[center, pred].backward()
        total += w.grad.detach()
    return (total / len(alphas)).numpy()


def ranking_metrics(model, x, ei, center, order, k, protocol):
    """flip: prediction changes after dropping the top-k edges (necessity); keep: prediction survives when only
    the top-k remain (sufficiency); drop: fall in predicted-class probability after dropping them."""
    E = ei.shape[1]
    p0 = _probs(model, x, ei, center)
    pred = int(p0.argmax())
    top = order[:k]
    rm = np.ones(E, bool); rm[top] = False
    kp = np.zeros(E, bool); kp[top] = True
    pr, pk = _eval(model, x, ei, center, rm, protocol), _eval(model, x, ei, center, kp, protocol)
    return dict(flip=int(pr.argmax() != pred), keep=int(pk.argmax() == pred), drop=float(p0[pred] - pr[pred]))


def occlusion_mask(model, x, ei, center):
    """Leave-one-edge-out importance: fall in the predicted-class probability when that single edge is removed.
    Deterministic, so it is both a strong simple explainer and a check that the fidelity metrics can detect a good ranking."""
    E = ei.shape[1]
    p0 = _probs(model, x, ei, center)
    pred = int(p0.argmax())
    out = np.zeros(E)
    keep = np.ones(E, bool)
    for j in range(E):
        keep[j] = False
        out[j] = p0[pred] - _probs(model, x, ei, center, keep)[pred]
        keep[j] = True
    return out


def node_metrics(model, x, ei, center, mask, k, n_random, rng, y_sub, occ=None):
    E = ei.shape[1]
    p0 = _probs(model, x, ei, center)
    pred = int(p0.argmax())
    top = np.argsort(-mask, kind="stable")[:k]

    def run(sel, keep_selected):
        keep = np.zeros(E, bool) if keep_selected else np.ones(E, bool)
        keep[sel] = keep_selected
        return _probs(model, x, ei, center, keep)

    p_rm, p_kp = run(top, False), run(top, True)
    # trivial explanation to beat: edges that touch the explained node (1-hop), ties broken at random
    h1 = (ei[1].numpy() == center).astype(float) + rng.random(E) * 0.5
    top1 = np.argsort(-h1, kind="stable")[:k]
    p_rm1, p_kp1 = run(top1, False), run(top1, True)
    extra = {}
    if occ is not None:
        topo = np.argsort(-occ, kind="stable")[:k]
        p_rmo, p_kpo = run(topo, False), run(topo, True)
        extra = dict(flip_occ=int(p_rmo.argmax() != pred), drop_occ=float(p0[pred] - p_rmo[pred]), keep_occ=int(p_kpo.argmax() == pred))
    flip_r, drop_r, keep_r = [], [], []
    for _ in range(n_random):
        s = rng.choice(E, k, replace=False)
        pr, pk = run(s, False), run(s, True)
        flip_r.append(int(pr.argmax() != pred))
        drop_r.append(p0[pred] - pr[pred])
        keep_r.append(int(pk.argmax() == pred))
    same = y_sub[ei[0].numpy()] == y_sub[center]
    return dict(pred=pred, conf=float(p0[pred]),
                flip_top=int(p_rm.argmax() != pred), flip_rand=float(np.mean(flip_r)),
                drop_top=float(p0[pred] - p_rm[pred]), drop_rand=float(np.mean(drop_r)),
                keep_top=int(p_kp.argmax() == pred), keep_rand=float(np.mean(keep_r)),
                flip_hop1=int(p_rm1.argmax() != pred), drop_hop1=float(p0[pred] - p_rm1[pred]),
                keep_hop1=int(p_kp1.argmax() == pred),
                same_top=float(same[top].mean()), same_all=float(same.mean()), **extra)


def _jaccard(a, b):
    a, b = set(a.tolist()), set(b.tolist())
    return len(a & b) / max(len(a | b), 1)


def _chance_jaccard(k, E):
    i = k * k / E
    return i / (2 * k - i)


def pick_nodes(g, n, rng):
    """Class-stratified sample of test nodes that have at least one neighbour."""
    deg = np.asarray(g.adj.sum(1)).ravel()
    y = g.y.numpy()
    cand = g.test_idx[deg[g.test_idx] > 0]
    classes = np.unique(y[cand])
    per = int(np.ceil(n / len(classes)))
    chosen = np.concatenate([rng.choice(cand[y[cand] == c], min(per, int((y[cand] == c).sum())), replace=False)
                             for c in classes])
    if len(chosen) > n:
        chosen = rng.choice(chosen, n, replace=False)
    elif len(chosen) < n:
        chosen = np.concatenate([chosen, rng.choice(np.setdiff1d(cand, chosen), n - len(chosen), replace=False)])
    return np.sort(chosen)


def explain_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbn-products")
    p.add_argument("--root", default="data")
    p.add_argument("--synthetic_n", type=int, default=50000)
    p.add_argument("--selected_dir", default="results/selected")
    p.add_argument("--selected_model", default="sign", help="model name used in the selected-file names")
    p.add_argument("--sel_seed", type=int, default=0)
    p.add_argument("--strategies", default="random,entropy")
    p.add_argument("--budgets", default="0.005,0.02,0.08")
    p.add_argument("--n_explain", type=int, default=200)
    p.add_argument("--k_edges", type=int, default=5)
    p.add_argument("--n_random", type=int, default=5)
    p.add_argument("--train_seeds", type=int, default=2)
    p.add_argument("--fanouts", default="15,10")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--train_steps", type=int, default=300)
    p.add_argument("--explainer_epochs", type=int, default=100)
    p.add_argument("--ig_steps", type=int, default=16)
    p.add_argument("--explainer_lr", type=float, default=0.01, help="GNNExplainer mask learning rate (PyG default 0.01)")
    p.add_argument("--gnnexp_node_mask", default="none", choices=["none", "object"],
                   help="also learn a node mask jointly ('object'); 'none' explains edges only, which is what is evaluated")
    p.add_argument("--out_dir", default="results/explain")
    a = p.parse_args(argv)
    a.fanouts = tuple(int(f) for f in str(a.fanouts).split(","))
    return a


def explain_main(argv=None):
    from torch_geometric.explain import Explainer, GNNExplainer

    a = explain_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    g = load_dataset(a.dataset, a.root, a.synthetic_n)
    X = cached_features(g, 0)
    indptr, indices = g.adj.indptr.astype(np.int64), g.adj.indices.astype(np.int64)
    budgets = parse_budgets(a.budgets, g.num_nodes, len(g.pool_idx))
    strategies = a.strategies.split(",")
    y_np = g.y.numpy()
    rng = np.random.default_rng(0)
    nodes = pick_nodes(g, a.n_explain, rng)

    graphs = []  # fixed computation graph per explained node
    for v in nodes:
        nd, ei, pos = sample_subgraph(indptr, indices, [v], a.fanouts, np.random.default_rng(int(v) * 7919 + 13))
        graphs.append((nd, ei, int(pos[0]), X[torch.from_numpy(nd)], y_np[nd]))
    keep_nodes = [i for i, gr in enumerate(graphs) if gr[1].shape[1] > a.k_edges]
    print(f"explaining {len(nodes)} nodes ({len(keep_nodes)} have more than k={a.k_edges} edges); "
          f"strategies={strategies} budgets={budgets} train_seeds={a.train_seeds}", flush=True)

    rows, masks, masks_restart, masks_occ, masks_ig = [], {}, {}, {}, {}
    mrows = []  # long format: one row per (node, model, explainer, protocol)
    t0 = time.time()

    def make_explainer(model, seed):
        torch.manual_seed(seed)
        return Explainer(model=model, algorithm=GNNExplainer(epochs=a.explainer_epochs, lr=a.explainer_lr),
                         explanation_type="model", node_mask_type=None if a.gnnexp_node_mask == "none" else "object",
                         edge_mask_type="object",
                         model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"))

    for strat in strategies:
        path = os.path.join(a.selected_dir, f"{g.name}_{a.selected_model}_{strat}_none_s{a.sel_seed}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run the main experiment first (strategy '{strat}', ssl none).")
        bought = np.load(path)
        for b in budgets:
            labeled = bought[:b]
            for ts in range(a.train_seeds):
                model = train_gcn(X, indptr, indices, labeled, y_np[labeled], g.num_classes, a, ts)
                # a different explainer initialisation for every (strategy, budget, seed): a shared one would make masks agree through the init alone
                explainer = make_explainer(model, zlib.crc32(f"{strat}|{b}|{ts}".encode()))
                mrng = np.random.default_rng(1000 + ts)
                for i in keep_nodes:
                    nd, ei, c, x, ysub = graphs[i]
                    mask = explainer(x, ei, index=c).edge_mask.detach().numpy()
                    masks[(strat, b, ts, i)] = mask
                    occ = occlusion_mask(model, x, ei, c)
                    masks_occ[(strat, b, ts, i)] = occ
                    m = node_metrics(model, x, ei, c, mask, a.k_edges, a.n_random, mrng, ysub, occ)
                    E_ = ei.shape[1]
                    rankings = {"GNNExplainer": mask, "saliency": gradient_scores(model, x, ei, c, 1),
                                "integrated gradients": gradient_scores(model, x, ei, c, a.ig_steps),
                                "1-hop edges": (ei[1].numpy() == c).astype(float) + mrng.random(E_) * 0.5}
                    masks_ig[(strat, b, ts, i)] = rankings["integrated gradients"]
                    for proto in ("remove", "mask"):
                        rk = dict(rankings)
                        rk["occlusion"] = occ if proto == "remove" else occlusion_scores(model, x, ei, c, "mask")
                        for meth, sc in rk.items():
                            mrows.append(dict(strategy=strat, budget=b, train_seed=ts, node=int(nodes[i]), method=meth, protocol=proto,
                                              **ranking_metrics(model, x, ei, c, np.argsort(-sc, kind="stable"), a.k_edges, proto)))
                        rr = [ranking_metrics(model, x, ei, c, mrng.permutation(E_), a.k_edges, proto) for _ in range(a.n_random)]
                        mrows.append(dict(strategy=strat, budget=b, train_seed=ts, node=int(nodes[i]), method="random edges", protocol=proto,
                                          flip=np.mean([q["flip"] for q in rr]), keep=np.mean([q["keep"] for q in rr]), drop=np.mean([q["drop"] for q in rr])))
                    rows.append(dict(strategy=strat, budget=b, train_seed=ts, node=int(nodes[i]), n_edges=ei.shape[1],
                                     correct=int(m["pred"] == ysub[c]), **m))
                if ts == 0:  # control: the SAME model explained again from a different explainer initialisation
                    explainer2 = make_explainer(model, zlib.crc32(f"{strat}|{b}|{ts}|restart".encode()))
                    for i in keep_nodes:
                        nd, ei, c, x, ysub = graphs[i]
                        masks_restart[(strat, b, i)] = explainer2(x, ei, index=c).edge_mask.detach().numpy()
                acc = np.mean([r["correct"] for r in rows if (r["strategy"], r["budget"], r["train_seed"]) == (strat, b, ts)])
                print(f"  {strat:8s} labels={b:7d} train_seed={ts} gcn_acc_on_explained={acc:.3f} "
                      f"elapsed={time.time() - t0:5.0f}s", flush=True)

    # ---- sanity check (Adebayo et al. 2018): explanations of an UNTRAINED model should not resemble the trained one's
    torch.manual_seed(777)
    rand_model = ExplainGCN(X.shape[1], a.hidden, g.num_classes, a.dropout).eval()
    rand_exp = make_explainer(rand_model, 777)
    srow = []
    ref_strat, ref_b = strategies[0], budgets[-1]
    for i in keep_nodes:
        nd, ei, c, x, ysub = graphs[i]
        mr = rand_exp(x, ei, index=c).edge_mask.detach().numpy()
        m0 = masks[(ref_strat, ref_b, 0, i)]
        if np.ptp(mr) > 0 and np.ptp(m0) > 0:
            srow.append(dict(node=int(nodes[i]), spearman=spearmanr(mr, m0).statistic,
                             jaccard=_jaccard(np.argsort(-mr, kind="stable")[:a.k_edges], np.argsort(-m0, kind="stable")[:a.k_edges]),
                             chance=_chance_jaccard(a.k_edges, len(m0))))
    pd.DataFrame(srow).to_csv(os.path.join(a.out_dir, "explain_sanity_nodes.csv"), index=False)

    nd_df = pd.DataFrame(rows)
    nd_df.to_csv(os.path.join(a.out_dir, "explain_nodes.csv"), index=False)

    # ---- every explainer under both evaluation protocols
    md = pd.DataFrame(mrows)
    md.to_csv(os.path.join(a.out_dir, "explain_methods_nodes.csv"), index=False)
    pn = md.groupby(["method", "protocol", "node"])[["flip", "keep", "drop"]].mean().reset_index()  # one value per node
    msum = pn.groupby(["method", "protocol"])[["flip", "keep", "drop"]].mean().reset_index()
    rand = pn[pn.method == "random edges"].set_index(["protocol", "node"])["drop"]
    pv = []
    for (meth, proto), dd in pn[pn.method != "random edges"].groupby(["method", "protocol"]):
        diff = (dd.set_index(["protocol", "node"])["drop"] - rand).dropna().values
        pv.append(dict(method=meth, protocol=proto, drop_vs_random_p=wilcoxon(diff).pvalue if np.any(diff != 0) else np.nan))
    msum = msum.merge(pd.DataFrame(pv), on=["method", "protocol"], how="left")
    rank_rm = msum[msum.protocol == "remove"].set_index("method").flip.rank(ascending=False)
    rank_mk = msum[msum.protocol == "mask"].set_index("method").flip.rank(ascending=False)
    msum["necessity_rank"] = [ (rank_rm if p == "remove" else rank_mk)[m] for m, p in zip(msum.method, msum.protocol)]
    msum.to_csv(os.path.join(a.out_dir, "explain_methods_summary.csv"), index=False)
    tau = spearmanr(rank_rm.sort_index(), rank_mk.sort_index()).statistic
    print(f"explainer ranking agreement between protocols (Spearman of necessity ranks): {tau:.2f}")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    meths = list(msum[msum.protocol == "remove"].sort_values("flip", ascending=False).method)
    for j, (col, ttl) in enumerate([("flip", "Necessity: prediction flips after dropping top-k edges"), ("keep", "Sufficiency: prediction kept with only top-k edges")]):
        for q, proto in enumerate(["remove", "mask"]):
            v = msum[msum.protocol == proto].set_index("method").loc[meths, col]
            ax[j].bar(np.arange(len(meths)) + (q - 0.5) * 0.4, v.values, 0.4, label=f"{proto} protocol")
        ax[j].set_xticks(range(len(meths))); ax[j].set_xticklabels(meths, rotation=20, fontsize=8)
        ax[j].set_title(ttl, fontsize=10); ax[j].legend(fontsize=8); ax[j].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "explain_methods.png"), dpi=160); plt.close(fig)

    # ---- summary of faithfulness and plausibility
    srows = []
    for (s, b), d in nd_df.groupby(["strategy", "budget"]):
        per_node = d.groupby("node")[["drop_top", "drop_rand", "drop_hop1", "drop_occ"]].mean()  # one value per node: seeds are not independent samples
        diff = (per_node.drop_top - per_node.drop_rand).values
        diff1 = (per_node.drop_top - per_node.drop_hop1).values
        srows.append(dict(strategy=s, budget=b, n_node_models=len(d), gcn_acc=d.correct.mean(),
                          flip_top=d.flip_top.mean(), flip_rand=d.flip_rand.mean(),
                          drop_top=d.drop_top.mean(), drop_rand=d.drop_rand.mean(),
                          drop_wilcoxon_p=wilcoxon(diff).pvalue if np.any(diff != 0) else np.nan,
                          flip_hop1=d.flip_hop1.mean(), drop_hop1=d.drop_hop1.mean(),
                          flip_occ=d.flip_occ.mean(), drop_occ=d.drop_occ.mean(), keep_occ=d.keep_occ.mean(),
                          drop_vs_occ_p=wilcoxon((per_node.drop_top - per_node.drop_occ).values).pvalue if np.any((per_node.drop_top - per_node.drop_occ).values != 0) else np.nan,
                          drop_vs_hop1_p=wilcoxon(diff1).pvalue if np.any(diff1 != 0) else np.nan,
                          keep_top=d.keep_top.mean(), keep_rand=d.keep_rand.mean(), keep_hop1=d.keep_hop1.mean(),
                          same_class_top=d.same_top.mean(), same_class_all=d.same_all.mean()))
    summ = pd.DataFrame(srows)
    summ.to_csv(os.path.join(a.out_dir, "explain_summary.csv"), index=False)

    # ---- stability
    st = []
    for strat in strategies:
        for b in budgets:
            for i in keep_nodes:
                m0, m1 = masks[(strat, b, 0, i)], masks_restart[(strat, b, i)]
                rho = spearmanr(m0, m1).statistic if np.ptp(m0) > 0 and np.ptp(m1) > 0 else np.nan
                st.append(dict(kind="same model, explainer restarted", strategy=strat, budget=b, node=int(nodes[i]),
                               jaccard=_jaccard(np.argsort(-m0, kind="stable")[:a.k_edges], np.argsort(-m1, kind="stable")[:a.k_edges]),
                               chance=_chance_jaccard(a.k_edges, len(m0)), spearman=rho))
            if a.train_seeds >= 2:
                for i in keep_nodes:
                    m0, m1 = masks[(strat, b, 0, i)], masks[(strat, b, 1, i)]
                    E = len(m0)
                    rho = spearmanr(m0, m1).statistic if np.ptp(m0) > 0 and np.ptp(m1) > 0 else np.nan
                    st.append(dict(kind="between training seeds", strategy=strat, budget=b, node=int(nodes[i]),
                                   jaccard=_jaccard(np.argsort(-m0, kind="stable")[:a.k_edges],
                                                    np.argsort(-m1, kind="stable")[:a.k_edges]),
                                   chance=_chance_jaccard(a.k_edges, E), spearman=rho))
        for b0, b1 in zip(budgets[:-1], budgets[1:]):
            for i in keep_nodes:
                m0, m1 = masks[(strat, b0, 0, i)], masks[(strat, b1, 0, i)]
                rho = spearmanr(m0, m1).statistic if np.ptp(m0) > 0 and np.ptp(m1) > 0 else np.nan
                st.append(dict(kind="between label budgets", strategy=strat, budget=f"{b0}->{b1}", node=int(nodes[i]),
                               jaccard=_jaccard(np.argsort(-m0, kind="stable")[:a.k_edges],
                                                np.argsort(-m1, kind="stable")[:a.k_edges]),
                               chance=_chance_jaccard(a.k_edges, len(m0)), spearman=rho))
    for label, M in (("occlusion", masks_occ), ("integrated gradients", masks_ig)):
      for strat in strategies:  # same two comparisons for the deterministic rankings
          for b in budgets:
              if a.train_seeds >= 2:
                  for i in keep_nodes:
                      m0, m1 = M[(strat, b, 0, i)], M[(strat, b, 1, i)]
                      rho = spearmanr(m0, m1).statistic if np.ptp(m0) > 0 and np.ptp(m1) > 0 else np.nan
                      st.append(dict(kind=f"{label}: between training seeds", strategy=strat, budget=b, node=int(nodes[i]),
                                     jaccard=_jaccard(np.argsort(-m0, kind="stable")[:a.k_edges], np.argsort(-m1, kind="stable")[:a.k_edges]),
                                     chance=_chance_jaccard(a.k_edges, len(m0)), spearman=rho))
          for b0, b1 in zip(budgets[:-1], budgets[1:]):
              for i in keep_nodes:
                  m0, m1 = M[(strat, b0, 0, i)], M[(strat, b1, 0, i)]
                  rho = spearmanr(m0, m1).statistic if np.ptp(m0) > 0 and np.ptp(m1) > 0 else np.nan
                  st.append(dict(kind=f"{label}: between label budgets", strategy=strat, budget=f"{b0}->{b1}", node=int(nodes[i]),
                                 jaccard=_jaccard(np.argsort(-m0, kind="stable")[:a.k_edges], np.argsort(-m1, kind="stable")[:a.k_edges]),
                                 chance=_chance_jaccard(a.k_edges, len(m0)), spearman=rho))
    st_df = pd.DataFrame(st)
    st_df.to_csv(os.path.join(a.out_dir, "explain_stability_nodes.csv"), index=False)
    stab = st_df.groupby(["kind", "strategy", "budget"], sort=False)[["jaccard", "chance", "spearman"]].mean().reset_index()
    stab.to_csv(os.path.join(a.out_dir, "explain_stability.csv"), index=False)

    # ---- figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for s, d in summ.groupby("strategy"):
        ax[0].plot(d.budget, d.flip_top, "o-", label=f"{s}: top-{a.k_edges} edges")
        ax[0].plot(d.budget, d.flip_rand, "o--", label=f"{s}: random edges")
        ax[0].plot(d.budget, d.flip_hop1, "o:", label=f"{s}: 1-hop edges")
        ax[0].plot(d.budget, d.flip_occ, "s-.", label=f"{s}: occlusion")
        ax[1].plot(d.budget, d.drop_top, "o-", label=f"{s}: top-{a.k_edges}")
        ax[1].plot(d.budget, d.drop_rand, "o--", label=f"{s}: random")
        ax[2].plot(d.budget, d.same_class_top, "o-", label=f"{s}: top-{a.k_edges}")
        ax[2].plot(d.budget, d.same_class_all, "o--", label=f"{s}: all edges")
    for x_, t_, yl in zip(ax, ["Prediction flips after removing edges", "Drop in predicted-class probability",
                               "Same-class neighbours among edges"], ["flip rate", "probability drop", "share"]):
        x_.set_xscale("log"); x_.set_xlabel("labeled nodes (log scale)"); x_.set_ylabel(yl); x_.set_title(t_, fontsize=10)
        x_.grid(alpha=0.3); x_.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "explain_fidelity.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    lab = [f"{r.strategy}\n{r.kind.replace('between ', '')}\n{r.budget}" for r in stab.itertuples()]
    xs = np.arange(len(stab))
    ax.bar(xs - 0.2, stab.jaccard, 0.4, label="observed top-k overlap (Jaccard)")
    ax.bar(xs + 0.2, stab.chance, 0.4, label="expected by chance")
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=6); ax.set_ylabel("Jaccard overlap")
    ax.set_title("Explanation stability"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "explain_stability.png"), dpi=160); plt.close(fig)

    print(f"done in {(time.time() - t0) / 60:.1f} min; wrote results to {a.out_dir}")
    return summ, stab


if __name__ == "__main__":
    explain_main()
