from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import itertools
import random
import re
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
except ImportError as exc:  # pragma: no cover
    raise ImportError("Missing dependency: mlxtend. Install it before running this script.") from exc


FIGURE_DPI = 300


@dataclass
class PipelineResult:
    raw_data: pd.DataFrame
    column_profile: pd.DataFrame
    rules: pd.DataFrame
    edge_list: pd.DataFrame
    graph: nx.DiGraph
    node_map: pd.DataFrame
    topology_metrics: pd.DataFrame
    topology_distribution: pd.DataFrame
    node_importance: pd.DataFrame
    edge_importance: pd.DataFrame
    rank_similarity: pd.DataFrame
    node_attack: pd.DataFrame
    edge_attack: pd.DataFrame
    node_connectivity: pd.DataFrame
    edge_connectivity: pd.DataFrame
    figure_paths: list[Path]


def apply_plot_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "legend.fontsize": 12,
            "figure.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
        }
    )


def load_data(data_path: str | Path, sheet_name: int | str = 0) -> pd.DataFrame:
    return pd.read_excel(Path(data_path), sheet_name=sheet_name).dropna(axis=1, how="all")


def preprocess_data(
    data: pd.DataFrame,
    drop_columns: Iterable[str] | None = None,
    keep_columns: Iterable[str] | None = None,
    filters: dict[str, Iterable[object]] | None = None,
) -> pd.DataFrame:
    df = data.copy()
    if drop_columns:
        removable = [column for column in drop_columns if column in df.columns]
        df = df.drop(columns=removable)
    if keep_columns:
        selected = [column for column in keep_columns if column in df.columns]
        df = df.loc[:, selected]
    if filters:
        for column, values in filters.items():
            if column in df.columns:
                df = df[df[column].isin(list(values))]
    return df.reset_index(drop=True)


def profile_columns(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in data.columns:
        value_ratio = data[column].value_counts(dropna=False, normalize=True)
        rows.append(
            {
                "column": column,
                "unique_values": int(data[column].nunique(dropna=True)),
                "top_value": value_ratio.index[0] if not value_ratio.empty else np.nan,
                "top_ratio": float(value_ratio.iloc[0]) if not value_ratio.empty else np.nan,
                "top3_ratio": float(value_ratio.iloc[:3].sum()) if not value_ratio.empty else np.nan,
                "is_constant": bool(data[column].nunique(dropna=True) <= 1),
            }
        )
    return pd.DataFrame(rows)


def to_transactions(data: pd.DataFrame) -> list[list[str]]:
    transactions: list[list[str]] = []
    for _, row in data.iterrows():
        transaction: list[str] = []
        for column, value in row.items():
            if pd.notna(value):
                transaction.append(f"{column}={value}")
        transactions.append(transaction)
    return transactions


def mine_association_rules(
    data: pd.DataFrame,
    min_support: float = 0.10,
    min_confidence: float = 0.40,
    max_len: int = 2,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    transactions = to_transactions(data)
    encoder = TransactionEncoder()
    encoded = encoder.fit(transactions).transform(transactions)
    transaction_df = pd.DataFrame(encoded, columns=encoder.columns_)
    frequent_items = apriori(
        transaction_df,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    if frequent_items.empty:
        return pd.DataFrame(
            columns=[
                "antecedents",
                "consequents",
                "antecedent support",
                "consequent support",
                "support",
                "confidence",
                "lift",
                "representativity",
                "leverage",
                "conviction",
                "zhangs_metric",
                "jaccard",
                "certainty",
                "kulczynski",
            ]
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        rules = association_rules(frequent_items, metric="lift", min_threshold=min_lift)
    rules = rules[(rules["confidence"] >= min_confidence) & (rules["leverage"] > 0)]
    if min_lift >= 1.0:
        # 显式施加 lift 下限（含等号，lift >= min_lift），默认 1.0 时也执行
        rules = rules[rules["lift"] >= min_lift]
    return rules.sort_values(["confidence", "lift", "support"], ascending=False).reset_index(drop=True)


def _single_item(itemset: object) -> str:
    if isinstance(itemset, (set, frozenset, list, tuple)):
        values = [str(item) for item in itemset]
        if len(values) != 1:
            raise ValueError("Expected singleton itemset for edge construction.")
        return values[0]
    return str(itemset)


def rules_to_edge_list(rules: pd.DataFrame, weight_col: str = "confidence") -> pd.DataFrame:
    """把规则聚合成边。weight_col 可设为 "confidence"（默认）或 "lift"，
    用于 R2-22 要求的替代边权敏感性分析。"""
    if rules.empty:
        return pd.DataFrame(columns=["source", "target", "weight", "support", "lift", "rule_count"])
    edge_list = pd.DataFrame(
        {
            "source_item": rules["antecedents"].map(_single_item),
            "target_item": rules["consequents"].map(_single_item),
            "confidence": rules["confidence"].astype(float),
            "support": rules["support"].astype(float),
            "lift": rules["lift"].astype(float),
        }
    )
    edge_list["source"] = edge_list["source_item"].str.split("=", n=1).str[0]
    edge_list["target"] = edge_list["target_item"].str.split("=", n=1).str[0]
    edge_list = edge_list[edge_list["source"] != edge_list["target"]]
    wcol = weight_col if weight_col in ("confidence", "lift") else "confidence"
    return (
        edge_list.groupby(["source", "target"], as_index=False)
        .agg(
            weight=(wcol, "max"),
            support=("support", "max"),
            lift=("lift", "max"),
            rule_count=("confidence", "size"),
        )
        .sort_values(["weight", "rule_count", "lift"], ascending=False)
        .reset_index(drop=True)
    )


def build_graph(edge_list: pd.DataFrame, nodes: Iterable[str]) -> nx.DiGraph:
    graph = nx.from_pandas_edgelist(
        edge_list,
        source="source",
        target="target",
        edge_attr=["weight", "support", "lift", "rule_count"],
        create_using=nx.DiGraph(),
    )
    graph.add_nodes_from(list(nodes))
    return graph


def ordered_nodes(graph: nx.DiGraph) -> list[str]:
    return sorted(graph.nodes())


def build_node_map(nodes: Iterable[str]) -> pd.DataFrame:
    nodes = list(nodes)
    return pd.DataFrame(
        {
            "node_id": np.arange(1, len(nodes) + 1),
            "factor_code": nodes,
            "node": nodes,
        }
    )


def build_label_maps(node_map: pd.DataFrame) -> tuple[dict[str, int], dict[int, str]]:
    node_to_id = dict(zip(node_map["node"], node_map["node_id"]))
    id_to_node = dict(zip(node_map["node_id"], node_map["node"]))
    return node_to_id, id_to_node


def in_strength(graph: nx.DiGraph) -> dict[str, float]:
    return {
        node: sum(data.get("weight", 0.0) for _, _, data in graph.in_edges(node, data=True))
        for node in graph.nodes()
    }


def out_strength(graph: nx.DiGraph) -> dict[str, float]:
    return {
        node: sum(data.get("weight", 0.0) for _, _, data in graph.out_edges(node, data=True))
        for node in graph.nodes()
    }


def in_degree_dict(graph: nx.DiGraph) -> dict[str, int]:
    return {node: graph.in_degree(node) for node in graph.nodes()}


def out_degree_dict(graph: nx.DiGraph) -> dict[str, int]:
    return {node: graph.out_degree(node) for node in graph.nodes()}


def total_degree_dict(graph: nx.DiGraph) -> dict[str, int]:
    return {node: graph.degree(node) for node in graph.nodes()}


def total_strength_dict(graph: nx.DiGraph) -> dict[str, float]:
    in_s = in_strength(graph)
    out_s = out_strength(graph)
    return {node: in_s[node] + out_s[node] for node in graph.nodes()}


def average_path_on_largest_component(graph: nx.DiGraph) -> float:
    if graph.number_of_nodes() <= 1:
        return 0.0
    weak_graph = graph.to_undirected()
    if weak_graph.number_of_edges() == 0:
        return 0.0
    largest_nodes = max(nx.connected_components(weak_graph), key=len)
    component = weak_graph.subgraph(largest_nodes).copy()
    if component.number_of_nodes() <= 1:
        return 0.0
    return float(nx.average_shortest_path_length(component))


def transitivity_of_graph(graph: nx.DiGraph) -> float:
    return float(nx.transitivity(graph.to_undirected()))


def average_clustering_of_graph(graph: nx.DiGraph) -> float:
    return float(nx.average_clustering(graph.to_undirected()))


def topology_distribution(graph: nx.DiGraph, node_map: pd.DataFrame) -> pd.DataFrame:
    betweenness = nx.betweenness_centrality(graph)
    closeness = nx.closeness_centrality(graph)
    in_s = in_strength(graph)
    out_s = out_strength(graph)
    in_d = in_degree_dict(graph)
    out_d = out_degree_dict(graph)
    total_d = total_degree_dict(graph)
    total_s = total_strength_dict(graph)
    df = node_map.copy()
    df["total_degree"] = df["node"].map(total_d)
    df["in_degree"] = df["node"].map(in_d)
    df["out_degree"] = df["node"].map(out_d)
    df["total_strength"] = df["node"].map(total_s)
    df["in_strength"] = df["node"].map(in_s)
    df["out_strength"] = df["node"].map(out_s)
    df["betweenness"] = df["node"].map(betweenness)
    df["closeness"] = df["node"].map(closeness)
    return df.fillna(0.0)


def network_connectivity_tables(graph: nx.DiGraph, node_map: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    node_to_id, _ = build_label_maps(node_map)
    node_to_code = dict(zip(node_map["node"], node_map["factor_code"]))
    total_s = total_strength_dict(graph)
    node_rows = []
    for node in ordered_nodes(graph):
        predecessors = sorted(graph.predecessors(node))
        successors = sorted(graph.successors(node))
        node_rows.append(
            {
                "node_id": node_to_id[node],
                "factor_code": node_to_code[node],
                "in_degree": graph.in_degree(node),
                "out_degree": graph.out_degree(node),
                "total_degree": graph.degree(node),
                "in_strength": sum(float(data.get("weight", 0.0)) for _, _, data in graph.in_edges(node, data=True)),
                "out_strength": sum(float(data.get("weight", 0.0)) for _, _, data in graph.out_edges(node, data=True)),
                "total_strength": total_s[node],
                "incoming_from": ",".join(node_to_code[item] for item in predecessors),
                "outgoing_to": ",".join(node_to_code[item] for item in successors),
            }
        )
    edge_rows = []
    for source, target, data in graph.edges(data=True):
        edge_rows.append(
            {
                "source_id": node_to_id[source],
                "source_code": node_to_code[source],
                "target_id": node_to_id[target],
                "target_code": node_to_code[target],
                "source_out_degree": graph.out_degree(source),
                "target_in_degree": graph.in_degree(target),
                "source_out_strength": sum(float(item.get("weight", 0.0)) for _, _, item in graph.out_edges(source, data=True)),
                "target_in_strength": sum(float(item.get("weight", 0.0)) for _, _, item in graph.in_edges(target, data=True)),
                "weight": float(data.get("weight", 0.0)),
                "support": float(data.get("support", 0.0)),
                "lift": float(data.get("lift", 0.0)),
                "rule_count": float(data.get("rule_count", 0.0)),
            }
        )
    node_df = pd.DataFrame(node_rows).sort_values(["node_id"]).reset_index(drop=True)
    edge_df = pd.DataFrame(edge_rows).sort_values(["weight", "rule_count"], ascending=False).reset_index(drop=True)
    return node_df, edge_df


def compare_with_random_networks(graph: nx.DiGraph, simulations: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = graph.number_of_nodes()
    m = graph.number_of_edges()
    random_metrics: list[tuple[float, float, float]] = []
    for _ in range(simulations):
        random_state = int(rng.integers(0, 1_000_000_000))
        random_graph = nx.gnm_random_graph(n=n, m=m, seed=random_state, directed=True)
        random_metrics.append(
            (
                average_clustering_of_graph(random_graph),
                average_path_on_largest_component(random_graph),
                transitivity_of_graph(random_graph),
            )
        )
    random_array = np.array(random_metrics, dtype=float)
    avg_degree = 2 * m / n if n else 0.0
    return pd.DataFrame(
        [
            ("real_network", n, m, avg_degree, average_clustering_of_graph(graph), average_path_on_largest_component(graph), transitivity_of_graph(graph)),
            (
                "random_network_mean",
                n,
                m,
                avg_degree,
                float(np.nanmean(random_array[:, 0])) if len(random_array) else 0.0,
                float(np.nanmean(random_array[:, 1])) if len(random_array) else 0.0,
                float(np.nanmean(random_array[:, 2])) if len(random_array) else 0.0,
            ),
        ],
        columns=["network", "node_count", "edge_count", "average_degree", "average_clustering", "average_shortest_path_length", "transitivity"],
    )


def transition_probability_matrix(graph: nx.DiGraph, m: float) -> tuple[np.ndarray, list[str]]:
    nodes = ordered_nodes(graph)
    node_index = {node: idx for idx, node in enumerate(nodes)}
    size = len(nodes)
    matrix = np.zeros((size + 1, size + 1), dtype=float)
    matrix[:, size] = 1.0
    for source, target, data in graph.edges(data=True):
        matrix[node_index[source], node_index[target]] = data.get("weight", 1.0)
    indegree = in_degree_dict(graph)
    for node, idx in node_index.items():
        matrix[size, idx] = indegree[node] ** m
    matrix[size, size] = 0.0
    return matrix, nodes


def wlr_rank(graph: nx.DiGraph, m: float = 1.0, max_iter: int = 100) -> list[tuple[str, float]]:
    matrix, nodes = transition_probability_matrix(graph, m=m)
    row_sum = matrix.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    current = np.ones(len(nodes) + 1, dtype=float)
    for _ in range(max_iter):
        previous = current.copy()
        current = previous @ (matrix / row_sum[:, None])
        if np.linalg.norm(current - previous, ord=2) < 1e-12:
            break
    scores = {node: float(current[idx] + current[len(nodes)] / max(len(nodes), 1)) for idx, node in enumerate(nodes)}
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def mutual_information_matrix(graph: nx.DiGraph, use_degree: bool = False) -> tuple[np.ndarray, list[str]]:
    nodes = ordered_nodes(graph)
    size = len(nodes)
    matrix = np.zeros((size, size), dtype=float)
    indegree = in_degree_dict(graph)
    outdegree = out_degree_dict(graph)
    instrength = in_strength(graph)
    outstrength = out_strength(graph)
    for i, source in enumerate(nodes):
        reachable = nx.single_source_shortest_path(graph, source=source)
        for j, target in enumerate(nodes):
            if i == j or target not in reachable:
                continue
            base = np.log(max(outstrength[source], 1e-12) / max(instrength[target], 1e-12))
            if use_degree:
                base = (base + np.log(max(outdegree[source], 1) / max(indegree[target], 1))) / 2
            matrix[i, j] = base
    return matrix, nodes


def information_rank(graph: nx.DiGraph) -> list[tuple[str, float]]:
    matrix, nodes = mutual_information_matrix(graph, use_degree=False)
    scores = {node: float(matrix[idx, :].sum() - matrix[:, idx].sum()) for idx, node in enumerate(nodes)}
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def information_rank2(graph: nx.DiGraph) -> list[tuple[str, float]]:
    matrix, nodes = mutual_information_matrix(graph, use_degree=True)
    scores = {node: float(matrix[idx, :].sum() - matrix[:, idx].sum()) for idx, node in enumerate(nodes)}
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def normalize_scores(score_map: dict[str, float], epsilon: float = 1e-12) -> dict[str, float]:
    values = np.array(list(score_map.values()), dtype=float)
    if values.size == 0:
        return {}
    min_value = float(values.min())
    max_value = float(values.max())
    if abs(max_value - min_value) < epsilon:
        return {node: 1.0 for node in score_map}
    return {node: (value - min_value + epsilon) / (max_value - min_value + epsilon) for node, value in score_map.items()}


def mi_wlr_rank(graph: nx.DiGraph, m: float = 1.0, max_iter: int = 100) -> list[tuple[str, float]]:
    mi_scores = dict(information_rank(graph))
    wlr_scores = dict(wlr_rank(graph, m=m, max_iter=max_iter))
    mi_normalized = normalize_scores(mi_scores)
    wlr_normalized = normalize_scores(wlr_scores)
    final_scores = {node: float(np.sqrt(mi_normalized[node] * wlr_normalized[node])) for node in graph.nodes()}
    return sorted(final_scores.items(), key=lambda item: item[1], reverse=True)


def topsis_rank(graph: nx.DiGraph) -> list[tuple[str, float]]:
    nodes = ordered_nodes(graph)
    degree = nx.degree_centrality(graph)
    closeness = nx.closeness_centrality(graph)
    betweenness = nx.betweenness_centrality(graph)
    matrix = np.column_stack(
        [
            [degree[node] for node in nodes],
            [closeness[node] for node in nodes],
            [betweenness[node] for node in nodes],
        ]
    ).astype(float)
    norm = np.sqrt((matrix**2).sum(axis=0))
    norm[norm == 0] = 1.0
    normalized = matrix / norm
    weights = np.full(normalized.shape[1], 1 / normalized.shape[1])
    weighted = normalized * weights
    positive = weighted.max(axis=0)
    negative = weighted.min(axis=0)
    d_pos = np.linalg.norm(weighted - positive, axis=1)
    d_neg = np.linalg.norm(weighted - negative, axis=1)
    closeness_score = d_neg / np.maximum(d_pos + d_neg, 1e-12)
    return sorted(dict(zip(nodes, closeness_score.tolist())).items(), key=lambda item: item[1], reverse=True)


def hits_rank(graph: nx.DiGraph, max_iter: int = 1000, tol: float = 1e-8) -> list[tuple[str, float]]:
    if graph.number_of_edges() == 0:
        return [(node, 0.0) for node in ordered_nodes(graph)]
    try:
        hubs, authorities = nx.hits(graph, max_iter=max_iter, tol=tol, normalized=True)
    except (nx.PowerIterationFailedConvergence, ZeroDivisionError):
        return [(node, 0.0) for node in ordered_nodes(graph)]
    scores = {node: float(max((hubs[node] + authorities[node]) / 2, 0.0)) for node in graph.nodes()}
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def pagerank_rank(graph: nx.DiGraph, alpha: float = 0.5, max_iter: int = 100) -> list[tuple[str, float]]:
    if graph.number_of_nodes() == 0:
        return []
    scores = nx.pagerank(graph, alpha=alpha, max_iter=max_iter, weight="weight")
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def node_importance_table(
    graph: nx.DiGraph,
    node_map: pd.DataFrame,
) -> tuple[pd.DataFrame, list[tuple[str, float]], list[tuple[str, float]], list[tuple[str, float]], list[tuple[str, float]], list[tuple[str, float]], list[tuple[str, float]]]:
    info_scores = information_rank(graph)
    wlr_scores = wlr_rank(graph)
    mi_wlr_scores = mi_wlr_rank(graph)
    topsis_scores = topsis_rank(graph)
    hits_scores = hits_rank(graph)
    pagerank_scores = pagerank_rank(graph)
    info2_scores = information_rank2(graph)
    node_to_id, _ = build_label_maps(node_map)
    factor_code_map = dict(zip(node_map["node"], node_map["factor_code"]))
    table = pd.DataFrame(info_scores, columns=["node", "information_score"])
    table["node_id"] = table["node"].map(node_to_id)
    table["factor_code"] = table["node"].map(factor_code_map)
    table["WLR"] = table["node"].map(dict(wlr_scores))
    table["MI_WLR"] = table["node"].map(dict(mi_wlr_scores))
    table["TOPSIS"] = table["node"].map(dict(topsis_scores))
    table["HITS"] = table["node"].map(dict(hits_scores))
    table["PageRank"] = table["node"].map(dict(pagerank_scores))
    table["Information2"] = table["node"].map(dict(info2_scores))
    table = table[["node_id", "factor_code", "node", "information_score", "WLR", "MI_WLR", "TOPSIS", "HITS", "PageRank", "Information2"]]
    table = table.sort_values("information_score", ascending=False).reset_index(drop=True)
    return table, info_scores, wlr_scores, mi_wlr_scores, topsis_scores, hits_scores, pagerank_scores


def edge_importance_table(graph: nx.DiGraph, node_map: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    node_to_id, _ = build_label_maps(node_map)
    node_to_code = dict(zip(node_map["node"], node_map["factor_code"]))
    edge_betweenness = nx.edge_betweenness_centrality(graph, weight=None)
    rows = []
    for (source, target), score in sorted(edge_betweenness.items(), key=lambda item: item[1], reverse=True):
        rows.append(
            {
                "source_id": node_to_id[source],
                "source_code": node_to_code[source],
                "source": source,
                "target_id": node_to_id[target],
                "target_code": node_to_code[target],
                "target": target,
                "edge_betweenness": score,
                "weight": graph[source][target].get("weight", np.nan),
                "rule_count": graph[source][target].get("rule_count", np.nan),
            }
        )
    return pd.DataFrame(rows).head(top_n)


def spearman_like_coefficient(rank_a: list[tuple[str, float]], rank_b: list[tuple[str, float]]) -> float:
    common_nodes = [node for node, _ in rank_a if node in dict(rank_b)]
    n = len(common_nodes)
    if n < 2:
        return 0.0
    pos_a = {node: idx + 1 for idx, node in enumerate(common_nodes)}
    pos_b = {node: idx + 1 for idx, (node, _) in enumerate(rank_b)}
    diff_square_sum = sum((pos_a[node] - pos_b[node]) ** 2 for node in common_nodes)
    return 1 - 6 * diff_square_sum / (n**3 - n)


def kendall_tau_coefficient(rank_a: list[tuple[str, float]], rank_b: list[tuple[str, float]]) -> float:
    """并列校正的 Kendall tau-b，直接作用于得分向量（与论文中报告的秩相关一致）。"""
    from scipy.stats import kendalltau

    score_a = dict(rank_a)
    score_b = dict(rank_b)
    common_nodes = [node for node, _ in rank_a if node in score_b]
    if len(common_nodes) < 3:
        return float("nan")
    result = kendalltau([score_a[n] for n in common_nodes],
                        [score_b[n] for n in common_nodes])
    return float(result.statistic)


def rank_agreement_table(
    rank_methods: list[tuple[str, list[tuple[str, float]]]],
    top_k: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """六种排名的正式一致性检验：Kendall's W（含 χ²、df、p）与两两 τ／前十重合。

    rank_methods 为 [(方法名, [(节点, 得分), ...]), ...]。
    返回 (summary, pairwise)：summary 为单行汇总，pairwise 为两两比较明细。
    """
    from scipy.stats import chi2 as chi2_dist
    from scipy.stats import kendalltau, spearmanr

    names = [n for n, _ in rank_methods]
    score_maps = {n: dict(s) for n, s in rank_methods}
    common = sorted(set.intersection(*(set(m) for m in score_maps.values()))) if score_maps else []
    k, n = len(names), len(common)
    if n < 2 or k < 2:
        return pd.DataFrame(), pd.DataFrame()

    # 平均秩（并列取平均），并累计并列校正项 Σ(t³ − t)
    ranks = np.zeros((n, k), dtype=float)
    tie_sum = 0.0
    for j, name in enumerate(names):
        vals = np.array([score_maps[name][x] for x in common], dtype=float)
        order = np.argsort(vals, kind="mergesort")
        r = np.empty(n, dtype=float)
        r[order] = np.arange(1, n + 1, dtype=float)
        sorted_vals = vals[order]
        i = 0
        while i < n:
            j2 = i
            while j2 + 1 < n and sorted_vals[j2 + 1] == sorted_vals[i]:
                j2 += 1
            if j2 > i:
                r[order[i:j2 + 1]] = (i + 1 + j2 + 1) / 2.0
                t = j2 - i + 1
                tie_sum += t ** 3 - t
            i = j2 + 1
        ranks[:, j] = r

    rank_sums = ranks.sum(axis=1)
    S = float(((rank_sums - rank_sums.mean()) ** 2).sum())
    denom = k ** 2 * (n ** 3 - n) - k * tie_sum
    W = 12.0 * S / denom if denom > 0 else float("nan")
    chi2_value = k * (n - 1) * W
    df = n - 1
    p_value = float(chi2_dist.sf(chi2_value, df))

    top_sets = {
        name: set(x for x, _ in sorted(score_maps[name].items(), key=lambda t: -t[1])[:top_k])
        for name in names
    }
    rows = []
    taus = []
    for (name_a, _), (name_b, _) in itertools.combinations(rank_methods, 2):
        vec_a = [score_maps[name_a][x] for x in common]
        vec_b = [score_maps[name_b][x] for x in common]
        tau = float(kendalltau(vec_a, vec_b).statistic)
        rho = float(spearmanr(vec_a, vec_b).statistic)
        overlap = len(top_sets[name_a] & top_sets[name_b])
        taus.append(tau)
        rows.append(
            {
                "method_a": name_a,
                "method_b": name_b,
                "kendall_tau": round(tau, 6),
                "spearman_rank": round(rho, 6),
                "top%d_overlap" % top_k: overlap,
            }
        )

    taus_sorted = sorted(taus)
    mid = len(taus_sorted) // 2
    median_tau = (taus_sorted[mid] if len(taus_sorted) % 2
                  else (taus_sorted[mid - 1] + taus_sorted[mid]) / 2.0)
    summary = pd.DataFrame(
        [
            {
                "kendall_W": round(W, 6),
                "chi_square": round(chi2_value, 4),
                "df": df,
                "p_value": p_value,
                "n_nodes": n,
                "n_methods": k,
                "n_pairs": len(rows),
                "tau_min": round(min(taus), 6),
                "tau_median": round(median_tau, 6),
                "tau_max": round(max(taus), 6),
                "top%d_overlap_min" % top_k: min(r["top%d_overlap" % top_k] for r in rows),
                "top%d_overlap_max" % top_k: max(r["top%d_overlap" % top_k] for r in rows),
                "top%d_all_identical" % top_k: int(
                    all(r["top%d_overlap" % top_k] == top_k for r in rows)
                ),
            }
        ]
    )
    return summary, pd.DataFrame(rows)


def reachable_ratio(reference_graph: nx.DiGraph, current_graph: nx.DiGraph) -> float:
    nodes = ordered_nodes(reference_graph)
    if len(nodes) <= 1:
        return 0.0
    index = {node: idx for idx, node in enumerate(nodes)}
    matrix = np.zeros((len(nodes), len(nodes)), dtype=float)
    for source in current_graph.nodes():
        path = nx.single_source_shortest_path(current_graph, source=source)
        source_idx = index[source]
        for target in path:
            matrix[source_idx, index[target]] = 1.0
    np.fill_diagonal(matrix, 0.0)
    return float(matrix.sum())


def largest_weak_component_ratio(reference_graph: nx.DiGraph, current_graph: nx.DiGraph) -> float:
    total_nodes = max(reference_graph.number_of_nodes(), 1)
    if current_graph.number_of_nodes() == 0:
        return 0.0
    weak_graph = current_graph.to_undirected()
    largest_nodes = max(nx.connected_components(weak_graph), key=len)
    return len(largest_nodes) / total_nodes


def node_attack_curves(
    graph: nx.DiGraph,
    information_scores: list[tuple[str, float]],
    wlr_scores: list[tuple[str, float]],
    mi_wlr_scores: list[tuple[str, float]],
    topsis_scores: list[tuple[str, float]],
    hits_scores: list[tuple[str, float]],
    pagerank_scores: list[tuple[str, float]],
    random_trials: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    nodes = ordered_nodes(graph)
    base = reachable_ratio(graph, graph) or 1.0
    random_generator = random.Random(seed)
    random_curves: list[list[float]] = []
    for _ in range(random_trials):
        attacked = graph.copy()
        shuffled_nodes = nodes.copy()
        random_generator.shuffle(shuffled_nodes)
        trial_curve = [1.0]
        for node in shuffled_nodes:
            if node in attacked:
                attacked.remove_node(node)
            trial_curve.append(reachable_ratio(graph, attacked) / base)
        random_curves.append(trial_curve)
    _rc = np.array(random_curves, dtype=float)
    random_values = _rc.mean(axis=0).tolist()
    random_low = np.quantile(_rc, 0.025, axis=0).tolist()
    random_high = np.quantile(_rc, 0.975, axis=0).tolist()

    def deliberate(ranking: list[tuple[str, float]]) -> list[float]:
        attacked = graph.copy()
        values = [1.0]
        for node, _ in ranking:
            if node in attacked:
                attacked.remove_node(node)
            values.append(reachable_ratio(graph, attacked) / base)
        return values

    return pd.DataFrame(
        {
            "removed_nodes": np.arange(len(nodes) + 1),
            "Random": random_values,
            "Random_low": random_low,
            "Random_high": random_high,
            "Information": deliberate(information_scores),
            "WLR": deliberate(wlr_scores),
            "MI-WLR": deliberate(mi_wlr_scores),
            "TOPSIS": deliberate(topsis_scores),
            "HITS": deliberate(hits_scores),
            "PageRank": deliberate(pagerank_scores),
        }
    )


def edge_attack_curves(graph: nx.DiGraph, random_trials: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    edges = list(graph.edges())
    base_reachability = reachable_ratio(graph, graph) or 1.0
    edge_betweenness = sorted(nx.edge_betweenness_centrality(graph, weight=None).items(), key=lambda item: item[1], reverse=True)
    random_values: list[float] = []
    random_low: list[float] = []
    random_high: list[float] = []
    deliberate_values: list[float] = [1.0]
    deliberate_paths: list[float] = [average_path_on_largest_component(graph)]
    for removed_count in range(len(edges) + 1):
        ratios = []
        for _ in range(random_trials):
            attacked = graph.copy()
            if removed_count > 0 and edges:
                removed_edges = rng.choice(np.arange(len(edges)), size=removed_count, replace=False)
                attacked.remove_edges_from([edges[idx] for idx in removed_edges.tolist()])
            ratios.append(reachable_ratio(graph, attacked) / base_reachability)
        random_values.append(float(np.mean(ratios)))
        random_low.append(float(np.quantile(ratios, 0.025)))
        random_high.append(float(np.quantile(ratios, 0.975)))
    attacked = graph.copy()
    for edge, _ in edge_betweenness:
        if attacked.has_edge(*edge):
            attacked.remove_edge(*edge)
        deliberate_values.append(reachable_ratio(graph, attacked) / base_reachability)
        deliberate_paths.append(average_path_on_largest_component(attacked) if attacked.number_of_edges() else 0.0)
    return pd.DataFrame(
        {
            "removed_edges": np.arange(len(edges) + 1),
            "Random": random_values,
            "Random_low": random_low,
            "Random_high": random_high,
            "Deliberate": deliberate_values,
            "Deliberate_avg_path": deliberate_paths,
        }
    )


# =====================================================================
# 新增：关联规则的显著性与多重检验校正
#   回应 R2-13（置换/统计检验，不能只凭 lift>1 断言"非随机共现"）
#   回应 R3-31（候选规则数量庞大，需置换检验 / FDR 控制 / 稳定性分析）
# 说明：本节只新增输出，不改变已有的规则集、网络与拓扑指标。
# =====================================================================

def _looks_like_state_codes(columns: Iterable[str]) -> bool:
    return all(re.fullmatch(r"[A-Z]{2}\d+", str(c)) for c in columns)


def _build_rif_state_arrays(data: pd.DataFrame):
    """整成 {RIF: 长度 N 的数组}，元素 = 该记录在该 RIF 上的状态键（字符串），缺省为 None。

    兼容两种输入格式：
      1) 状态编码列（如 CC5、AA0）：RIF 由前两位字母推断；
      2) RIF 名作列（如 'Crew deviation'）：RIF 即列名。
    """
    n = len(data)
    cols = [str(c) for c in data.columns]
    code_like = _looks_like_state_codes(cols)
    out: dict[str, np.ndarray] = {}
    if code_like:
        groups: dict[str, list[str]] = {}
        for c in cols:
            groups.setdefault(c[:2], []).append(c)
        for rif, members in groups.items():
            arr = np.full(n, None, dtype=object)
            for c in members:
                mask = data[c].notna().to_numpy()
                arr[mask] = c
            out[rif] = arr
    else:
        for c in cols:
            arr = np.full(n, None, dtype=object)
            mask = data[c].notna().to_numpy()
            arr[mask] = data[c].astype(str).to_numpy()[mask]
            out[c] = arr
    return out, code_like


def _parse_rule_item(item: str, code_like: bool):
    """把规则中的项解析为 (RIF 键, 状态键)。"""
    if code_like:
        code = item.split("=", 1)[0]
        return code[:2], code
    col, val = item.split("=", 1)
    return col, val


def _bh_fdr(pvals, alpha: float = 0.05) -> np.ndarray:
    """Benjamini–Hochberg 校正后的 q 值。"""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def rule_significance(
    data: pd.DataFrame,
    rules: pd.DataFrame,
    trials: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """对每条规则做置换检验与 Fisher 精确检验，并给出 BH-FDR 校正结果。

    零假设：两个状态在各自边际分布下相互独立。
    置换方式：**按 RIF 独立打乱状态序列**（保持每个变量的边际分布与同一变量内
    状态的互斥性，只破坏变量之间的关联），重算规则联合计数得到零分布。
    经验 p 值 = (1 + #{零分布 >= 观测}) / (1 + trials)。
    """
    if rules is None or len(rules) == 0:
        return pd.DataFrame()

    rif_states, code_like = _build_rif_state_arrays(data)
    n = len(data)

    # 规则 -> (rifA, stateA, rifB, stateB)
    parsed = []
    for _, r in rules.iterrows():
        a = list(r["antecedents"])[0]
        b = list(r["consequents"])[0]
        rif_a, st_a = _parse_rule_item(str(a), code_like)
        rif_b, st_b = _parse_rule_item(str(b), code_like)
        parsed.append((rif_a, st_a, rif_b, st_b))

    # 各 RIF 状态序列整数化：0 表示缺省，状态从 1 开始
    codes: dict[str, np.ndarray] = {}
    state_to_code: dict[str, dict[str, int]] = {}
    for rif, arr in rif_states.items():
        mapping: dict[str, int] = {}
        ints = np.zeros(n, dtype=np.int32)
        for i, v in enumerate(arr):
            if v is None:
                continue
            if v not in mapping:
                mapping[v] = len(mapping) + 1
            ints[i] = mapping[v]
        codes[rif] = ints
        state_to_code[rif] = mapping

    # 观测计数
    obs = np.empty(len(parsed), dtype=np.int64)
    nA = np.empty(len(parsed), dtype=np.int64)
    nB = np.empty(len(parsed), dtype=np.int64)
    for k, (rif_a, st_a, rif_b, st_b) in enumerate(parsed):
        ca = state_to_code[rif_a].get(st_a, -1)
        cb = state_to_code[rif_b].get(st_b, -1)
        a_arr, b_arr = codes[rif_a], codes[rif_b]
        mask_a = a_arr == ca
        mask_b = b_arr == cb
        obs[k] = int(np.sum(mask_a & mask_b))
        nA[k] = int(np.sum(mask_a))
        nB[k] = int(np.sum(mask_b))

    # 需要计算的 (rifA, rifB) 组合
    pairs = sorted({(p[0], p[2]) for p in parsed})
    pair_index = {pr: i for i, pr in enumerate(pairs)}
    rule_pair = np.array([pair_index[(p[0], p[2])] for p in parsed], dtype=np.int32)

    # 置换
    rng = np.random.default_rng(seed)
    null = np.zeros((trials, len(parsed)), dtype=np.int32)
    for t in range(trials):
        shuffled = {rif: rng.permutation(codes[rif]) for rif in codes}
        for pi, (rif_a, rif_b) in enumerate(pairs):
            ka = int(shuffled[rif_a].max()) + 1 if shuffled[rif_a].size else 1
            kb = int(shuffled[rif_b].max()) + 1 if shuffled[rif_b].size else 1
            combined = shuffled[rif_a].astype(np.int64) * kb + shuffled[rif_b].astype(np.int64)
            bc = np.bincount(combined, minlength=ka * kb)
            sel = np.where(rule_pair == pi)[0]
            for k in sel:
                rif_a_k, st_a_k, rif_b_k, st_b_k = parsed[k]
                ca = state_to_code[rif_a_k].get(st_a_k, -1)
                cb = state_to_code[rif_b_k].get(st_b_k, -1)
                if ca < 0 or cb < 0:
                    null[t, k] = 0
                else:
                    null[t, k] = bc[ca * kb + cb]

    p_perm = (1.0 + (null >= obs[None, :]).sum(axis=0)) / (1.0 + trials)

    # Fisher 精确检验（单尾，正关联）
    p_fisher = np.full(len(parsed), np.nan)
    try:
        from scipy.stats import fisher_exact

        for k in range(len(parsed)):
            a11 = int(obs[k])
            a12 = int(nA[k] - obs[k])
            a21 = int(nB[k] - obs[k])
            a22 = int(n - nA[k] - nB[k] + obs[k])
            if min(a11, a12, a21, a22) < 0:
                continue
            p_fisher[k] = float(fisher_exact([[a11, a12], [a21, a22]],
                                             alternative="greater")[1])
    except Exception:
        pass

    q_perm = _bh_fdr(p_perm, alpha=alpha)

    out = pd.DataFrame(
        {
            "No": np.arange(1, len(parsed) + 1),
            "antecedent": rules["antecedents"].map(lambda s: list(s)[0]).to_numpy(),
            "consequent": rules["consequents"].map(lambda s: list(s)[0]).to_numpy(),
            "case_count": obs,
            "support": rules["support"].to_numpy(),
            "confidence": rules["confidence"].to_numpy(),
            "lift": rules["lift"].to_numpy(),
            "n_antecedent": nA,
            "n_consequent": nB,
            "expected_count": np.round(nA * nB / n, 2),
            "p_permutation": np.round(p_perm, 6),
            "p_fisher": np.round(p_fisher, 6),
            "q_BH_permutation": np.round(q_perm, 6),
            "significant_perm_005": p_perm < alpha,
            "significant_fdr_005": q_perm < alpha,
        }
    )
    return out.sort_values("p_permutation").reset_index(drop=True)


# =====================================================================
# 新增：阈值敏感性与替代边权敏感性
#   回应 R2-16（节点排名与稳健性结论对 ARM 阈值的敏感性）
#   回应 R2-22（网络指标与前几名节点在不同阈值与不同边权下的敏感性表）
# 说明：本节的输出全部另存为新文件，不改变 169 规则 / 48 节点 / 169 边的基线结果。
# =====================================================================

DEFAULT_SUPPORTS = (0.10, 0.12, 0.15, 0.20)
DEFAULT_CONFIDENCES = (0.30, 0.35, 0.40, 0.50, 0.60)


def _grid_metrics(graph: nx.DiGraph) -> dict:
    """网络层面的四项指标（与表 3 同口径）。"""
    if graph is None or graph.number_of_edges() == 0:
        return dict(avg_clustering=np.nan, avg_path_length=np.nan, transitivity=np.nan)
    return dict(
        avg_clustering=round(average_clustering_of_graph(graph), 3),
        avg_path_length=round(average_path_on_largest_component(graph), 3),
        transitivity=round(transitivity_of_graph(graph), 3),
    )


def _top_nodes_by_strength(graph: nx.DiGraph, k: int = 10) -> list[str]:
    if graph is None or graph.number_of_edges() == 0:
        return []
    ts = total_strength_dict(graph)
    return [n for n, _ in sorted(ts.items(), key=lambda x: x[1], reverse=True)[:k]]


def _grid_network(clean_data: pd.DataFrame, min_support: float, min_confidence: float,
                  max_len: int, weight_col: str = "confidence", min_lift: float = 1.0):
    """在给定阈值下重建规则与网络；节点只取规则端点（与论文的 48 个状态一致）。"""
    rules = mine_association_rules(clean_data, min_support=min_support,
                                   min_confidence=min_confidence, max_len=max_len,
                                   min_lift=min_lift)
    if rules.empty:
        return rules, None, None
    edge_list = rules_to_edge_list(rules, weight_col=weight_col)
    if edge_list.empty:
        return rules, edge_list, None
    nodes = sorted(set(edge_list["source"]) | set(edge_list["target"]))
    graph = build_graph(edge_list, nodes=nodes)
    return rules, edge_list, graph


def threshold_sensitivity(clean_data: pd.DataFrame,
                          supports: Iterable[float] = DEFAULT_SUPPORTS,
                          confidences: Iterable[float] = DEFAULT_CONFIDENCES,
                          max_len: int = 2, baseline: tuple[float, float] = (0.10, 0.40),
                          top_k: int = 10) -> pd.DataFrame:
    """R2-16 / R2-22：在 support x confidence 网格上重建网络并比较网络指标与排名前 k 节点。"""
    _, _, g0 = _grid_network(clean_data, baseline[0], baseline[1], max_len)
    base_top = _top_nodes_by_strength(g0, top_k)
    rows = []
    for s in supports:
        for c in confidences:
            rules, edge_list, graph = _grid_network(clean_data, s, c, max_len)
            is_base = abs(s - baseline[0]) < 1e-9 and abs(c - baseline[1]) < 1e-9
            if graph is None:
                rows.append(dict(min_support=s, min_confidence=c, rules=0, nodes=0, edges=0,
                                 avg_clustering=np.nan, avg_path_length=np.nan,
                                 transitivity=np.nan, top10_overlap=0, top10="",
                                 is_baseline=is_base))
                continue
            met = _grid_metrics(graph)
            top = _top_nodes_by_strength(graph, top_k)
            rows.append(dict(
                min_support=s, min_confidence=c, rules=int(len(rules)),
                nodes=int(graph.number_of_nodes()), edges=int(graph.number_of_edges()),
                avg_clustering=met["avg_clustering"],
                avg_path_length=met["avg_path_length"],
                transitivity=met["transitivity"],
                top10_overlap=len(set(top) & set(base_top)),
                top10=";".join(top),
                is_baseline=is_base,
            ))
    return pd.DataFrame(rows)


def edge_weight_sensitivity(clean_data: pd.DataFrame, min_support: float = 0.10,
                            min_confidence: float = 0.40, max_len: int = 2,
                            top_k: int = 10) -> pd.DataFrame:
    """R2-22：比较 confidence 与 lift 两种边权定义下的网络与排名前 k 节点。"""
    rows, tops = [], {}
    for w in ("confidence", "lift"):
        rules, edge_list, graph = _grid_network(clean_data, min_support, min_confidence,
                                                max_len, weight_col=w)
        if graph is None:
            rows.append(dict(edge_weight=w, rules=0, nodes=0, edges=0,
                             avg_clustering=np.nan, avg_path_length=np.nan,
                             transitivity=np.nan, top10="", overlap_vs_confidence=0))
            tops[w] = []
            continue
        met = _grid_metrics(graph)
        top = _top_nodes_by_strength(graph, top_k)
        tops[w] = top
        rows.append(dict(edge_weight=w, rules=int(len(rules)),
                         nodes=int(graph.number_of_nodes()),
                         edges=int(graph.number_of_edges()), **met,
                         top10=";".join(top), overlap_vs_confidence=0))
    base = set(tops.get("confidence", []))
    for r in rows:
        r["overlap_vs_confidence"] = len(set(r["top10"].split(";") if r["top10"] else []) & base)
    return pd.DataFrame(rows)


def threshold_robustness(clean_data: pd.DataFrame,
                         settings: Iterable[tuple[float, float]] | None = None,
                         max_len: int = 2, random_trials: int = 200,
                         checkpoints: Iterable[int] = (5, 10, 20),
                         seed: int = 42) -> pd.DataFrame:
    """R2-16 的 robustness 部分：若干阈值下比较随机攻击与按总强度排序的刻意攻击。"""
    if settings is None:
        settings = [(0.10, 0.40), (0.12, 0.40), (0.15, 0.40)]
    rows = []
    for s, c in settings:
        _, _, graph = _grid_network(clean_data, s, c, max_len)
        if graph is None:
            continue
        ts = total_strength_dict(graph)
        nodes = sorted(graph.nodes())
        base = reachable_ratio(graph, graph) or 1.0

        rng = random.Random(seed)
        curves = []
        for _ in range(random_trials):
            attacked = graph.copy()
            order = nodes.copy()
            rng.shuffle(order)
            cur = [1.0]
            for nd in order:
                if nd in attacked:
                    attacked.remove_node(nd)
                cur.append(reachable_ratio(graph, attacked) / base)
            curves.append(cur)
        rand_mean = np.mean(np.array(curves, dtype=float), axis=0)

        attacked = graph.copy()
        delib = [1.0]
        for nd, _ in sorted(ts.items(), key=lambda x: -x[1]):
            if nd in attacked:
                attacked.remove_node(nd)
            delib.append(reachable_ratio(graph, attacked) / base)

        for k in checkpoints:
            if k < len(rand_mean) and k < len(delib):
                rows.append(dict(min_support=s, min_confidence=c, removed_nodes=int(k),
                                 nodes=int(graph.number_of_nodes()),
                                 edges=int(graph.number_of_edges()),
                                 random=round(float(rand_mean[k]), 3),
                                 deliberate_strength=round(float(delib[k]), 3)))
    return pd.DataFrame(rows)


def lift_sensitivity(clean_data: pd.DataFrame, min_support: float = 0.10,
                     min_confidence: float = 0.40, max_len: int = 2,
                     lifts: Iterable[float] = (1.0, 1.05, 1.10, 1.20, 1.50),
                     top_k: int = 10) -> pd.DataFrame:
    """R3-53：在 support / confidence 固定下，考察 lift 阈值对规则数、网络规模、
    关键节点与中心性排名的影响。排名口径给出两种：总强度与 TOPSIS。"""
    from scipy.stats import kendalltau

    def _rankings(g):
        """返回 (总强度 Top-k, TOPSIS Top-k, TOPSIS 分数字典)。"""
        ts = total_strength_dict(g)
        top_ts = [n for n, _ in sorted(ts.items(), key=lambda x: x[1], reverse=True)[:top_k]]
        try:
            node_map = build_node_map(sorted(g.nodes()))
            table, *_ = node_importance_table(g, node_map)
            tops = dict(zip(table["node"], table["TOPSIS"]))
            top_tp = [n for n, _ in sorted(tops.items(), key=lambda x: x[1], reverse=True)[:top_k]]
        except Exception:
            tops, top_tp = {}, []
        return top_ts, top_tp, tops

    _, _, g0 = _grid_network(clean_data, min_support, min_confidence, max_len)
    base_ts, base_tp, base_tops = _rankings(g0) if g0 is not None else ([], [], {})

    rows = []
    for lf in lifts:
        rules, edge_list, graph = _grid_network(clean_data, min_support, min_confidence,
                                                max_len, min_lift=lf)
        is_base = abs(lf - 1.0) < 1e-9
        if graph is None:
            rows.append(dict(min_lift=lf, rules=0, states=0, edges=0,
                             avg_clustering=np.nan, avg_path_length=np.nan,
                             transitivity=np.nan, top10_strength_overlap=0,
                             top10_topsis_overlap=0, kendall_tau_topsis=np.nan,
                             is_baseline=is_base))
            continue
        met = _grid_metrics(graph)
        top_ts, top_tp, tops = _rankings(graph)
        common = [n for n in tops if n in base_tops]
        tau = (round(float(kendalltau([tops[n] for n in common],
                                      [base_tops[n] for n in common]).statistic), 3)
               if len(common) > 2 else np.nan)
        if is_base:
            tau = 1.0
        rows.append(dict(
            min_lift=lf, rules=int(len(rules)),
            states=int(graph.number_of_nodes()), edges=int(graph.number_of_edges()),
            avg_clustering=met["avg_clustering"],
            avg_path_length=met["avg_path_length"],
            transitivity=met["transitivity"],
            top10_strength_overlap=len(set(top_ts) & set(base_ts)),
            top10_topsis_overlap=len(set(top_tp) & set(base_tp)),
            kendall_tau_topsis=tau,
            is_baseline=is_base,
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 新增：缺失值/Unknown 状态与 outcome 状态的敏感性分析（回应 R3-38）
# 做法：在**规则挖掘之前**剔除相应状态列（而不是在图上删节点，
#       因为删节点会人为改变剩余节点的度），重新走一遍
#       ARM → 网络 → 拓扑 → 排序 → 稳健性，并与基线比较。
# ---------------------------------------------------------------------

UNKNOWN_STATE_CODES = (
    "AC15", "AD9", "BC13", "CA11", "CB6", "DA4", "DB9", "DC6", "DD12", "DE4",
)
OUTCOME_STATE_PREFIXES = ("AA", "AB", "AC", "AD")


def missing_data_sensitivity(
    clean_data: pd.DataFrame,
    min_support: float = 0.10,
    min_confidence: float = 0.40,
    max_len: int = 2,
    random_networks: int = 200,
    attack_trials: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """剔除 Unknown 状态 / outcome 状态后重跑，并报告拓扑、排序一致性与稳健性。"""
    from scipy.stats import kendalltau

    columns = list(clean_data.columns)
    unknown_cols = [c for c in columns if c in UNKNOWN_STATE_CODES]
    outcome_cols = [c for c in columns if c[:2] in OUTCOME_STATE_PREFIXES]

    variants = [
        ("baseline", []),
        ("no_unknown", unknown_cols),
        ("no_outcome", outcome_cols),
        ("no_unknown_no_outcome", sorted(set(unknown_cols) | set(outcome_cols))),
    ]

    base_topsis: dict[str, float] = {}
    base_top10: set[str] = set()
    rows = []

    for name, dropped in variants:
        data = clean_data.drop(columns=dropped) if dropped else clean_data
        rules, edge_list, graph = _grid_network(data, min_support, min_confidence, max_len)
        if graph is None:
            rows.append(dict(variant=name, dropped_columns=len(dropped), rules=0,
                             nodes=0, edges=0))
            continue

        met = _grid_metrics(graph)
        topsis = dict(topsis_rank(graph))
        top10 = [n for n, _ in sorted(topsis.items(), key=lambda x: -x[1])[:10]]
        base_reach = reachable_ratio(graph, graph) or 1.0

        # 与零模型的比较（同一 G(n,m) 口径）
        rng = np.random.default_rng(seed)
        n, m_edges = graph.number_of_nodes(), graph.number_of_edges()
        null = {"avg_clustering": [], "avg_path_length": [], "transitivity": []}
        for _ in range(random_networks):
            rg = nx.gnm_random_graph(n=n, m=m_edges,
                                     seed=int(rng.integers(0, 1_000_000_000)), directed=True)
            null["avg_clustering"].append(average_clustering_of_graph(rg))
            null["avg_path_length"].append(average_path_on_largest_component(rg))
            null["transitivity"].append(transitivity_of_graph(rg))

        def _p(key):
            obs = met[key]
            v = np.array([x for x in null[key] if np.isfinite(x)], dtype=float)
            if v.size == 0 or not np.isfinite(obs):
                return np.nan
            return (1 + float((v >= obs).sum())) / (1 + v.size)

        def _sd(key):
            v = np.array([x for x in null[key] if np.isfinite(x)], dtype=float)
            return round(float(v.std(ddof=1)), 3) if v.size > 1 else np.nan

        def _q(key, q):
            v = np.array([x for x in null[key] if np.isfinite(x)], dtype=float)
            return round(float(np.quantile(v, q)), 3) if v.size else np.nan

        # 刻意攻击（按 TOPSIS 排序）与随机攻击
        attacked = graph.copy()
        delib = [1.0]
        for nd, _ in sorted(topsis.items(), key=lambda x: -x[1]):
            if nd in attacked:
                attacked.remove_node(nd)
            delib.append(reachable_ratio(graph, attacked) / base_reach)
        nodes_order = sorted(graph.nodes())
        curves = []
        rng2 = np.random.default_rng(seed)
        for _ in range(attack_trials):
            atk = graph.copy()
            order = nodes_order.copy()
            rng2.shuffle(order)
            cur = [1.0]
            for nd in order:
                if nd in atk:
                    atk.remove_node(nd)
                cur.append(reachable_ratio(graph, atk) / base_reach)
            curves.append(cur)
        rand_mean = np.mean(np.array(curves, dtype=float), axis=0)

        if name == "baseline":
            base_topsis = dict(topsis)
            base_top10 = set(top10)
            tau = 1.0
            overlap = len(top10)
        else:
            common = [x for x in topsis if x in base_topsis]
            tau = (round(float(kendalltau([topsis[x] for x in common],
                                          [base_topsis[x] for x in common]).statistic), 3)
                   if len(common) > 2 else np.nan)
            overlap = len(set(top10) & base_top10)

        rows.append(dict(
            variant=name, dropped_columns=len(dropped),
            rules=int(len(rules)), nodes=int(graph.number_of_nodes()),
            edges=int(graph.number_of_edges()),
            avg_clustering=met["avg_clustering"],
            null_clustering=round(float(np.nanmean(null["avg_clustering"])), 3),
            null_clustering_sd=_sd("avg_clustering"),
            null_clustering_q025=_q("avg_clustering", 0.025),
            null_clustering_q975=_q("avg_clustering", 0.975),
            clustering_p=round(float(_p("avg_clustering")), 4),
            avg_path_length=met["avg_path_length"],
            null_path_length=round(float(np.nanmean(null["avg_path_length"])), 3),
            null_path_length_sd=_sd("avg_path_length"),
            null_path_length_q025=_q("avg_path_length", 0.025),
            null_path_length_q975=_q("avg_path_length", 0.975),
            path_p=round(float(_p("avg_path_length")), 4),
            transitivity=met["transitivity"],
            null_transitivity=round(float(np.nanmean(null["transitivity"])), 3),
            null_transitivity_sd=_sd("transitivity"),
            null_transitivity_q025=_q("transitivity", 0.025),
            null_transitivity_q975=_q("transitivity", 0.975),
            transitivity_p=round(float(_p("transitivity")), 4),
            top10=";".join(top10),
            top10_overlap_with_baseline=overlap,
            kendall_tau_vs_baseline=tau,
            connectivity_after_5=round(float(delib[5]), 3) if len(delib) > 5 else np.nan,
            random_after_5=round(float(rand_mean[5]), 3) if len(rand_mean) > 5 else np.nan,
            connectivity_after_10=round(float(delib[10]), 3) if len(delib) > 10 else np.nan,
            random_after_10=round(float(rand_mean[10]), 3) if len(rand_mean) > 10 else np.nan,
        ))
    return pd.DataFrame(rows)


def rule_stability_analysis(
    clean_data: pd.DataFrame,
    rules: pd.DataFrame,
    trials: int = 1000,
    folds: int = 5,
    seed: int = 42,
    min_support: float = 0.10,
    min_confidence: float = 0.40,
    max_len: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """规则稳定性：bootstrap 置信区间与稳定性频率、二分样本复现、五折留出检验（R2-12/2-44/3-29/3-30）。"""
    if rules.empty:
        return pd.DataFrame(), pd.DataFrame()

    columns = list(clean_data.columns)
    presence = clean_data.notna().astype(float)
    M = presence.values
    n = M.shape[0]

    parsed = []
    for row in rules.itertuples(index=False):
        ant = _single_item(row.antecedents).split("=")[0]
        con = _single_item(row.consequents).split("=")[0]
        parsed.append((ant, con, float(row.support), float(row.confidence), float(row.lift)))

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.ones(n) / n, size=trials).astype(float)

    rows = []
    for ant, con, sup0, conf0, lift0 in parsed:
        ia, ib = columns.index(ant), columns.index(con)
        ja, jb = M[:, ia], M[:, ib]
        s_j = (weights @ (ja * jb)) / n
        s_a = (weights @ ja) / n
        s_b = (weights @ jb) / n
        with np.errstate(divide="ignore", invalid="ignore"):
            conf = np.where(s_a > 0, s_j / s_a, np.nan)
            lift = np.where(s_b > 0, conf / s_b, np.nan)
        ok = (s_j >= min_support) & (conf >= min_confidence) & (lift >= 1.0)
        rows.append(dict(
            rule="%s->%s" % (ant, con), antecedent=ant, consequent=con,
            support=round(sup0, 4), confidence=round(conf0, 4), lift=round(lift0, 4),
            support_ci_low=round(float(np.nanpercentile(s_j, 2.5)), 4),
            support_ci_high=round(float(np.nanpercentile(s_j, 97.5)), 4),
            confidence_ci_low=round(float(np.nanpercentile(conf, 2.5)), 4),
            confidence_ci_high=round(float(np.nanpercentile(conf, 97.5)), 4),
            lift_ci_low=round(float(np.nanpercentile(lift, 2.5)), 4),
            lift_ci_high=round(float(np.nanpercentile(lift, 97.5)), 4),
            bootstrap_stability=round(float(np.mean(ok)), 3),
        ))
    per_rule = pd.DataFrame(rows)

    half_sets = []
    perm = np.random.default_rng(seed + 1).permutation(n)
    for subset in (perm[: n // 2], perm[n // 2:]):
        sub = clean_data.iloc[np.sort(subset)].reset_index(drop=True)
        sub_rules, _, _ = _grid_network(sub, min_support, min_confidence, max_len)
        if sub_rules.empty:
            half_sets.append(set())
            continue
        half_sets.append({"%s->%s" % (_single_item(x.antecedents).split("=")[0],
                                      _single_item(x.consequents).split("=")[0])
                          for x in sub_rules.itertuples(index=False)})
    set_a, set_b = half_sets
    base = set(per_rule["rule"])

    fold_idx = np.array_split(np.random.default_rng(seed + 2).permutation(n), folds)
    rates = []
    for idx in fold_idx:
        Mte = presence.iloc[np.sort(idx)].values
        hit = 0
        for ant, con, *_ in parsed:
            ia, ib = columns.index(ant), columns.index(con)
            a_col, b_col = Mte[:, ia], Mte[:, ib]
            s_j = float(np.mean(a_col * b_col))
            s_a = float(np.mean(a_col))
            s_b = float(np.mean(b_col))
            conf = s_j / s_a if s_a > 0 else 0.0
            lift = conf / s_b if s_b > 0 else 0.0
            if s_j >= min_support and conf >= min_confidence and lift >= 1.0:
                hit += 1
        rates.append(hit / len(parsed))

    summary = pd.DataFrame(
        [
            ("retained_rules", len(per_rule)),
            ("bootstrap_trials", trials),
            ("median_stability", round(float(per_rule["bootstrap_stability"].median()), 3)),
            ("stable_ge_95", int((per_rule["bootstrap_stability"] >= 0.95).sum())),
            ("stable_ge_80", int((per_rule["bootstrap_stability"] >= 0.80).sum())),
            ("stable_ge_50", int((per_rule["bootstrap_stability"] >= 0.50).sum())),
            ("median_support_ci_width",
             round(float((per_rule["support_ci_high"] - per_rule["support_ci_low"]).median()), 3)),
            ("median_confidence_ci_width",
             round(float((per_rule["confidence_ci_high"] - per_rule["confidence_ci_low"]).median()), 3)),
            ("median_lift_ci_width",
             round(float((per_rule["lift_ci_high"] - per_rule["lift_ci_low"]).median()), 3)),
            ("split_half_rules_a", len(set_a)),
            ("split_half_rules_b", len(set_b)),
            ("split_half_common", len(base & set_a & set_b)),
            ("split_half_jaccard",
             round(len(set_a & set_b) / len(set_a | set_b), 3) if (set_a | set_b) else 0.0),
            ("fivefold_mean_reproduction", round(float(np.mean(rates)), 3)),
        ],
        columns=["metric", "value"],
    )
    return per_rule, summary


def save_figure(path: Path) -> list[Path]:
    png = path.with_suffix(".png")
    plt.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    return [png]


def save_csv_outputs(output_path: Path, outputs: list[tuple[str, pd.DataFrame]]) -> None:
    for filename, dataframe in outputs:
        dataframe.to_csv(output_path / filename, index=False, encoding="utf-8-sig")


def plot_rule_distribution(rules: pd.DataFrame, output_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7, 5))
    if rules.empty:
        ax.text(0.5, 0.5, "No valid rules", ha="center", va="center")
        ax.set_axis_off()
    else:
        scale = max(rules["lift"].max() - rules["lift"].min(), 1e-12)
        scatter = ax.scatter(
            rules["support"],
            rules["confidence"],
            c=rules["lift"],
            s=35 + 90 * (rules["lift"] - rules["lift"].min()) / scale,
            cmap="viridis",
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
        )
        ax.set_xlabel("Support")
        ax.set_ylabel("Confidence")
        colorbar = plt.colorbar(scatter, ax=ax, pad=0.02)
        colorbar.set_label("Lift")
    fig.tight_layout()
    return save_figure(output_dir / "01_figure_rule_distribution")


def plot_network_structure(graph: nx.DiGraph, node_map: pd.DataFrame, output_dir: Path) -> list[Path]:
    node_to_code = dict(zip(node_map["node"], node_map["factor_code"]))
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    pos = nx.spring_layout(graph, seed=42, k=1.25 / np.sqrt(max(graph.number_of_nodes(), 1)))
    node_sizes = [450 + 140 * graph.degree(node) for node in graph.nodes()]
    edge_widths = [1 + 6 * graph[source][target].get("weight", 0.0) for source, target in graph.edges()]
    nx.draw_networkx_edges(graph, pos, width=edge_widths, alpha=0.4, arrows=True, arrowsize=14, edge_color="#4C78A8", ax=ax)
    nx.draw_networkx_nodes(graph, pos, node_size=node_sizes, node_color="#D55E00", edgecolors="white", linewidths=0.8, ax=ax)
    nx.draw_networkx_labels(graph, pos, labels={node: node_to_code[node] for node in graph.nodes()}, font_size=12, ax=ax)
    ax.axis("off")
    fig.tight_layout()
    return save_figure(output_dir / "02_figure_network_structure")


def plot_degree_strength(topology: pd.DataFrame, output_dir: Path) -> list[Path]:
    focus = topology.sort_values(["node_id"]).copy()
    labels = focus["factor_code"].tolist()
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={"polar": True})
    degree_series = {
        "In-degree": ("in_degree", "#4C78A8"),
        "Out-degree": ("out_degree", "#F58518"),
        "Total degree": ("total_degree", "#54A24B"),
    }
    strength_series = {
        "In-strength": ("in_strength", "#B279A2"),
        "Out-strength": ("out_strength", "#E45756"),
        "Total strength": ("total_strength", "#72B7B2"),
    }
    for label, (column, color) in degree_series.items():
        values = focus[column].tolist() + [focus[column].iloc[0]]
        axes[0].plot(angles, values, color=color, linewidth=2.0, label=label)
        axes[0].fill(angles, values, color=color, alpha=0.08)
    for label, (column, color) in strength_series.items():
        values = focus[column].tolist() + [focus[column].iloc[0]]
        axes[1].plot(angles, values, color=color, linewidth=2.0, label=label)
        axes[1].fill(angles, values, color=color, alpha=0.08)
    for axis in axes:
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(angles[:-1])
        axis.set_xticklabels(labels)
        axis.set_rlabel_position(180)
        axis.tick_params(axis="x", pad=10)
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), frameon=False)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), frameon=False)
    fig.tight_layout()
    return save_figure(output_dir / "03_figure_degree_strength_radar")


def plot_centrality(topology: pd.DataFrame, output_dir: Path) -> list[Path]:
    centrality = topology.sort_values("betweenness", ascending=False).copy()
    x = np.arange(len(centrality))
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(x, centrality["betweenness"], marker="o", linewidth=2.0, color="#4C78A8", label="Betweenness")
    ax1.set_xlabel("Factor code")
    ax1.set_ylabel("Betweenness")
    ax1.set_xticks(x)
    ax1.set_xticklabels(centrality["factor_code"])
    ax2 = ax1.twinx()
    ax2.plot(x, centrality["closeness"], marker="s", linewidth=2.0, color="#F58518", label="Closeness")
    ax2.set_ylabel("Closeness")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right")
    fig.tight_layout()
    return save_figure(output_dir / "04_figure_centrality_dual_axis")


def plot_node_attack(node_attack: pd.DataFrame, output_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    if {"Random_low", "Random_high"}.issubset(node_attack.columns):
        ax.fill_between(node_attack["removed_nodes"], node_attack["Random_low"],
                        node_attack["Random_high"], color="#6C757D", alpha=0.20,
                        linewidth=0, label="Random (95% interval across 500 orders)")
    for column, color in [
        ("Random", "#6C757D"),
        ("Information", "#8C564B"),
        ("WLR", "#5B8FF9"),
        ("MI-WLR", "#CC79A7"),
        ("TOPSIS", "#4C78A8"),
        ("HITS", "#F58518"),
        ("PageRank", "#54A24B"),
    ]:
        label = "MI" if column == "Information" else "TOPSIS centrality" if column == "TOPSIS" else column
        ax.plot(node_attack["removed_nodes"], node_attack[column], label=label, linewidth=2.0, color=color)
    ax.set_xlabel("Number of removed nodes")
    ax.set_ylabel("Network robustness")
    ax.legend(frameon=False)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    return save_figure(output_dir / "05_figure_node_attack_comparison")


def plot_edge_attack(edge_attack: pd.DataFrame, output_dir: Path) -> list[Path]:
    fig, ax1 = plt.subplots(figsize=(7.5, 5))
    if {"Random_low", "Random_high"}.issubset(edge_attack.columns):
        ax1.fill_between(edge_attack["removed_edges"], edge_attack["Random_low"],
                         edge_attack["Random_high"], color="#6C757D", alpha=0.20,
                         linewidth=0, label="Random edge attack (95% interval)")
    ax1.plot(edge_attack["removed_edges"], edge_attack["Random"], label="Random edge attack", color="#6C757D", linewidth=2.0)
    ax1.plot(edge_attack["removed_edges"], edge_attack["Deliberate"], label="Deliberate edge attack", color="#D55E00", linewidth=2.0)
    ax1.set_xlabel("Number of removed edges")
    ax1.set_ylabel("Network robustness")
    ax1.set_ylim(bottom=0)
    ax2 = ax1.twinx()
    ax2.plot(edge_attack["removed_edges"], edge_attack["Deliberate_avg_path"], label="Average shortest path", color="#5B8FF9", linewidth=1.8, linestyle="--")
    ax2.set_ylabel("Average shortest path length")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right")
    fig.tight_layout()
    return save_figure(output_dir / "06_figure_edge_attack_comparison")


def generate_figures(
    rules: pd.DataFrame,
    graph: nx.DiGraph,
    node_map: pd.DataFrame,
    topology: pd.DataFrame,
    node_attack: pd.DataFrame,
    edge_attack: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    apply_plot_style()
    figure_paths: list[Path] = []
    figure_paths.extend(plot_rule_distribution(rules, output_dir))
    figure_paths.extend(plot_network_structure(graph, node_map, output_dir))
    figure_paths.extend(plot_degree_strength(topology, output_dir))
    figure_paths.extend(plot_centrality(topology, output_dir))
    figure_paths.extend(plot_node_attack(node_attack, output_dir))
    figure_paths.extend(plot_edge_attack(edge_attack, output_dir))
    return figure_paths


def run_pipeline(
    data_path: str | Path,
    output_dir: str | Path,
    sheet_name: int | str = 0,
    min_support: float = 0.10,
    min_confidence: float = 0.40,
    max_len: int = 2,
    drop_columns: Iterable[str] | None = None,
    keep_columns: Iterable[str] | None = None,
    filters: dict[str, Iterable[object]] | None = None,
    random_networks: int = 1000,
    random_attack_trials: int = 500,
    significance_trials: int = 2000,
    sensitivity: bool = False,
    sensitivity_supports: Iterable[float] = DEFAULT_SUPPORTS,
    sensitivity_confidences: Iterable[float] = DEFAULT_CONFIDENCES,
    sensitivity_attack_trials: int = 200,
    sensitivity_data_path: str | Path | None = None,
) -> PipelineResult:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    raw_excel = load_data(data_path=data_path, sheet_name=sheet_name)
    clean_data = preprocess_data(raw_excel, drop_columns=drop_columns, keep_columns=keep_columns, filters=filters)
    column_profile = profile_columns(clean_data)
    all_nodes = list(clean_data.columns)
    rules = mine_association_rules(clean_data, min_support=min_support, min_confidence=min_confidence, max_len=max_len)
    edge_list = rules_to_edge_list(rules)
    graph = build_graph(edge_list, nodes=all_nodes)
    node_map = build_node_map(all_nodes)
    topology = topology_distribution(graph, node_map)
    node_connectivity, edge_connectivity = network_connectivity_tables(graph, node_map)
    topology_metrics = compare_with_random_networks(graph, simulations=random_networks)
    node_importance, info_scores, wlr_scores, mi_wlr_scores, topsis_scores, hits_scores, pagerank_scores = node_importance_table(graph, node_map)
    edge_importance = edge_importance_table(graph, node_map)
    _rank_methods = [
        ("MI", information_rank2(graph)),
        ("WLR", wlr_scores),
        ("MI_WLR", mi_wlr_scores),
        ("TOPSIS", topsis_scores),
        ("HITS", hits_scores),
        ("PageRank", pagerank_scores),
    ]
    rank_similarity = pd.DataFrame(
        [
            (
                "%s_vs_%s" % (name_a, name_b),
                round(float(spearman_like_coefficient(scores_a, scores_b)), 6),
                round(kendall_tau_coefficient(scores_a, scores_b), 6),
            )
            for (name_a, scores_a), (name_b, scores_b)
            in itertools.combinations(_rank_methods, 2)
        ],
        columns=["comparison", "spearman_rank", "kendall_tau"],
    )
    # 新增：正式一致性检验（Kendall's W + χ²、df、p；两两 τ 与前十重合）
    rank_agreement, rank_pairwise = rank_agreement_table(_rank_methods, top_k=10)
    if not rank_agreement.empty:
        _ra = rank_agreement.iloc[0]
        print("[agreement] Kendall W=%.3f  chi2=%.1f  df=%d  p=%.3g  "
              "tau=%.3f-%.3f (median %.3f)  top10 overlap %d-%d"
              % (_ra["kendall_W"], _ra["chi_square"], int(_ra["df"]), _ra["p_value"],
                 _ra["tau_min"], _ra["tau_max"], _ra["tau_median"],
                 _ra["top10_overlap_min"], _ra["top10_overlap_max"]))
    node_attack = node_attack_curves(
        graph,
        information_scores=info_scores,
        wlr_scores=wlr_scores,
        mi_wlr_scores=mi_wlr_scores,
        topsis_scores=topsis_scores,
        hits_scores=hits_scores,
        pagerank_scores=pagerank_scores,
        random_trials=random_attack_trials,
    )
    edge_attack = edge_attack_curves(graph, random_trials=random_attack_trials)
    # 新增：规则显著性（置换检验 + Fisher 检验 + BH-FDR）
    rule_sig = rule_significance(clean_data, rules, trials=significance_trials)
    if not rule_sig.empty:
        n_raw = int((rule_sig["p_permutation"] < 0.05).sum())
        n_fdr = int(rule_sig["significant_fdr_005"].sum())
        print(f"[significance] rules={len(rule_sig)}  p<0.05: {n_raw}  FDR q<0.05: {n_fdr}")
    # 新增：规则稳定性（bootstrap 区间/稳定性频率、二分样本、五折留出）
    rule_stability, stability_summary = rule_stability_analysis(
        clean_data, rules, trials=1000, folds=5)
    if not stability_summary.empty:
        _s = dict(zip(stability_summary["metric"], stability_summary["value"]))
        print("[stability] rules=%s  median=%.3f  >=95%%: %s  >=80%%: %s  "
              "split-half common=%s  fivefold=%.3f"
              % (_s["retained_rules"], _s["median_stability"], _s["stable_ge_95"],
                 _s["stable_ge_80"], _s["split_half_common"],
                 _s["fivefold_mean_reproduction"]))
    # 新增：阈值敏感性与替代边权敏感性（R2-16 / R2-22），默认关闭
    sens_grid = pd.DataFrame()
    sens_weight = pd.DataFrame()
    sens_robust = pd.DataFrame()
    sens_lift = pd.DataFrame()
    sens_missing = pd.DataFrame()
    if sensitivity:
        # 敏感性分析应在"完整状态集合"上进行；否则低阈值下新进入的状态会被输入文件截断。
        sens_data = clean_data
        if sensitivity_data_path:
            sens_data = load_data(sensitivity_data_path, sheet_name=0)
            print("[sensitivity] using full state table: %d columns" % sens_data.shape[1])
        else:
            _lowest = min(list(sensitivity_supports)) if list(sensitivity_supports) else min_support
            if _lowest < min_support - 1e-12:
                print("[sensitivity] WARNING: the grid goes below the baseline support; node "
                      "counts there may be truncated by the input columns. Pass "
                      "--sensitivity-data with a table containing all coded states.")
        sens_grid = threshold_sensitivity(
            sens_data, supports=sensitivity_supports,
            confidences=sensitivity_confidences, max_len=max_len)
        sens_weight = edge_weight_sensitivity(
            sens_data, min_support=min_support, min_confidence=min_confidence,
            max_len=max_len)
        sens_robust = threshold_robustness(
            sens_data, max_len=max_len, random_trials=sensitivity_attack_trials)
        sens_lift = lift_sensitivity(
            sens_data, min_support=min_support, min_confidence=min_confidence,
            max_len=max_len)
        sens_missing = missing_data_sensitivity(
            clean_data, min_support=min_support, min_confidence=min_confidence,
            max_len=max_len, random_networks=200,
            attack_trials=sensitivity_attack_trials)
        if not sens_missing.empty:
            for _, row in sens_missing.iterrows():
                print("[missing] %-22s rules=%3d nodes=%2d edges=%3d "
                      "tau=%s overlap=%s"
                      % (row["variant"], int(row["rules"]), int(row["nodes"]),
                         int(row["edges"]), row.get("kendall_tau_vs_baseline"),
                         row.get("top10_overlap_with_baseline")))
        if not sens_grid.empty:
            print("[sensitivity] grid cells=%d  top10 overlap min=%d max=%d"
                  % (len(sens_grid), int(sens_grid["top10_overlap"].min()),
                     int(sens_grid["top10_overlap"].max())))
        if not sens_weight.empty:
            _ov = sens_weight[sens_weight["edge_weight"] == "lift"]
            if len(_ov):
                print("[sensitivity] confidence vs lift Top10 overlap = %d/10"
                      % int(_ov["overlap_vs_confidence"].iloc[0]))
    figure_paths = generate_figures(
        rules=rules,
        graph=graph,
        node_map=node_map,
        topology=topology,
        node_attack=node_attack,
        edge_attack=edge_attack,
        output_dir=output_path,
    )
    all_rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy() if not rules.empty else pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    if not all_rules.empty:
        all_rules["antecedents"] = all_rules["antecedents"].map(_single_item)
        all_rules["consequents"] = all_rules["consequents"].map(_single_item)
    save_csv_outputs(
        output_path,
        [
            ("01_table_factor_code_mapping.csv", node_map),
            ("02_table_column_profile_summary.csv", column_profile),
            ("03_table_all_association_rules.csv", all_rules),
            ("04_table_global_topology_metrics.csv", topology_metrics),
            ("05_table_node_importance_scores.csv", node_importance),
            ("06_table_edge_importance_scores.csv", edge_importance),
            ("07_table_network_node_connectivity.csv", node_connectivity),
            ("08_table_network_edge_connectivity.csv", edge_connectivity),
            ("09_data_full_association_rules.csv", rules),
            ("10_data_network_edge_list.csv", edge_list),
            ("11_data_node_topology_distribution.csv", topology),
            ("12_data_method_rank_similarity.csv", rank_similarity),
            ("23_table_rank_agreement.csv", rank_agreement),
            ("24_data_rank_pairwise.csv", rank_pairwise),
            ("13_data_node_attack_robustness.csv", node_attack),
            ("14_data_edge_attack_robustness.csv", edge_attack),
            ("15_table_rule_significance.csv", rule_sig),
            ("21_table_rule_stability.csv", rule_stability),
            ("22_table_stability_summary.csv", stability_summary),
        ],
    )
    if sensitivity:
        extra = []
        if not sens_grid.empty:
            extra.append(("16_table_threshold_sensitivity.csv", sens_grid))
        if not sens_weight.empty:
            extra.append(("17_table_edge_weight_sensitivity.csv", sens_weight))
        if not sens_robust.empty:
            extra.append(("18_table_threshold_robustness.csv", sens_robust))
        if not sens_lift.empty:
            extra.append(("19_table_lift_sensitivity.csv", sens_lift))
        if not sens_missing.empty:
            extra.append(("20_table_missing_data_sensitivity.csv", sens_missing))
        if extra:
            save_csv_outputs(output_path, extra)
    return PipelineResult(
        raw_data=clean_data,
        column_profile=column_profile,
        rules=rules,
        edge_list=edge_list,
        graph=graph,
        node_map=node_map,
        topology_metrics=topology_metrics,
        topology_distribution=topology,
        node_importance=node_importance,
        edge_importance=edge_importance,
        rank_similarity=rank_similarity,
        node_attack=node_attack,
        edge_attack=edge_attack,
        node_connectivity=node_connectivity,
        edge_connectivity=edge_connectivity,
        figure_paths=figure_paths,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Association-rule complex network analysis without cascading-failure modules.")
    parser.add_argument("--data", required=True, help="Excel data path.")
    parser.add_argument("--output-dir", required=True, help="Directory for figures and csv outputs.")
    parser.add_argument("--sheet-name", default=0, help="Sheet index or name. Default: 0.")
    parser.add_argument("--min-support", type=float, default=0.10, help="Minimum support for apriori.")
    parser.add_argument("--min-confidence", type=float, default=0.40, help="Minimum confidence for association rules.")
    parser.add_argument("--max-len", type=int, default=2, help="Maximum itemset length.")
    parser.add_argument("--drop-columns", nargs="*", default=None, help="Columns to drop before analysis.")
    parser.add_argument("--keep-columns", nargs="*", default=None, help="Columns to keep before analysis.")
    parser.add_argument("--random-networks", type=int, default=1000, help="Number of random networks for topology comparison.")
    parser.add_argument("--random-attack-trials", type=int, default=500, help="Number of random attack trials.")
    parser.add_argument("--significance-trials", type=int, default=2000, help="Number of permutations for rule significance testing.")
    parser.add_argument("--sensitivity", action="store_true", help="Run the threshold and edge-weight sensitivity analyses (R2-16, R2-22).")
    parser.add_argument("--sensitivity-data", default=None, help="Optional path to the full state-coded table used only for the sensitivity analyses.")
    parser.add_argument("--sensitivity-attack-trials", type=int, default=200, help="Monte Carlo trials per threshold in the robustness sensitivity check.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        sheet_name=args.sheet_name,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        max_len=args.max_len,
        drop_columns=args.drop_columns,
        keep_columns=args.keep_columns,
        random_networks=args.random_networks,
        random_attack_trials=args.random_attack_trials,
        significance_trials=args.significance_trials,
        sensitivity=args.sensitivity,
        sensitivity_attack_trials=args.sensitivity_attack_trials,
        sensitivity_data_path=args.sensitivity_data,
    )
    print(f"analysis_records: {len(result.raw_data)}")
    print(f"rules: {len(result.rules)}")
    print(f"nodes: {result.graph.number_of_nodes()}")
    print(f"edges: {result.graph.number_of_edges()}")
    print(f"figures: {len(result.figure_paths)}")


