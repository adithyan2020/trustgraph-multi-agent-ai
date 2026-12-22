from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np

from app.models.schemas import AgentTraceStep, VerdictLabel


class TelemetryCollector:
    """
    OpenTelemetry-style observability store tracking SLAs, per-node latency histograms,
    token/USD budgets, semantic cache hit rates, and Prometheus exposition metrics.
    """

    def __init__(self, sla_budget_ms: float = 1500.0) -> None:
        self.sla_budget_ms = sla_budget_ms
        self.request_latencies_ms: List[float] = []
        self.node_latencies_ms: Dict[str, List[float]] = defaultdict(list)
        self.verdict_counts: Dict[str, int] = defaultdict(int)
        self.total_tokens_in: int = 0
        self.total_tokens_out: int = 0
        self.total_cost_usd: float = 0.0
        self.policy_passes: int = 0
        self.cache_hits: int = 0
        self.sla_breaches: int = 0
        self.total_requests: int = 0

    def record_run(
        self,
        total_ms: float,
        trace: List[AgentTraceStep],
        passed_policy: bool,
        verdict: VerdictLabel,
        cache_hit: bool = False,
    ) -> None:
        self.total_requests += 1
        self.request_latencies_ms.append(total_ms)
        self.verdict_counts[verdict.value] += 1
        if passed_policy:
            self.policy_passes += 1
        if cache_hit:
            self.cache_hits += 1
        if total_ms > self.sla_budget_ms:
            self.sla_breaches += 1

        for step in trace:
            self.node_latencies_ms[step.node_name].append(step.duration_ms)
            self.total_tokens_in += step.tokens_in
            self.total_tokens_out += step.tokens_out
            self.total_cost_usd += step.estimated_cost_usd

    def snapshot(self) -> Dict[str, object]:
        arr = np.array(self.request_latencies_ms, dtype=np.float64)
        node_stats: Dict[str, Dict[str, float | int]] = {}
        for node, vals in self.node_latencies_ms.items():
            na = np.array(vals, dtype=np.float64)
            node_stats[node] = {
                "calls": len(vals),
                "mean_ms": round(float(np.mean(na)), 3),
                "p50_ms": round(float(np.percentile(na, 50)), 3),
                "p95_ms": round(float(np.percentile(na, 95)), 3),
            }

        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hits / max(1, self.total_requests), 4),
            "total_tokens": self.total_tokens_in + self.total_tokens_out,
            "total_tokens_in": self.total_tokens_in,
            "total_tokens_out": self.total_tokens_out,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "policy_pass_rate": round(self.policy_passes / max(1, self.total_requests), 4),
            "sla_breaches": self.sla_breaches,
            "p50_latency_ms": round(float(np.percentile(arr, 50)), 3) if len(arr) else 0.0,
            "p90_latency_ms": round(float(np.percentile(arr, 90)), 3) if len(arr) else 0.0,
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 3) if len(arr) else 0.0,
            "p99_latency_ms": round(float(np.percentile(arr, 99)), 3) if len(arr) else 0.0,
            "verdict_distribution": dict(self.verdict_counts),
            "nodes": node_stats,
        }

    def prometheus_metrics(self) -> str:
        snap = self.snapshot()
        lines = [
            "# HELP trustgraph_requests_total Total verification requests processed",
            "# TYPE trustgraph_requests_total counter",
            f"trustgraph_requests_total {snap['total_requests']}",
            "# HELP trustgraph_policy_pass_rate Responsible AI policy gate pass rate",
            "# TYPE trustgraph_policy_pass_rate gauge",
            f"trustgraph_policy_pass_rate {snap['policy_pass_rate']}",
            "# HELP trustgraph_latency_p95_ms Request p95 latency in milliseconds",
            "# TYPE trustgraph_latency_p95_ms gauge",
            f"trustgraph_latency_p95_ms {snap['p95_latency_ms']}",
            "# HELP trustgraph_tokens_total Total tokens processed across agent nodes",
            "# TYPE trustgraph_tokens_total counter",
            f"trustgraph_tokens_total {snap['total_tokens']}",
            "# HELP trustgraph_estimated_cost_usd_total Cumulative estimated LLM cost in USD",
            "# TYPE trustgraph_estimated_cost_usd_total counter",
            f"trustgraph_estimated_cost_usd_total {snap['total_cost_usd']}",
        ]
        for verdict, count in self.verdict_counts.items():
            lines.append(f'trustgraph_verdicts_total{{verdict="{verdict}"}} {count}')
        return "\n".join(lines) + "\n"
