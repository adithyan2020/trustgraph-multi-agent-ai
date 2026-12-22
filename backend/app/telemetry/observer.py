from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np

from app.models.schemas import AgentTraceStep


class TelemetryCollector:
    """In-memory OpenTelemetry-style observability store for agent traces and latency SLAs."""

    def __init__(self) -> None:
        self.request_latencies_ms: List[float] = []
        self.node_latencies_ms: Dict[str, List[float]] = defaultdict(list)
        self.total_tokens: int = 0
        self.policy_passes: int = 0
        self.total_requests: int = 0

    def record_run(self, total_ms: float, trace: List[AgentTraceStep], passed_policy: bool) -> None:
        self.total_requests += 1
        self.request_latencies_ms.append(total_ms)
        if passed_policy:
            self.policy_passes += 1
        for step in trace:
            self.node_latencies_ms[step.node_name].append(step.duration_ms)
            self.total_tokens += step.tokens_used

    def snapshot(self) -> Dict[str, object]:
        arr = np.array(self.request_latencies_ms, dtype=np.float64)
        node_stats = {}
        for node, vals in self.node_latencies_ms.items():
            na = np.array(vals, dtype=np.float64)
            node_stats[node] = {
                "calls": len(vals),
                "mean_ms": round(float(np.mean(na)), 3),
                "p95_ms": round(float(np.percentile(na, 95)), 3),
            }

        return {
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "policy_pass_rate": round(self.policy_passes / max(1, self.total_requests), 4),
            "p50_latency_ms": round(float(np.percentile(arr, 50)), 3) if len(arr) else 0.0,
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 3) if len(arr) else 0.0,
            "p99_latency_ms": round(float(np.percentile(arr, 99)), 3) if len(arr) else 0.0,
            "nodes": node_stats,
        }
