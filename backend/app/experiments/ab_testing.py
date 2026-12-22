from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import stats


@dataclass
class ExperimentArmMetrics:
    latencies_ms: List[float] = field(default_factory=list)
    judge_scores: List[float] = field(default_factory=list)

    def record(self, latency_ms: float, judge_score: float) -> None:
        self.latencies_ms.append(latency_ms)
        self.judge_scores.append(judge_score)


class ABTestingEngine:
    """
    Deterministic hash-bucketed A/B experimentation engine with Welch's t-test
    significance tracking for verification pipeline variants.
    """

    def __init__(self, experiment_name: str = "parallel_reflective_v2", treatment_ratio: float = 0.5) -> None:
        self.experiment_name = experiment_name
        self.treatment_ratio = treatment_ratio
        self.arms: Dict[str, ExperimentArmMetrics] = {
            "control": ExperimentArmMetrics(),
            "treatment": ExperimentArmMetrics(),
        }

    def assign_variant(self, session_id: str, force_variant: Optional[str] = None) -> str:
        if force_variant in ("control", "treatment"):
            return force_variant
        digest = hashlib.sha256(f"{self.experiment_name}:{session_id}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") / float(2**32)
        return "treatment" if bucket < self.treatment_ratio else "control"

    def record_outcome(self, variant: str, latency_ms: float, judge_score: float) -> None:
        if variant not in self.arms:
            self.arms[variant] = ExperimentArmMetrics()
        self.arms[variant].record(latency_ms, judge_score)

    def summary(self) -> Dict[str, object]:
        ctrl = self.arms["control"]
        trt = self.arms["treatment"]

        ctrl_lat = np.array(ctrl.latencies_ms, dtype=np.float64)
        trt_lat = np.array(trt.latencies_ms, dtype=np.float64)

        p_value: Optional[float] = None
        latency_reduction_pct: Optional[float] = None

        if len(ctrl_lat) >= 2 and len(trt_lat) >= 2:
            _, p_val = stats.ttest_ind(ctrl_lat, trt_lat, equal_var=False)
            p_value = round(float(p_val), 6) if not np.isnan(p_val) else None

        if len(ctrl_lat) >= 1 and len(trt_lat) >= 1 and float(np.mean(ctrl_lat)) > 0:
            latency_reduction_pct = round(
                (1.0 - float(np.mean(trt_lat)) / float(np.mean(ctrl_lat))) * 100.0, 2
            )

        return {
            "experiment": self.experiment_name,
            "control": {
                "n": len(ctrl.latencies_ms),
                "mean_latency_ms": round(float(np.mean(ctrl_lat)), 3) if len(ctrl_lat) else 0.0,
                "mean_judge_score": round(float(np.mean(ctrl.judge_scores)), 4) if ctrl.judge_scores else 0.0,
            },
            "treatment": {
                "n": len(trt.latencies_ms),
                "mean_latency_ms": round(float(np.mean(trt_lat)), 3) if len(trt_lat) else 0.0,
                "mean_judge_score": round(float(np.mean(trt.judge_scores)), 4) if trt.judge_scores else 0.0,
            },
            "latency_reduction_pct": latency_reduction_pct,
            "welch_t_p_value": p_value,
        }
