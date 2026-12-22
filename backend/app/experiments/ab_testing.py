from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import stats


@dataclass
class ExperimentArmMetrics:
    latencies_ms: List[float] = field(default_factory=list)
    judge_scores: List[float] = field(default_factory=list)
    groundedness_scores: List[float] = field(default_factory=list)
    tokens_used: List[int] = field(default_factory=list)

    def record(
        self, latency_ms: float, judge_score: float, groundedness: float, tokens: int
    ) -> None:
        self.latencies_ms.append(latency_ms)
        self.judge_scores.append(judge_score)
        self.groundedness_scores.append(groundedness)
        self.tokens_used.append(tokens)


class ABTestingEngine:
    """
    Production A/B experimentation engine with sticky SHA-256 bucketing, Sample Ratio
    Mismatch (SRM) chi-square check, Welch's t-test, Mann-Whitney U test, Cohen's d
    effect size, 95% confidence intervals, and groundedness regression guardrails.
    """

    def __init__(
        self,
        experiment_name: str = "parallel_reflective_graph_v2",
        treatment_ratio: float = 0.50,
    ) -> None:
        self.experiment_name = experiment_name
        self.treatment_ratio = treatment_ratio
        self.arms: Dict[str, ExperimentArmMetrics] = {
            "control": ExperimentArmMetrics(),
            "treatment": ExperimentArmMetrics(),
        }

    def assign_variant(self, session_id: str, force_variant: Optional[str] = None) -> str:
        if force_variant in ("control", "treatment"):
            return force_variant
        digest = hashlib.sha256(
            f"{self.experiment_name}:{session_id}".encode("utf-8")
        ).digest()
        bucket = int.from_bytes(digest[:4], "big") / float(2**32)
        return "treatment" if bucket < self.treatment_ratio else "control"

    def record_outcome(
        self,
        variant: str,
        latency_ms: float,
        judge_score: float,
        groundedness: float = 0.0,
        tokens: int = 0,
    ) -> None:
        if variant not in self.arms:
            self.arms[variant] = ExperimentArmMetrics()
        self.arms[variant].record(latency_ms, judge_score, groundedness, tokens)

    @staticmethod
    def _cohens_d(a: np.ndarray, b: np.ndarray) -> Optional[float]:
        if len(a) < 2 or len(b) < 2:
            return None
        var_a = float(np.var(a, ddof=1))
        var_b = float(np.var(b, ddof=1))
        pooled = math.sqrt(
            ((len(a) - 1) * var_a + (len(b) - 1) * var_b) / max(1, len(a) + len(b) - 2)
        )
        if pooled < 1e-12:
            return 0.0
        return round((float(np.mean(a)) - float(np.mean(b))) / pooled, 4)

    @staticmethod
    def _mean_diff_ci95(ctrl: np.ndarray, trt: np.ndarray) -> Optional[List[float]]:
        if len(ctrl) < 2 or len(trt) < 2:
            return None
        diff = float(np.mean(ctrl) - np.mean(trt))
        se = math.sqrt(
            float(np.var(ctrl, ddof=1)) / len(ctrl) + float(np.var(trt, ddof=1)) / len(trt)
        )
        if se < 1e-12:
            return [round(diff, 3), round(diff, 3)]
        half = 1.96 * se
        return [round(diff - half, 3), round(diff + half, 3)]

    def _srm_check(self, n_ctrl: int, n_trt: int) -> Dict[str, object]:
        total = n_ctrl + n_trt
        if total < 10:
            return {"status": "insufficient_sample", "p_value": None, "healthy": True}
        exp_trt = total * self.treatment_ratio
        exp_ctrl = total * (1.0 - self.treatment_ratio)
        _, p_val = stats.chisquare([n_ctrl, n_trt], f_exp=[exp_ctrl, exp_trt])
        p_clean = round(float(p_val), 6) if not np.isnan(p_val) else 1.0
        healthy = p_clean >= 0.01
        return {
            "status": "healthy" if healthy else "srm_alert",
            "p_value": p_clean,
            "healthy": healthy,
        }

    def summary(self) -> Dict[str, object]:
        ctrl = self.arms["control"]
        trt = self.arms["treatment"]

        c_lat = np.array(ctrl.latencies_ms, dtype=np.float64)
        t_lat = np.array(trt.latencies_ms, dtype=np.float64)

        welch_p: Optional[float] = None
        mw_p: Optional[float] = None
        latency_reduction_pct: Optional[float] = None

        if len(c_lat) >= 2 and len(t_lat) >= 2:
            _, p_val = stats.ttest_ind(c_lat, t_lat, equal_var=False)
            welch_p = round(float(p_val), 6) if not np.isnan(p_val) else None
            try:
                _, u_p = stats.mannwhitneyu(c_lat, t_lat, alternative="two-sided")
                mw_p = round(float(u_p), 6) if not np.isnan(u_p) else None
            except ValueError:
                mw_p = None

        if len(c_lat) >= 1 and len(t_lat) >= 1 and float(np.mean(c_lat)) > 0:
            latency_reduction_pct = round(
                (1.0 - float(np.mean(t_lat)) / float(np.mean(c_lat))) * 100.0, 2
            )

        c_ground = float(np.mean(ctrl.groundedness_scores)) if ctrl.groundedness_scores else 0.0
        t_ground = float(np.mean(trt.groundedness_scores)) if trt.groundedness_scores else 0.0
        guardrail_ok = (len(trt.groundedness_scores) == 0) or (t_ground >= c_ground - 0.03)

        def arm_stats(arm: ExperimentArmMetrics, lat_arr: np.ndarray) -> Dict[str, float | int]:
            return {
                "n": len(arm.latencies_ms),
                "mean_latency_ms": round(float(np.mean(lat_arr)), 3) if len(lat_arr) else 0.0,
                "p50_latency_ms": round(float(np.percentile(lat_arr, 50)), 3) if len(lat_arr) else 0.0,
                "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 3) if len(lat_arr) else 0.0,
                "mean_judge_score": round(float(np.mean(arm.judge_scores)), 4)
                if arm.judge_scores
                else 0.0,
                "mean_groundedness": round(float(np.mean(arm.groundedness_scores)), 4)
                if arm.groundedness_scores
                else 0.0,
                "mean_tokens": round(float(np.mean(arm.tokens_used)), 1) if arm.tokens_used else 0.0,
            }

        return {
            "experiment": self.experiment_name,
            "control": arm_stats(ctrl, c_lat),
            "treatment": arm_stats(trt, t_lat),
            "latency_reduction_pct": latency_reduction_pct,
            "mean_diff_ci95_ms": self._mean_diff_ci95(c_lat, t_lat),
            "cohens_d": self._cohens_d(c_lat, t_lat),
            "welch_t_p_value": welch_p,
            "mann_whitney_p_value": mw_p,
            "srm_health": self._srm_check(len(ctrl.latencies_ms), len(trt.latencies_ms)),
            "groundedness_guardrail_passed": guardrail_ok,
        }
