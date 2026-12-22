import type {
  ABSummary,
  TelemetrySnapshot,
  VerificationResponse,
} from "../types/verification";

const API_BASE = "/api/v1";

export async function verifyClaimText(
  text: string,
  sessionId: string,
  forceVariant?: "control" | "treatment"
): Promise<VerificationResponse> {
  const res = await fetch(`${API_BASE}/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      text,
      top_k: 4,
      force_variant: forceVariant ?? null,
    }),
  });
  if (!res.ok) {
    throw new Error(`Verification request failed (${res.status})`);
  }
  return res.json();
}

export async function fetchABSummary(): Promise<ABSummary> {
  const res = await fetch(`${API_BASE}/ab-tests/summary`);
  if (!res.ok) {
    throw new Error("Failed to fetch A/B experiment summary");
  }
  return res.json();
}

export async function fetchTelemetry(): Promise<TelemetrySnapshot> {
  const res = await fetch(`${API_BASE}/telemetry`);
  if (!res.ok) {
    throw new Error("Failed to fetch telemetry snapshot");
  }
  return res.json();
}
