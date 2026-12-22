import type {
  ABSummary,
  DocumentSummary,
  RunHistoryRow,
  TelemetrySnapshot,
  VerificationResponse,
} from "../types/verification";

const API_BASE = "/api/v1";

export async function verifyClaimText(
  text: string,
  sessionId: string,
  options?: {
    forceVariant?: "control" | "treatment";
    domainFilter?: string;
    useCache?: boolean;
  }
): Promise<VerificationResponse> {
  const res = await fetch(`${API_BASE}/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      text,
      top_k: 4,
      domain_filter: options?.domainFilter || null,
      use_cache: options?.useCache ?? true,
      force_variant: options?.forceVariant ?? null,
    }),
  });
  if (!res.ok) {
    throw new Error(`Verification request failed (${res.status})`);
  }
  return res.json();
}

export async function verifyClaimStream(
  text: string,
  sessionId: string,
  onNodeEvent: (nodeName: string) => void,
  options?: {
    forceVariant?: "control" | "treatment";
    domainFilter?: string;
    useCache?: boolean;
  }
): Promise<VerificationResponse> {
  const res = await fetch(`${API_BASE}/verify/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      text,
      top_k: 4,
      domain_filter: options?.domainFilter || null,
      use_cache: options?.useCache ?? true,
      force_variant: options?.forceVariant ?? null,
    }),
  });
  if (!res.ok || !res.body) {
    return verifyClaimText(text, sessionId, options);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult: VerificationResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      const eventLine = block.split("\n").find((l) => l.startsWith("event:"));
      const dataLine = block.split("\n").find((l) => l.startsWith("data:"));
      if (!eventLine || !dataLine) continue;
      const evType = eventLine.replace("event:", "").trim();
      const rawJson = dataLine.replace("data:", "").trim();
      if (evType === "node") {
        const parsed = JSON.parse(rawJson);
        if (parsed.node) onNodeEvent(parsed.node);
      } else if (evType === "complete") {
        finalResult = JSON.parse(rawJson) as VerificationResponse;
      }
    }
  }

  if (!finalResult) {
    throw new Error("Stream ended before complete verification payload arrived");
  }
  return finalResult;
}

export async function fetchDocuments(): Promise<DocumentSummary[]> {
  const res = await fetch(`${API_BASE}/documents`);
  if (!res.ok) throw new Error("Failed to fetch indexed documents");
  return res.json();
}

export async function ingestDocument(payload: {
  doc_id: string;
  title: string;
  domain: string;
  content: string;
  source_url?: string;
}): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/documents/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Document ingest failed (${res.status})`);
  return res.json();
}

export async function fetchRunHistory(limit = 25): Promise<RunHistoryRow[]> {
  const res = await fetch(`${API_BASE}/runs?limit=${limit}`);
  if (!res.ok) throw new Error("Failed to fetch run history");
  return res.json();
}

export async function replayRun(requestId: string): Promise<VerificationResponse> {
  const res = await fetch(`${API_BASE}/runs/${requestId}`);
  if (!res.ok) throw new Error("Failed to load audit run");
  return res.json();
}

export async function fetchABSummary(): Promise<ABSummary> {
  const res = await fetch(`${API_BASE}/ab-tests/summary`);
  if (!res.ok) throw new Error("Failed to fetch A/B summary");
  return res.json();
}

export async function fetchTelemetry(): Promise<TelemetrySnapshot> {
  const res = await fetch(`${API_BASE}/telemetry`);
  if (!res.ok) throw new Error("Failed to fetch telemetry");
  return res.json();
}
