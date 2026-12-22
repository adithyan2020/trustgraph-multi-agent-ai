import React, { useState } from "react";
import type { DocumentSummary } from "../types/verification";

interface Props {
  documents: DocumentSummary[];
  onIngest: (doc: {
    doc_id: string;
    title: string;
    domain: string;
    content: string;
  }) => Promise<void>;
}

export const CorpusManager: React.FC<Props> = ({ documents, onIngest }) => {
  const [docId, setDocId] = useState("doc-custom-01");
  const [title, setTitle] = useState("Custom Verification Policy");
  const [domain, setDomain] = useState("general");
  const [content, setContent] = useState(
    "# Policy Rule\nEnter authoritative facts or specifications here to index into the Hybrid RAG store and Knowledge Graph."
  );
  const [saving, setSaving] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await onIngest({ doc_id: docId, title, domain, content });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="two-col">
      <section className="card">
        <h3>Ingest Authoritative Document</h3>
        <form onSubmit={submit} className="verify-form">
          <input value={docId} onChange={(e) => setDocId(e.target.value)} placeholder="Document ID" />
          <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Title" />
          <select value={domain} onChange={(e) => setDomain(e.target.value)}>
            <option value="general">general</option>
            <option value="ai-systems">ai-systems</option>
            <option value="governance">governance</option>
            <option value="healthcare">healthcare</option>
            <option value="systems">systems</option>
            <option value="civic">civic</option>
          </select>
          <textarea rows={6} value={content} onChange={(e) => setContent(e.target.value)} />
          <button type="submit" disabled={saving}>
            {saving ? "Indexing..." : "Chunk, Embed & Sync Graph"}
          </button>
        </form>
      </section>

      <section className="card">
        <h3>Indexed Knowledge Base ({documents.length} docs)</h3>
        <ul className="doc-list">
          {documents.map((d) => (
            <li key={d.doc_id} className="claim-item">
              <div className="claim-top">
                <strong>{d.title}</strong>
                <span className="badge info">{d.domain}</span>
              </div>
              <small className="muted">
                {d.doc_id} | {d.chunk_count} chunk(s) | sha256:{d.content_hash}
              </small>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
};
