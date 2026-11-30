import { useEffect, useId, useRef, useState } from "react";
import mermaid from "mermaid";

mermaid.initialize({ startOnLoad: false, theme: "default" });

export function MermaidDiagram({ code }: { code: string }) {
  const id = useId().replace(/:/g, "_");
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function render() {
      if (!ref.current || !code.trim()) return;
      try {
        setError(null);
        const { svg } = await mermaid.render(`mermaid_${id}`, code);
        if (!cancelled && ref.current) {
          ref.current.innerHTML = svg;
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to render diagram");
        }
      }
    }
    render();
    return () => {
      cancelled = true;
    };
  }, [code, id]);

  if (error) {
    return (
      <div className="card">
        <p style={{ color: "var(--amber)", margin: "0 0 0.5rem" }}>
          Diagram preview unavailable ({error}). Raw Mermaid source:
        </p>
        <pre style={{ overflowX: "auto", fontSize: "0.82rem" }}>{code}</pre>
      </div>
    );
  }

  return (
    <div
      ref={ref}
      style={{
        background: "#ffffff",
        borderRadius: "10px",
        padding: "1rem",
        overflowX: "auto",
      }}
    />
  );
}
