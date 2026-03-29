import { useRef, useState } from "react";

const API = "http://localhost:8000";

function nowTime() {
  const d = new Date();
  return d.toLocaleTimeString([], { hour12: false });
}

function cacheBuster(url) {
  const t = Date.now();
  return url.includes("?") ? `${url}&t=${t}` : `${url}?t=${t}`;
}

function safeUrl(pathOrUrl) {
  // If backend returns "/outputs/overlay.png" we convert to full API url
  if (!pathOrUrl) return null;
  if (pathOrUrl.startsWith("http")) return pathOrUrl;
  if (pathOrUrl.startsWith("/")) return `${API}${pathOrUrl}`;
  return `${API}/${pathOrUrl}`;
}

export default function App() {
  // ---- Dataset placeholders ----
  const [imageryName, setImageryName] = useState("None");
  const [geodataName, setGeodataName] = useState("None");

  const [imageryPickedName, setImageryPickedName] = useState("no file selected");
  const [geodataPickedName, setGeodataPickedName] = useState("no file selected");

  // ---- Analysis settings ----
  const [confidence, setConfidence] = useState(0.75);
  const [tileSize, setTileSize] = useState("128 x 128");

  // ---- Run status ----
  const [status, setStatus] = useState("Idle. Ready.");
  const [progress, setProgress] = useState(0);

  // ---- Summary placeholders ----
  const [tiles, setTiles] = useState("-");
  const [targets, setTargets] = useState("-");
  const [elapsed, setElapsed] = useState("-");

  const [logLines, setLogLines] = useState([
    `${nowTime()}  Application started. Ready to load imagery.`,
  ]);

  // Local preview of uploaded imagery (browser object URL)
  const [previewUrl, setPreviewUrl] = useState(null);

  // Results images served by backend
  const [resultUrls, setResultUrls] = useState({
    overlay: null,
    heatmap: null,
    mask: null,
    panel: null,
  });

  // Which image to show in the main viewer
  // input | overlay | heatmap | mask | panel
  const [viewMode, setViewMode] = useState("input");

  // ---- Bedrock UI placeholders (NO functionality) ----
  const [bedrockType] = useState("—");
  const [bedrockComposition] = useState("Cu —%, Co —%, Zn —%, Ni —%, Pb —%");

  const runningRef = useRef(false);

  function pushLog(msg) {
    setLogLines((prev) => [...prev, `${nowTime()}  ${msg}`]);
  }

  async function runAnalysis() {
    if (runningRef.current) return;
    runningRef.current = true;

    try {
      setStatus("Running analysis…");
      setProgress(10);
      pushLog("Run Analysis clicked. Sending request to backend…");

      // Send confidence + tile size to backend
      const fd = new FormData();
      fd.append("confidence", String(confidence));
      fd.append("tile_size", tileSize);

      const res = await fetch(`${API}/run`, {
        method: "POST",
        body: fd,
      });

      if (!res.ok) {
        const txt = await res.text().catch(() => "");
        throw new Error(`Backend /run failed (${res.status}). ${txt}`);
      }

      const data = await res.json();

      // Summary
      setTiles(data.tiles ?? "-");
      setTargets(data.targets ?? data.mineral_pixels ?? "-");
      setElapsed(
        data.elapsed_sec != null ? Number(data.elapsed_sec).toFixed(2) : "-"
      );

      // IMPORTANT:
      // Even if backend only returns overlay_url, we also fall back to filenames
      // produced by your pipeline:
      // - /outputs/overlay.png
      // - /outputs/mask.png
      // - /outputs/prob_heatmap.png
      // - /outputs/panel.png
      const overlay = safeUrl(data.overlay_url || "/outputs/overlay.png");
      const mask = safeUrl(data.mask_url || "/outputs/mask.png");
      const heatmap = safeUrl(data.heatmap_url || "/outputs/prob_heatmap.png");
      const panel = safeUrl(data.panel_url || "/outputs/panel.png");

      setResultUrls({
        overlay: cacheBuster(overlay),
        heatmap: cacheBuster(heatmap),
        mask: cacheBuster(mask),
        panel: cacheBuster(panel),
      });

      setProgress(100);
      setStatus("Done.");
      pushLog("Analysis completed. Loaded result images.");

      // Auto-switch to overlay view after analysis
      setViewMode("overlay");
    } catch (e) {
      console.error(e);
      setStatus("Error running analysis.");
      pushLog(`ERROR: ${e.message || String(e)}`);
      alert(`Error running analysis:\n${e.message || String(e)}`);
      setProgress(0);
    } finally {
      runningRef.current = false;
    }
  }

  async function exportResults() {
    try {
      pushLog("Export Results clicked. Requesting /export…");
      const res = await fetch(`${API}/export`);
      if (!res.ok) {
        const txt = await res.text().catch(() => "");
        throw new Error(`Backend /export failed (${res.status}). ${txt}`);
      }
      const txt = await res.text();
      pushLog("Export fetched. Opening in a new window…");

      const blob = new Blob([txt], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      window.open(url, "_blank");
    } catch (e) {
      console.error(e);
      pushLog(`ERROR: ${e.message || String(e)}`);
      alert(`Error exporting results:\n${e.message || String(e)}`);
    }
  }

  async function uploadImagery(file) {
    const fd = new FormData();
    fd.append("file", file);

    const res = await fetch(`${API}/upload/imagery`, {
      method: "POST",
      body: fd,
    });

    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(`Upload imagery failed (${res.status}). ${txt}`);
    }

    const data = await res.json();
    setImageryName(data.filename || file.name);
    pushLog(`Imagery uploaded: ${data.filename || file.name}`);
  }

  async function uploadGeodata(file) {
    const fd = new FormData();
    fd.append("file", file);

    const res = await fetch(`${API}/upload/geodata`, {
      method: "POST",
      body: fd,
    });

    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(`Upload geodata failed (${res.status}). ${txt}`);
    }

    const data = await res.json();
    setGeodataName(data.filename || file.name);
    pushLog(`Geodata uploaded: ${data.filename || file.name}`);
  }

  // Which image to show based on viewMode
  const mainImageSrc =
    viewMode === "input"
      ? previewUrl
      : viewMode === "overlay"
      ? resultUrls.overlay
      : viewMode === "heatmap"
      ? resultUrls.heatmap
      : viewMode === "mask"
      ? resultUrls.mask
      : viewMode === "panel"
      ? resultUrls.panel
      : null;

  const mainTitle =
    viewMode === "input"
      ? "Input (Uploaded)"
      : viewMode === "overlay"
      ? "Overlay (Prediction on Image)"
      : viewMode === "heatmap"
      ? "Heatmap (Probability)"
      : viewMode === "mask"
      ? "Mask (Thresholded)"
      : viewMode === "panel"
      ? "Panel (Input / Prob / Mask / Overlay)"
      : "Viewer";

  const tabBtn = (key, label, enabled = true) => (
    <button
      onClick={() => enabled && setViewMode(key)}
      disabled={!enabled}
      style={{
        padding: "6px 10px",
        borderRadius: 8,
        border: "1px solid #555",
        background: viewMode === key ? "#2a2a2a" : "#111",
        color: enabled ? "#fff" : "#666",
        cursor: enabled ? "pointer" : "not-allowed",
      }}
    >
      {label}
    </button>
  );

  const thumb = (key, label, src) => {
    const enabled = !!src;
    return (
      <button
        onClick={() => enabled && setViewMode(key)}
        disabled={!enabled}
        title={label}
        style={{
          width: 92,
          borderRadius: 10,
          border: viewMode === key ? "2px solid #aaa" : "1px solid #444",
          background: "#0b0b0b",
          padding: 6,
          cursor: enabled ? "pointer" : "not-allowed",
          opacity: enabled ? 1 : 0.35,
          textAlign: "left",
        }}
      >
        <div style={{ fontSize: 12, color: "#ddd", marginBottom: 6 }}>
          {label}
        </div>
        <div
          style={{
            width: "100%",
            height: 56,
            borderRadius: 8,
            background: "#000",
            display: "grid",
            placeItems: "center",
            overflow: "hidden",
          }}
        >
          {src ? (
            <img
              src={src}
              alt={label}
              style={{ width: "100%", height: "100%", objectFit: "cover" }}
            />
          ) : (
            <div style={{ color: "#666", fontSize: 11 }}>—</div>
          )}
        </div>
      </button>
    );
  };

  return (
    <div
      style={{
        fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Arial",
        padding: 16,
        background: "#0b0b0b",
        color: "#fff",
        minHeight: "100vh",
      }}
    >
      {/* Top bar */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 12,
        }}
      >
        <div style={{ fontSize: 18, fontWeight: 700 }}>
          AI-Powered Geological Target Recognition System
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <button
            onClick={runAnalysis}
            style={{
              padding: "8px 12px",
              borderRadius: 10,
              border: "1px solid #555",
              background: "#151515",
              color: "#fff",
              cursor: "pointer",
            }}
          >
            Run Analysis
          </button>
          <button
            onClick={exportResults}
            style={{
              padding: "8px 12px",
              borderRadius: 10,
              border: "1px solid #555",
              background: "#151515",
              color: "#fff",
              cursor: "pointer",
            }}
          >
            Export Results
          </button>
        </div>
      </div>

      {/* Main grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "320px 1fr",
          gap: 12,
          minHeight: "70vh",
        }}
      >
        {/* Left panel */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Dataset */}
          <div style={{ border: "1px solid #333", borderRadius: 12, padding: 12 }}>
            <div style={{ fontWeight: 700, marginBottom: 8 }}>Dataset</div>

            <div style={{ marginBottom: 8 }}>
              <div style={{ fontSize: 13, color: "#bbb" }}>Imagery type:</div>
              <div>Satellite</div>
            </div>

            <div style={{ marginBottom: 12 }}>
              <div style={{ fontSize: 13, color: "#bbb" }}>Loaded imagery:</div>
              <div style={{ color: "#aaa" }}>{imageryName}</div>

              <input
                type="file"
                accept=".tif,.tiff,image/tiff"
                onChange={async (e) => {
                  const f = e.target.files?.[0];
                  if (!f) return;

                  setImageryPickedName(f.name);

                  // Local preview (NOTE: many TIFFs won't preview in browser)
                  const localUrl = URL.createObjectURL(f);
                  setPreviewUrl(localUrl);
                  setViewMode("input");

                  try {
                    setStatus("Uploading imagery…");
                    setProgress(5);
                    pushLog("Uploading imagery to backend…");
                    await uploadImagery(f);
                    setStatus("Imagery uploaded.");
                    setProgress(0);
                  } catch (err) {
                    console.error(err);
                    setStatus("Upload failed.");
                    pushLog(`ERROR: ${err.message || String(err)}`);
                    alert(err.message || String(err));
                    setProgress(0);
                  }
                }}
                style={{ marginTop: 6, color: "#fff" }}
              />

              <div style={{ marginTop: 6, fontSize: 12, color: "#bbb" }}>
                Selected: {imageryPickedName}
              </div>

              <div style={{ marginTop: 6, fontSize: 12, color: "#777" }}>
                Note: many browsers can’t preview TIFF directly — that’s normal.
                You’ll see results after analysis.
              </div>
            </div>

            <div>
              <div style={{ fontSize: 13, color: "#bbb" }}>
                Loaded geological data:
              </div>
              <div style={{ color: "#aaa" }}>{geodataName}</div>

              <input
                type="file"
                onChange={async (e) => {
                  const f = e.target.files?.[0];
                  if (!f) return;

                  setGeodataPickedName(f.name);

                  try {
                    setStatus("Uploading geodata…");
                    setProgress(5);
                    pushLog("Uploading geodata to backend…");
                    await uploadGeodata(f);
                    setStatus("Geodata uploaded.");
                    setProgress(0);
                  } catch (err) {
                    console.error(err);
                    setStatus("Upload failed.");
                    pushLog(`ERROR: ${err.message || String(err)}`);
                    alert(err.message || String(err));
                    setProgress(0);
                  }
                }}
                style={{ marginTop: 6, color: "#fff" }}
              />

              <div style={{ marginTop: 6, fontSize: 12, color: "#bbb" }}>
                Selected: {geodataPickedName}
              </div>
            </div>
          </div>

          {/* Analysis Settings */}
          <div style={{ border: "1px solid #333", borderRadius: 12, padding: 12 }}>
            <div style={{ fontWeight: 700, marginBottom: 8 }}>
              Analysis Settings
            </div>

            <div style={{ marginBottom: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <div style={{ fontSize: 13, color: "#bbb" }}>
                  Confidence threshold:
                </div>
                <div>{confidence.toFixed(2)}</div>
              </div>

              <input
                type="range"
                min="0.5"
                max="0.95"
                step="0.01"
                value={confidence}
                onChange={(e) => setConfidence(Number(e.target.value))}
                style={{ width: "100%" }}
              />
            </div>

            <div>
              <div style={{ fontSize: 13, color: "#bbb" }}>Tile size:</div>
              <select
                value={tileSize}
                onChange={(e) => setTileSize(e.target.value)}
                style={{
                  width: "100%",
                  marginTop: 6,
                  padding: 8,
                  borderRadius: 10,
                  border: "1px solid #555",
                  background: "#111",
                  color: "#fff",
                }}
              >
                <option>64 x 64</option>
                <option>128 x 128</option>
                <option>256 x 256</option>
              </select>
            </div>
          </div>

          {/* Bedrock Prediction (UI ONLY) */}
          <div style={{ border: "1px solid #333", borderRadius: 12, padding: 12 }}>
            <div style={{ fontWeight: 700, marginBottom: 8 }}>
              Bedrock Prediction
            </div>

            <div style={{ marginBottom: 10 }}>
              <div style={{ fontSize: 13, color: "#bbb" }}>Bedrock type:</div>
              <div style={{ color: "#fff" }}>{bedrockType}</div>
            </div>

            <div>
              <div style={{ fontSize: 13, color: "#bbb" }}>
                Possible composition (%):
              </div>
              <div
                style={{
                  marginTop: 4,
                  fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
                  fontSize: 12,
                  color: "#ddd",
                }}
              >
                {bedrockComposition}
              </div>
            </div>
          </div>

          {/* Run Status */}
          <div style={{ border: "1px solid #333", borderRadius: 12, padding: 12 }}>
            <div style={{ fontWeight: 700, marginBottom: 8 }}>Run Status</div>
            <div style={{ color: "#ddd" }}>{status}</div>

            <div
              style={{
                height: 10,
                background: "#111",
                borderRadius: 999,
                overflow: "hidden",
                marginTop: 8,
                border: "1px solid #222",
              }}
            >
              <div
                style={{
                  width: `${progress}%`,
                  height: "100%",
                  background: "#888",
                }}
              />
            </div>
          </div>
        </div>

        {/* Right panel */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Imagery viewer */}
          <div
            style={{
              border: "1px solid #333",
              borderRadius: 12,
              padding: 12,
              flex: 1,
              display: "flex",
              flexDirection: "column",
              gap: 10,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", gap: 12 }}>
              <div style={{ fontWeight: 700 }}>Imagery & Target Map</div>
              <div style={{ color: "#bbb", fontSize: 12 }}>{mainTitle}</div>
            </div>

            {/* Tabs */}
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {tabBtn("input", "Input", !!previewUrl)}
              {tabBtn("overlay", "Overlay", !!resultUrls.overlay)}
              {tabBtn("heatmap", "Heatmap", !!resultUrls.heatmap)}
              {tabBtn("mask", "Mask", !!resultUrls.mask)}
              {tabBtn("panel", "Panel", !!resultUrls.panel)}
            </div>

            {/* Thumbnails */}
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
              {thumb("overlay", "Overlay", resultUrls.overlay)}
              {thumb("heatmap", "Heatmap", resultUrls.heatmap)}
              {thumb("mask", "Mask", resultUrls.mask)}
              {thumb("panel", "Panel", resultUrls.panel)}
            </div>

            {/* Main display */}
            <div
              style={{
                background: "#000",
                borderRadius: 12,
                border: "1px solid #222",
                flex: 1,
                display: "grid",
                placeItems: "center",
                overflow: "hidden",
              }}
            >
              {mainImageSrc ? (
                <img
                  src={mainImageSrc}
                  alt={mainTitle}
                  style={{
                    maxWidth: "100%",
                    maxHeight: "100%",
                    objectFit: "contain",
                    imageRendering: "auto",
                  }}
                  onError={() => {
                    pushLog(`Viewer failed to load: ${mainTitle}`);
                  }}
                />
              ) : (
                <div style={{ color: "#777", padding: 16, textAlign: "center" }}>
                  No image to display yet.<br />
                  Upload imagery, then run analysis.
                </div>
              )}
            </div>
          </div>

          {/* Summary + Log */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "260px 1fr",
              gap: 12,
            }}
          >
            <div style={{ border: "1px solid #333", borderRadius: 12, padding: 12 }}>
              <div style={{ fontWeight: 700, marginBottom: 8 }}>Summary</div>
              <Row label="Tiles processed:" value={tiles} />
              <Row label="Targets detected:" value={targets} />
              <Row label="Processing time (s):" value={elapsed} />
            </div>

            <div style={{ border: "1px solid #333", borderRadius: 12, padding: 12 }}>
              <div style={{ fontWeight: 700, marginBottom: 8 }}>Run Log</div>
              <pre
                style={{
                  height: 140,
                  overflow: "auto",
                  fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
                  fontSize: 12,
                  margin: 0,
                  color: "#ddd",
                  whiteSpace: "pre-wrap",
                }}
              >
                {logLines.join("\n")}
              </pre>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function Row({ label, value }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
      <div style={{ color: "#bbb" }}>{label}</div>
      <div style={{ color: "#fff" }}>{value}</div>
    </div>
  );
}