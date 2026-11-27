import json
import threading
import webbrowser
import chromadb
from flask import Flask, render_template_string
from sklearn.decomposition import PCA

# 1. Fetch embeddings and documents from ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("bnd_docs")
data = collection.get(include=["embeddings", "documents"])

# 2. Reduce 384D embeddings to 2D using PCA
coords = PCA(n_components=2).fit_transform(data["embeddings"])

# 3. Structure data points for frontend consumption
points = [
    {
        "id": doc_id,
        "x": float(coord[0]),
        "y": float(coord[1]),
        "text": doc,
        "preview": doc[:120].replace("\n", " ") + "...",
    }
    for doc_id, coord, doc in zip(data["ids"], coords, data["documents"])
]

# 4. Embedded HTML shell and split-pane CSS styling
HTML_HEADER = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>AegisClinical Vector Space (2D PCA)</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    body { margin:0; display:flex; height:100vh; font-family:system-ui,sans-serif; background:#0b0f19; color:#f1f5f9; }
    #plot { flex:2; height:100vh; min-width:0; }
    #panel { flex:1; max-width:480px; padding:24px; border-left:1px solid #1e293b; overflow-y:auto; background:#111827; box-sizing:border-box; }
    .badge { display:inline-block; padding:3px 8px; border-radius:6px; background:#0284c7; color:#fff; font-size:12px; font-weight:600; margin-bottom:12px; }
    .meta { font-size:12px; color:#94a3b8; margin-bottom:16px; }
    .content { white-space:pre-wrap; line-height:1.6; font-size:14px; color:#e2e8f0; background:#1f2937; padding:16px; border-radius:8px; border:1px solid #374151; }
  </style>
</head>
<body>
  <div id="plot"></div>
  <div id="panel">
    <div id="panel-content">
      <h2>Document Inspector</h2>
      <p style="color:#94a3b8">Click any dot in the vector space to inspect the full chunk text.</p>
    </div>
  </div>
"""

# 5. Client-side Plotly.js script & click event handler
HTML_SCRIPT = """  <script>
    const points = {{ points_json | safe }};
    const trace = {
      x: points.map(p => p.x), y: points.map(p => p.y),
      mode: 'markers', type: 'scatter',
      text: points.map(p => `<b>${p.id}</b><br>${p.preview}`),
      hoverinfo: 'text', marker: { size: 9, color: '#38bdf8', opacity: 0.85 }
    };
    const layout = {
      title: { text: 'AegisClinical Vector Space (384D -> 2D PCA)', font: { color: '#f8fafc' } },
      paper_bgcolor: '#0b0f19', plot_bgcolor: '#0f172a',
      xaxis: { title: 'Principal Component 1', color: '#94a3b8', gridcolor: '#1e293b' },
      yaxis: { title: 'Principal Component 2', color: '#94a3b8', gridcolor: '#1e293b' },
      margin: { l: 50, r: 20, t: 60, b: 50 }, hovermode: 'closest'
    };
    Plotly.newPlot('plot', [trace], layout, { responsive: true, scrollZoom: true });
    document.getElementById('plot').on('plotly_click', function(d) {
      const p = points[d.points[0].pointIndex];
      const safeText = p.text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      document.getElementById('panel-content').innerHTML = `
        <span class="badge">${p.id}</span>
        <div class="meta"><b>Coordinates:</b> (${p.x.toFixed(4)}, ${p.y.toFixed(4)})</div>
        <div class="content">${safeText}</div>`;
    });
  </script>
</body></html>"""
HTML_TEMPLATE = HTML_HEADER + HTML_SCRIPT

# 6. Flask application routes and server lifecycle
app = Flask(__name__)

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE, points_json=json.dumps(points))

def open_browser():
    webbrowser.open("http://127.0.0.1:5050")

if __name__ == "__main__":
    threading.Timer(1.0, open_browser).start()
    print("Serving vector explorer at http://127.0.0.1:5050 ...")
    app.run(host="127.0.0.1", port=5050, debug=False)
