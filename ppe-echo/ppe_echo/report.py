"""Generate portable review artifacts: JSON, CSV and an offline HTML report."""
from pathlib import Path
import csv
import json
import html


def esc(value):
    return html.escape(str(value), quote=True)


def write_report(result, directory, *, synthetic=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = {**result, "source_type": "synthetic_demo" if synthetic else "local_video"}
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fields = ["episode_id", "track_id", "zone", "gear", "priority", "first_violation_s",
              "confirmed_at_s", "last_violation_s", "closed_at_s", "observed_span_s",
              "violation_samples", "mean_violation_confidence", "labels", "closure_reason", "review_status"]
    with (directory / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for e in result["episodes"]:
            writer.writerow({**e, "labels": json.dumps(e["labels"], sort_keys=True)})
    (directory / "report.html").write_text(render_report(result), encoding="utf-8")


def render_report(r):
    counts = r["observations"]
    total = sum(counts.values())
    high = sum(e["priority"] == "high" for e in r["episodes"])
    unknown = "N/A" if r["unknown_share"] is None else f'{r["unknown_share"]:.1%}'
    positive = f'{counts["positive"] / total:.1%}' if total else "N/A"
    segments = ''.join(
        f'<span class="{k}" style="width:{(v/total*100) if total else 0:.4f}%" title="{k}: {v}"></span>'
        for k, v in counts.items())
    zones = []
    for z, c in r["zone_observations"].items():
        n = sum(c.values())
        bars = ''.join(f'<span class="{k}" style="width:{c.get(k,0)/n*100:.4f}%"></span>'
                       for k in ("positive", "violation", "unknown"))
        zones.append(f'<div class="zone"><strong>{esc(z)}</strong><div class="bar">{bars}</div>'
                     f'<small>{c.get("positive",0)} positive / {c.get("violation",0)} violation / '
                     f'{c.get("unknown",0)} unknown</small></div>')
    rows, timeline = [], []
    duration = max(1, r["duration_s"])
    # The CLI uses timestamps from zero. For custom streams offset by the
    # first timestamp if supplied.
    start = r.get("start_s", 0)
    for e in r["episodes"]:
        labels = ", ".join(f"{esc(k)} ({v})" for k,v in e["labels"].items())
        label = esc(e["episode_id"] + " / " + e["gear"])
        left = max(0, (e["first_violation_s"] - start) / duration * 100)
        width = max(0.6, min(100-left, e["observed_span_s"] / duration * 100))
        timeline.append(f'<div class="timeline"><small>{label}</small><div class="track">'
                        f'<span class="episode {esc(e["priority"])}" style="left:{left:.3f}%;width:{width:.3f}%"></span>'
                        f'</div><small>{e["first_violation_s"]:.1f}s to {e["last_violation_s"]:.1f}s</small></div>')
        rows.append(f'<tr data-priority="{esc(e["priority"])}"><td><strong>{esc(e["episode_id"])}</strong>'
                    f'<small>Track {e["track_id"]}</small></td><td>{esc(e["zone"])}'
                    f'<small>{labels}</small></td><td><span class="pill {esc(e["priority"])}">'
                    f'{esc(e["priority"])}</span></td><td>{e["first_violation_s"]:.1f}s'
                    f'<small>Confirmed {e["confirmed_at_s"]:.1f}s</small></td>'
                    f'<td>{e["violation_samples"]}<small>{e["observed_span_s"]:.1f}s span</small></td>'
                    f'<td>{esc(e["closure_reason"].replace("_"," "))}<small>Pending human review</small></td></tr>')
    notice = "SYNTHETIC DEMO / Invented detections, not model performance" if r.get("source_type")=="synthetic_demo" else "LOCAL VIDEO / Unverified machine observations"
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PPE Echo | Episode report</title>
<style>
:root{{color-scheme:dark;--bg:#0a1420;--panel:#111f2e;--edge:#263c50;--text:#e6edf4;--muted:#a2b3c5;--green:#48c8a0;--amber:#f5ad55;--violet:#9b9ac9}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:36px 22px 64px}}header{{display:flex;justify-content:space-between;gap:12px;align-items:center;border-bottom:1px solid var(--edge);padding-bottom:18px}}
.brand{{font-size:22px;font-weight:750;letter-spacing:-.05em}}.brand span{{color:var(--green)}}
small{{color:var(--muted);display:block;font-size:12px}}h1{{margin:25px 0 6px;font-size:clamp(30px,5vw,50px);letter-spacing:-.055em;line-height:1.1}}
h2{{font-size:17px;margin:0 0 16px}}p{{color:var(--muted);margin:0 0 16px}}
.notice{{color:#ffd098;background:#2e271d;border:1px solid #5b442d;padding:10px 14px;border-radius:8px;font-size:12px;letter-spacing:.035em}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}}.panel,.metric{{background:var(--panel);border:1px solid var(--edge);border-radius:12px;padding:18px}}
.metric b{{font-size:31px;letter-spacing:-.045em;display:block;margin:5px 0}}.metric small{{font-size:13px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}}.bar{{display:flex;overflow:hidden;height:12px;border-radius:7px;background:#263c50;gap:1px}}
.positive{{background:var(--green)}}.violation,.high.episode{{background:var(--amber)}}.unknown{{background:var(--violet)}}.standard.episode{{background:#65a9e6}}
.legend{{display:flex;gap:15px;flex-wrap:wrap;margin:14px 0;color:var(--muted);font-size:12px}}.dot{{display:inline-block;width:9px;height:9px;border-radius:4px;margin-right:5px}}
.zone{{margin:12px 0}}.zone .bar{{margin:6px 0}}
.timeline{{display:grid;grid-template-columns:105px 1fr 101px;align-items:center;gap:10px;margin:14px 0}}.track{{height:12px;border-radius:6px;background:#263c50;position:relative}}.episode{{position:absolute;top:0;height:12px;border-radius:6px}}
.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap}}th,td{{text-align:left;padding:12px 10px;border-bottom:1px solid var(--edge);vertical-align:top}}th{{color:var(--muted);font-size:12px}}td{{font-size:14px}}.pill{{display:inline-block;padding:3px 8px;border-radius:15px;font-size:12px;background:#24384d}}.pill.high{{background:#4c3523;color:#ffc783}}
.toolbar{{display:flex;justify-content:space-between;align-items:center;gap:12px}}select{{background:#1c2d3c;color:var(--text);border:1px solid var(--edge);border-radius:7px;padding:7px}}footer{{color:var(--muted);font-size:12px;margin-top:22px}}
@media(max-width:780px){{.metrics{{grid-template-columns:1fr 1fr}}.grid{{grid-template-columns:1fr}}header{{align-items:flex-start;flex-direction:column}}}}
</style></head><body><main>
<header><div class="brand">PPE<span>Echo</span></div><small>{esc(r["camera"])} / {r["duration_s"]:.1f}s / {r["frames"]} samples</small></header>
<h1>Safety episodes, not bounding boxes.</h1><p>A time-based review queue for uncertain PPE observations.</p>
<div class="notice">{notice}</div>
<section class="metrics">
<div class="metric"><small>Review episodes</small><b>{r["episode_count"]}</b><small>Temporally consolidated</small></div>
<div class="metric"><small>High-priority episodes</small><b>{high}</b><small>Configured zone priority</small></div>
<div class="metric"><small>Positive observations</small><b>{positive}</b><small>Not a worker compliance rate</small></div>
<div class="metric"><small>Unknown observations</small><b>{unknown}</b><small>Visibility or conflicting evidence</small></div>
</section>
<section class="grid"><div class="panel"><h2>Evidence mix</h2><div class="bar">{segments}</div>
<div class="legend"><span><i class="dot positive"></i>Positive {counts["positive"]}</span><span><i class="dot violation"></i>Violation {counts["violation"]}</span><span><i class="dot unknown"></i>Unknown {counts["unknown"]}</span></div>
<small>Counts are required-PPE observations for visible, associated tracks, not people or safety incidents.</small>
{''.join(zones) or '<p>No zone observations.</p>'}</div>
<div class="panel"><h2>Observed episode spans</h2><small>Bars show first to last violating observation, with possible gaps. They do not prove continuous violations.</small>
{''.join(timeline) or '<p>No confirmed episodes.</p>'}</div></section>
<section class="panel"><div class="toolbar"><h2>Review queue</h2>
<label>Priority <select id="priority"><option value="all">All</option><option value="high">High</option><option value="standard">Standard</option></select></label></div>
<div class="table-wrap"><table><thead><tr><th>Episode</th><th>Zone / evidence</th><th>Priority</th><th>Timing</th><th>Samples</th><th>Closure</th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan="6">No confirmed episodes.</td></tr>'}</tbody></table></div>
</section><footer>Research prototype. All episodes require human review. No identities or raw imagery are included in this report. Lost tracks are not counted in the evidence mix.</footer>
</main><script>
document.getElementById("priority").addEventListener("change", function() {{
 document.querySelectorAll("tr[data-priority]").forEach(row => {{
  row.hidden = this.value !== "all" && row.dataset.priority !== this.value;
 }});
}});
</script></body></html>'''
