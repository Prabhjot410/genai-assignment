"""Build report_q1.html from ANALYSIS_Q1.md + results_q1.csv (then convert to PDF)."""
import csv
import markdown  # provided via `uv run --with markdown`

with open("ANALYSIS_Q1.md", encoding="utf-8") as f:
    body_html = markdown.markdown(f.read(), extensions=["tables"])

# Results table
rows = list(csv.reader(open("results_q1.csv")))
header, data = rows[0], rows[1:]
thead = "".join(f"<th>{h}</th>" for h in header)
trows = ""
for r in data:
    win = r[-1]
    cls = " class='win'" if win in ("A", "B") else ""
    cells = "".join(f"<td>{c}</td>" for c in r)
    trows += f"<tr{cls}>{cells}</tr>"
table_html = f"<table><thead><tr>{thead}</tr></thead><tbody>{trows}</tbody></table>"

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 1.6cm; }}
body {{ font-family: 'Liberation Sans', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color:#111; }}
h1 {{ font-size: 17pt; border-bottom: 2px solid #333; padding-bottom: 4px; }}
h2 {{ font-size: 13pt; margin-top: 16px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; margin: 8px 0; }}
th, td {{ border: 1px solid #bbb; padding: 3px 6px; text-align: left; }}
th {{ background: #f0f0f0; }}
tr.win td:last-child {{ font-weight: bold; }}
strong {{ color: #000; }}
.results-title {{ page-break-before: always; }}
</style></head><body>
{body_html}
<h2 class="results-title">Appendix — results_q1.csv (full comparison table, D2)</h2>
{table_html}
</body></html>"""

with open("report_q1.html", "w", encoding="utf-8") as f:
    f.write(html)
print("Wrote report_q1.html")
