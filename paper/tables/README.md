# Tables

Table numbers are filled from `scripts/collect_results.py` output CSVs, not by
hand. The paper (`main.tex`) currently shows red `[.]` placeholders for every
cell. After running experiments:

1. `python scripts/collect_results.py runs/ablations --out paper/tables/ablation.csv`
2. Transfer the values into the corresponding `\result{...}` cells in `main.tex`
   (or wire the CSV in with a LaTeX package such as `pgfplotstable`/`csvsimple`).
