import csv

for variant in ("raw_count", "length_normalised"):
    print(f"\n== {variant} ==")
    rows = list(csv.DictReader(open(f"data/processed/mohammed_replication/gap_table_{variant}.csv", encoding="utf-8")))
    rows.sort(key=lambda r: float(r["curriculum_score"]) / max(float(r["baseline_p5"]), 1e-12))
    for r in rows:
        cur, p5 = float(r["curriculum_score"]), float(r["baseline_p5"])
        print(f'{r["label"][:48]:<48} cur={cur:.4f}  base_p5={p5:.4f}  ratio={cur / max(p5, 1e-12):.2f}  gap={r["gap_at_p5"]}')