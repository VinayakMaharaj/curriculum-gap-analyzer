import json
pc = json.load(open("data/processed/alignment/per_course.json"))
pc.sort(key=lambda r: -r["auc_target_vs_unrelated"])
for r in pc:
    print(f'{r["course"]:10} auc={r["auc_target_vs_unrelated"]:.2f}  mid={r["mid_mean"]:.3f}  low={r["lower_mean"]:.3f}')