"""
实验汇总：生成对比表 + 可视化图表 + 详细报告
"""
import json, datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT = Path("/mnt/user-data/outputs")

# ── 0. 加载三组结果 ────────────────────────────────────────────
r1 = json.load(open(OUT/"exp1_tfidf_results.json",   encoding="utf-8"))
r2 = json.load(open(OUT/"exp2_bm25_results.json",    encoding="utf-8"))
r3 = json.load(open(OUT/"exp3_fusion_results.json",  encoding="utf-8"))

results = [
    ("TF-IDF",    r1),
    ("BM25",      r2),
    ("双路融合",   r3),
]

# ── 1. 文字对比表 ──────────────────────────────────────────────
metrics_show = ["Hit@1","Hit@3","Hit@5","Hit@10",
                "NDCG@1","NDCG@3","NDCG@5","NDCG@10",
                "P@1","P@3","P@5","MRR"]

print("=" * 72)
print("实验汇总：三组基线模型对比（测试集）")
print("=" * 72)
header = f"{'指标':<12}" + "".join(f"{'TF-IDF':>10}{'BM25':>10}{'融合':>10}")
print(header)
print("-" * 42)

rows = {}
for m in metrics_show:
    vals = [r["test_metrics"].get(m, 0) for _, r in results]
    best = max(vals)
    row  = f"{m:<12}" + "".join(
        f"{'▶'+f'{v:.4f}':>10}" if v == best else f"{v:>10.4f}"
        for v in vals
    )
    print(row)
    rows[m] = vals

print("-" * 42)
print("\n图例：▶ = 最优值")

# 提升幅度（融合 vs 最佳单路）
print("\n融合模型相对最佳单路的提升：")
for m in ["Hit@1","Hit@3","Hit@5","NDCG@5","MRR"]:
    best_single = max(r1["test_metrics"][m], r2["test_metrics"][m])
    fused       = r3["test_metrics"][m]
    delta       = (fused - best_single) / best_single * 100
    sign        = "↑" if delta >= 0 else "↓"
    print(f"  {m:<10} {best_single:.4f} → {fused:.4f}  {sign}{abs(delta):.2f}%")

# ── 2. 绘图 ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("KP Retrieval Baseline Comparison (Test Set)", fontsize=14, fontweight='bold')

colors = ['#2196F3', '#FF9800', '#4CAF50']
labels = ['TF-IDF', 'BM25', 'Fusion']

# 图1: Hit@K曲线
ax = axes[0]
ks = [1, 3, 5, 10]
for i, (name, r) in enumerate(results):
    hits = [r["test_metrics"][f"Hit@{k}"] for k in ks]
    ax.plot(ks, hits, marker='o', color=colors[i], label=name, linewidth=2, markersize=6)
ax.set_title("Hit@K", fontsize=12)
ax.set_xlabel("K"); ax.set_ylabel("Hit Rate")
ax.set_xticks(ks); ax.legend(); ax.grid(alpha=0.3)
ax.set_ylim(0.4, 1.0)

# 图2: NDCG@K曲线
ax = axes[1]
for i, (name, r) in enumerate(results):
    ndcg = [r["test_metrics"][f"NDCG@{k}"] for k in ks]
    ax.plot(ks, ndcg, marker='s', color=colors[i], label=name, linewidth=2, markersize=6)
ax.set_title("NDCG@K", fontsize=12)
ax.set_xlabel("K"); ax.set_ylabel("NDCG")
ax.set_xticks(ks); ax.legend(); ax.grid(alpha=0.3)
ax.set_ylim(0.4, 0.8)

# 图3: 综合指标柱状图
ax = axes[2]
summary_metrics = ['Hit@1', 'Hit@3', 'NDCG@5', 'MRR']
x = np.arange(len(summary_metrics))
width = 0.25
for i, (name, r) in enumerate(results):
    vals = [r["test_metrics"][m] for m in summary_metrics]
    bars = ax.bar(x + i*width, vals, width, label=name, color=colors[i], alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=7)
ax.set_title("Key Metrics Comparison", fontsize=12)
ax.set_xticks(x + width)
ax.set_xticklabels(summary_metrics)
ax.set_ylabel("Score"); ax.legend(); ax.grid(alpha=0.3, axis='y')
ax.set_ylim(0, 0.85)

plt.tight_layout()
fig_path = OUT/"exp_comparison.png"
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n图表已保存: {fig_path}")

# ── 3. alpha曲线图（实验三）────────────────────────────────────
alpha_data = r3["alpha_search"]
alphas = sorted(float(a) for a in alpha_data.keys())
hit1_vals   = [alpha_data[str(a)]["Hit@1"]  for a in alphas]
ndcg5_vals  = [alpha_data[str(a)]["NDCG@5"] for a in alphas]

fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.plot(alphas, hit1_vals,  marker='o', label='Hit@1',  color='#2196F3', linewidth=2)
ax2.plot(alphas, ndcg5_vals, marker='s', label='NDCG@5', color='#4CAF50', linewidth=2)
ax2.axvline(x=r3["best_alpha"], color='red', linestyle='--', alpha=0.6, label=f'Best α={r3["best_alpha"]}')
ax2.set_title("Fusion α Search (Dev Set)", fontsize=12)
ax2.set_xlabel("α (TF-IDF weight)"); ax2.set_ylabel("Score")
ax2.legend(); ax2.grid(alpha=0.3)
ax2.set_ylim(0.55, 0.80)
plt.tight_layout()
fig2_path = OUT/"exp3_alpha_search.png"
plt.savefig(fig2_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"α搜索图已保存: {fig2_path}")

# ── 4. 综合JSON报告 ────────────────────────────────────────────
summary_report = {
    "generated_at": datetime.datetime.now().isoformat(),
    "dataset": {
        "train": 609, "dev": 108, "test": 115,
        "kp_total": 122, "atom_total": 282,
    },
    "experiments": {
        "TF-IDF": {
            "model":   r1["model"],
            "params":  {"vocab_size": r1["vocab_size"], "sublinear_tf": True},
            "infer_ms": r1["infer_ms_per_q"],
            "test":    r1["test_metrics"],
        },
        "BM25": {
            "model":  r2["model"],
            "params": r2["best_params"],
            "infer_ms": r2["infer_ms_per_q"],
            "test":   r2["test_metrics"],
        },
        "Fusion": {
            "model":    r3["model"],
            "params":   {"alpha": r3["best_alpha"]},
            "infer_ms": r3["infer_ms_per_q"],
            "test":     r3["test_metrics"],
        },
    },
    "key_findings": {
        "best_Hit@1":  max(r["test_metrics"]["Hit@1"] for _,r in results),
        "best_NDCG@5": max(r["test_metrics"]["NDCG@5"] for _,r in results),
        "best_MRR":    max(r["test_metrics"]["MRR"]   for _,r in results),
        "best_model":  "TF-IDF" if r1["test_metrics"]["Hit@1"] >= r2["test_metrics"]["Hit@1"]
                       and r1["test_metrics"]["Hit@1"] >= r3["test_metrics"]["Hit@1"]
                       else ("BM25" if r2["test_metrics"]["Hit@1"] >= r3["test_metrics"]["Hit@1"] else "Fusion"),
    }
}
with open(OUT/"experiment_summary.json","w",encoding="utf-8") as f:
    json.dump(summary_report, f, ensure_ascii=False, indent=2)
print(f"汇总JSON已保存: {OUT/'experiment_summary.json'}")

# ── 5. 打印关键发现 ────────────────────────────────────────────
print("\n" + "=" * 72)
print("关键发现")
print("=" * 72)
print(f"  最优 Hit@1  : {summary_report['key_findings']['best_Hit@1']:.4f}  ({summary_report['key_findings']['best_model']})")
print(f"  最优 NDCG@5 : {summary_report['key_findings']['best_NDCG@5']:.4f}")
print(f"  最优 MRR    : {summary_report['key_findings']['best_MRR']:.4f}")
print(f"\n  融合最佳α   : {r3['best_alpha']}（TF-IDF占{int(r3['best_alpha']*100)}%，BM25占{int((1-r3['best_alpha'])*100)}%）")
print(f"\n  推理速度对比：")
for name, r in results:
    print(f"    {name:<8}: {r['infer_ms_per_q']:.2f} ms/题")
