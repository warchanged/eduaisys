#!/usr/bin/env python3
"""
初中历史知识点数据集 统一生成器 v2.0
6册全量：7上 7下 8上 8下 9上 9下
"""
import json, sys, pathlib, importlib.util
from datetime import datetime
from collections import Counter

sys.path.insert(0, "/home/claude")

def load_mod(path):
    spec = importlib.util.spec_from_file_location("m", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

from build_dataset_7s1 import KP_DATA as KP_7S, ATOM_DATA as AT_7S
m7x = load_mod("/home/claude/process/kp_atoms_7x.py")
m8s = load_mod("/home/claude/process/kp_atoms_8s.py")
m8x = load_mod("/home/claude/process/kp_atoms_8x.py")
m9s = load_mod("/home/claude/process/kp_atoms_9s.py")
m9x = load_mod("/home/claude/process/kp_atoms_9x.py")

BOOKS = [
    ("7上","7S1", KP_7S,        AT_7S),
    ("7下","7S2", m7x.KP_DATA,  m7x.ATOM_DATA),
    ("8上","8S1", m8s.KP_DATA,  m8s.ATOM_DATA),
    ("8下","8S2", m8x.KP_DATA,  m8x.ATOM_DATA),
    ("9上","9S1", m9s.KP_DATA,  m9s.ATOM_DATA),
    ("9下","9S2", m9x.KP_DATA,  m9x.ATOM_DATA),
]

OUT  = pathlib.Path("/mnt/user-data/outputs")
OUT.mkdir(exist_ok=True)

all_kps, all_atoms, summary = [], [], {}
atom_counter = 1

for label, code, kps_raw, atoms_raw in BOOKS:
    kps = [dict(k, anchor_text_refs=k.get("anchor_text_refs",[])) for k in kps_raw]
    atoms = []
    for a in atoms_raw:
        atom = dict(a, atom_id=f"A_{atom_counter:07d}")
        atom_counter += 1
        atoms.append(atom)

    safe = label.replace("上","s").replace("下","x")
    with open(OUT/f"kp_{safe}.jsonl","w",encoding="utf-8") as f:
        for k in kps: f.write(json.dumps(k,ensure_ascii=False)+"\n")
    with open(OUT/f"atoms_{safe}.jsonl","w",encoding="utf-8") as f:
        for a in atoms: f.write(json.dumps(a,ensure_ascii=False)+"\n")

    summary[label] = {"kp_count":len(kps),"atom_count":len(atoms),
                      "kp_file":f"kp_{safe}.jsonl","atom_file":f"atoms_{safe}.jsonl"}
    print(f"  ✅ {label}  KP={len(kps):3d}  Atom={len(atoms):3d}")
    all_kps.extend(kps); all_atoms.extend(atoms)

# 全册合并
with open(OUT/"kp_ALL.jsonl","w",encoding="utf-8") as f:
    for k in all_kps: f.write(json.dumps(k,ensure_ascii=False)+"\n")
with open(OUT/"atoms_ALL.jsonl","w",encoding="utf-8") as f:
    for a in all_atoms: f.write(json.dumps(a,ensure_ascii=False)+"\n")

# 摘要
facet_dist = Counter(a["facet"] for a in all_atoms)
diff_dist  = Counter(a["difficulty"] for a in all_atoms)
type_dist  = Counter(k["type"] for k in all_kps)

summary_data = {
    "generated_at": datetime.now().isoformat(),
    "version": "2.0",
    "coverage": "7上7下8上8下9上9下（全6册）",
    "total_kp": len(all_kps),
    "total_atom": len(all_atoms),
    "avg_atom_per_kp": round(len(all_atoms)/len(all_kps),2),
    "books": summary,
    "facet_distribution": dict(facet_dist.most_common()),
    "difficulty_distribution": dict(diff_dist),
    "kp_type_distribution": dict(type_dist.most_common()),
}
with open(OUT/"dataset_summary.json","w",encoding="utf-8") as f:
    json.dump(summary_data,f,ensure_ascii=False,indent=2)

print(f"""
{'='*55}
全6册合并完成
  总KP数量：   {len(all_kps)}
  总Atom数量： {len(all_atoms)}
  平均Atom/KP：{len(all_atoms)/len(all_kps):.1f}

Atom facet分布：""")
for facet,cnt in facet_dist.most_common():
    pct = cnt/len(all_atoms)*100
    print(f"  {facet:<16} {cnt:4d}条  {pct:.1f}%")
print("\n难度分布：")
for d,cnt in diff_dist.items():
    print(f"  {d}：{cnt}条 ({cnt/len(all_atoms)*100:.1f}%)")
