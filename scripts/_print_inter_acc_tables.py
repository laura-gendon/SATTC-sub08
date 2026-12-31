import csv, os
root=r"D:\git\NeuroBridge\data\acc_ori_zero_noise_results_inter_seed42"
bands=["delta","theta","alpha","beta","low_gamma","gamma","high_gamma"]
print("=== INTER seed42 Original ===")
for sid in range(1,11):
  rows={r["condition"]:r for r in csv.DictReader(open(os.path.join(root,f"sub-{sid:02d}_ori_zero_noise_acc.csv"),encoding="utf-8"))}
  o=rows["original"]
  print(f"sub-{sid:02d}: Top1={float(o['top1']):5.1f}%  Top5={float(o['top5']):5.1f}%")
print("\n=== INTER Zero Top-1 ===")
print("sub   ori " + " ".join(f"{b:>7}" for b in bands))
for sid in range(1,11):
  rows={r["condition"]:r for r in csv.DictReader(open(os.path.join(root,f"sub-{sid:02d}_ori_zero_noise_acc.csv"),encoding="utf-8"))}
  ori=float(rows["original"]["top1"])
  zs=" ".join(f"{float(rows[f'zero_{b}']['top1']):7.1f}" for b in bands)
  print(f"{sid:02d}  {ori:5.1f} {zs}")
print("\n=== INTER Noise Top-1 ===")
print("sub   ori " + " ".join(f"{b:>7}" for b in bands))
for sid in range(1,11):
  rows={r["condition"]:r for r in csv.DictReader(open(os.path.join(root,f"sub-{sid:02d}_ori_zero_noise_acc.csv"),encoding="utf-8"))}
  ori=float(rows["original"]["top1"])
  zs=" ".join(f"{float(rows[f'noise_{b}']['top1']):7.1f}" for b in bands)
  print(f"{sid:02d}  {ori:5.1f} {zs}")
