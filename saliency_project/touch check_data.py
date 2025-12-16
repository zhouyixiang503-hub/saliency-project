import os

ROOT = "3-Saliency-TrainSet"

need = ["Stimuli", "FIXATIONMAPS"]

print("Checking dataset structure:\n")

for n in need:
    p = os.path.join(ROOT, n)
    print(f"{n}: {'OK' if os.path.isdir(p) else 'MISSING'} -> {p}")

if all(os.path.isdir(os.path.join(ROOT, n)) for n in need):
    cats = sorted([
        d for d in os.listdir(os.path.join(ROOT, "Stimuli"))
        if os.path.isdir(os.path.join(ROOT, "Stimuli", d))
    ])
    print("\nCategory count:", len(cats))
    print("First 5 categories:", cats[:5])
else:
    print("\nDataset structure is incomplete.")