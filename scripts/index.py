from prepare import *
import csv

split_keys = collections.defaultdict(dict)
groups = {}
with open("reports/pairs.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        k = r["key"]
        d = r["split"]
        if d in ("train", "val", "test", "historical"):
            assert groups.setdefault(family(k), d) == d
            split_keys[d][stem(k)] = dict(length=int(r["frames30"]), fps=30.0)
            assert (ds / "paired" / d / k[:6] / (stem(k) + ".pkl")).is_file() and (
                A / (stem(k) + ".pkl")
            ).is_file()
for d, x in split_keys.items():
    if d == "train":
        tmp = ds / "paired" / d / "metadata.part"
        joblib.dump(x, tmp)
        assert joblib.load(tmp) == x
        tmp.replace(tmp.with_suffix(".pkl"))
print({k: len(v) for k, v in split_keys.items()})
panel = json.load(open("configs/repro/panel.json"))
assert len(panel) == 96 and all(
    split(k) == "val" and stem(k) not in split_keys["train"] for k, _, _ in panel
)
print("zero family overlap. panel in val only.")
Path("state/index.done").write_text(time.ctime())
