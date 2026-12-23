import torch, hashlib, pathlib, json
from pathlib import Path

R = Path.cwd()


def load(p):
    x = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    return x


a = load("checkpoints/official/sonic_v1_1/last.pt")
b = load("experiments/t1_smoke/last.pt")
results = {}
for kind in ["policy_state_dict", "value_state_dict"]:
    u = a[kind]
    v = b[kind]
    print(kind, len(u), len(v), list(set(u) - set(v))[:10], list(set(v) - set(u))[:10])
    assert u.keys() == v.keys() and all(u[k].shape == v[k].shape for k in u)
    results[kind] = [len(u), sum(not torch.equal(u[k], v[k]) for k in u)]
print(results)
for line in Path("configs/repro/engine.sha256").read_text().splitlines():
    sha, path = line.split("  ", 1)
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
print("source verified")
Path("reports/audit.json").write_text(json.dumps(results, indent=2))
