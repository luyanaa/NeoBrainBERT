import re, sys
out = []
for arm in ["R0-D0","R0-D1","R0-D2clean","R0-D3","R0-D4","R0-D5"]:
    try:
        xs = [int(m) for m in re.findall(r"tok/s=(\d+)", open(f"logs/rcist/{arm}.log", errors="replace").read())]
    except FileNotFoundError:
        out.append(f"{arm} missing"); continue
    xs = xs[len(xs)//3:]
    if xs: out.append(f"{arm} mean={sum(xs)/len(xs):.0f} min={min(xs)} max={max(xs)} n={len(xs)}")
    else: out.append(f"{arm} nosteps")
print("\n".join(out))
