"""Check the reported recovery boundary from score_fine.json using the standard library."""
import json
import math
import sys
from pathlib import Path


def maximize(f, a, b):
    for _ in range(42):
        left, right = a + (b-a) * .38196601125, a + (b-a) * .61803398875
        if f(left) > f(right):
            b = right
        else:
            a = left
    return (a+b)/2


def fit(data, interval=False):
    # Jeffreys penalized likelihood in the original intercept/slope coordinates.
    def profile(c):
        def likelihood(slope):
            loglike = w0 = w1 = w2 = 0
            for x, y in data:
                z = (x-c)*slope
                p = 1 / (1+math.exp(-z))
                loglike -= math.log1p(math.exp(-z if y else z))
                w = p*(1-p)
                w0 += w
                w1 += w*(x-c)
                w2 += w*(x-c)**2
            return loglike + .5*math.log(w0*w2 - w1*w1)
        return likelihood(maximize(likelihood, .001, 300))
    center = maximize(profile, .9, 1.1)
    if not interval:
        return center
    target = profile(center) - 3.841458820694124/2
    limits = []
    for edge in (.8, 1.2):
        hi, lo = edge, center
        if profile(hi) >= target:
            raise ValueError("Root outside search interval")
        for _ in range(28):
            mid = (hi+lo)/2
            if profile(mid) > target:
                lo = mid
            else:
                hi = mid
        limits.append((hi + lo)/2)
    return center, limits


if __name__ == "__main__":
    default = Path(__file__).parent / "score_files_2026-12-08" / "score_fine.json"
    source = Path(sys.argv[1]) if len(sys.argv)>1 else default
    rows = [r for r in json.loads(source.read_text(encoding="utf-8"))["per_run"] if r["half"] == "P300"]
    def selected(drop=None, undecided=None):
        return [(r["x_load"], (r["cls"] == "ABOVE") if r["cls"] != "UNDECIDED" else undecided)
                for r in rows if r["seed"] != drop and (undecided is not None or r["cls"] != "UNDECIDED")]
    print("Decision labels and nominal profile interval", len(selected()), fit(selected(), True))
    for seed in sorted(set(r["seed"] for r in rows)):
        print(f"Leave out seed {seed}", fit(selected(drop=seed)))
    for value in (False, True):
        print(f"Undecided classified as {'ABOVE' if value else 'BELOW'}", fit(selected(undecided=value)))
