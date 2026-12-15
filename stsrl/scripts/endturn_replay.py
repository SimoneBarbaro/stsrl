"""Replay saved live End-Turn decisions: per-action prior / Q / visits at several budgets.

python -m stsrl.scripts.endturn_replay logs/live_az/endturn_states_*.jsonl --weights runs/az/a0_v1/weights/latest.pt
"""
import argparse, json
import numpy as np
from stsrl import slaythespire as sts
from stsrl.az.live_search import LiveSearcher


def desc(rs, i):
    d = sts.az.decode_action(rs, i)
    if d["battle"]:
        return f"{sts.SearchActionType(d['type']).name} src={d['src']} tgt={d['tgt']}"
    return str(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--weights", default="runs/az/a0_v1/weights/latest.pt")
    ap.add_argument("--budgets", default="64,256,1024")
    ap.add_argument("--c-scale", type=float, default=0.1)
    ap.add_argument("--q-floor", type=float, default=0.03)
    ap.add_argument("--limit", type=int, default=20)
    a = ap.parse_args()
    S = LiveSearcher(a.weights, budget=256, c_scale=a.c_scale, q_range_floor=a.q_floor)
    budgets = [int(b) for b in a.budgets.split(",")]
    k = 0
    for f in a.files:
        for line in open(f, encoding="utf-8"):
            if k >= a.limit:
                return
            rec = json.loads(line)
            rs, why = sts.az.run_state_from_json(rec["state"])
            if rs is None:
                print("skip:", why); continue
            k += 1
            st = rec["state"]
            st = json.loads(st) if isinstance(st, str) else st
            gs = st.get("game_state", st)
            cs = gs.get("combat_state", {})
            print(f"\n=== state {k}: floor {gs.get('floor')} energy {cs.get('player', {}).get('energy')} "
                  f"hand {[c['name'] for c in cs.get('hand', [])]}")
            for b in budgets:
                r = S.search(rs, budget=b)
                n = int(r["n_actions"]); q = np.asarray(r["root_q"]); N = r["root_n"]
                pri = np.asarray(r["prior_policy"]); imp = np.asarray(r["improved_policy"])
                vis = [i for i in range(n) if N[i] > 0]
                spread = (q[vis].max() - q[vis].min()) if vis else 0.0
                print(f"-- budget {b}: chose {desc(rs, int(r['action']))}  root net {r['root_net_value']:.4f}  Q spread over visited {spread:.4f}")
                for i in sorted(range(n), key=lambda i: -imp[i])[:6]:
                    print(f"   {desc(rs, i):34s} prior {pri[i]:.3f}  Q {q[i]:.4f}  N {N[i]:4d}  improved {imp[i]:.3f}")


if __name__ == "__main__":
    main()
