"""Phase 4 boundary check: candidate decode_greedy vs seed eager reference.
Matrix: prompt lengths {1,16,512,4096} x generations {1,8,64} plus (512,256).
Exact token equality required (gate allows >=98%; we record the rate)."""
import importlib.util, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
from spike_common import build_input, load_model

HERE = Path(__file__).resolve().parent.parent

def load_candidate():
    spec = importlib.util.spec_from_file_location("candidate_phase3", HERE / "candidate_phase3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    model, tokenizer = load_model()
    cand = load_candidate()
    import spike_common
    seed = spike_common.load_initial()
    cells = [(1,1),(1,8),(1,64),(16,1),(16,8),(16,64),(512,1),(512,8),(512,64),(512,256),(4096,1),(4096,8),(4096,64)]
    results = []
    for plen, gen in cells:
        ids = build_input(tokenizer, plen)
        with torch.inference_mode():
            ref = seed._decode(model, None, ids, gen, None, False)
            out = cand.decode_greedy(model, ids, gen, eos_token_id=None)
        match = float((ref == out).float().mean()) if ref.shape == out.shape else 0.0
        ok = ref.shape == out.shape and bool((ref == out).all())
        results.append({"prompt": plen, "gen": gen, "exact": ok, "match_rate": match})
        print(results[-1], flush=True)
    allok = all(r["exact"] for r in results)
    Path(HERE / "BOUNDARY.json").write_text(json.dumps({"all_exact": allok, "cells": results}, indent=1))
    print("ALL_EXACT:", allok)
    return 0 if allok else 1

if __name__ == "__main__":
    raise SystemExit(main())
