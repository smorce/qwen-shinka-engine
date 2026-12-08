# 参照（全幅 F.linear）が使う cublasLt のアルゴリズム（algoId=13, customOption=11）を
# 64 行に集めた W に当てたとき、参照とビット一致するかを調べる
import ctypes, sys, torch
from torch.nn import functional as F
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
from pathlib import Path
import nvidia.cublas
lib = Path(nvidia.cublas.__path__[0]) / "lib" / "libcublasLt.so.11"
lt = ctypes.CDLL(str(lib))
c_void_p, byref = ctypes.c_void_p, ctypes.byref
class Algo(ctypes.Structure): _fields_ = [("data", ctypes.c_uint64 * 8)]
class Heur(ctypes.Structure): _fields_ = [("algo", Algo), ("ws", ctypes.c_size_t), ("state", ctypes.c_int), ("waves", ctypes.c_float), ("res", ctypes.c_int * 4)]
def ok(s, what):
    assert s == 0, f"{what} -> status {s}"
handle = c_void_p(); ok(lt.cublasLtCreate(byref(handle)), "create")
desc = c_void_p(); ok(lt.cublasLtMatmulDescCreate(byref(desc), 68, 0), "desc")
opT, opN = ctypes.c_int32(1), ctypes.c_int32(0)
ok(lt.cublasLtMatmulDescSetAttribute(desc, 3, byref(opT), 4), "transa")
ok(lt.cublasLtMatmulDescSetAttribute(desc, 4, byref(opN), 4), "transb")
def layout(rows, cols, ld):
    l = c_void_p(); ok(lt.cublasLtMatrixLayoutCreate(byref(l), 14, ctypes.c_uint64(rows), ctypes.c_uint64(cols), ctypes.c_int64(ld)), "layout"); return l
N = 248320
Af, Bl, Cf = layout(1024, N, 1024), layout(1024, 1, 1024), layout(N, 1, N)
pref = c_void_p(); ok(lt.cublasLtMatmulPreferenceCreate(byref(pref)), "pref")
ws = ctypes.c_uint64(8519680); ok(lt.cublasLtMatmulPreferenceSetAttribute(pref, 1, byref(ws), 8), "pref ws")
for attr in (5, 6, 7, 8):  # MIN_ALIGNMENT_{A,B,C,D}_BYTES = 16（torch と同じ）
    al = ctypes.c_uint32(16); print("align attr", attr, lt.cublasLtMatmulPreferenceSetAttribute(pref, attr, byref(al), 4))
heur = (Heur * 8)(); nret = ctypes.c_int()
ok(lt.cublasLtMatmulAlgoGetHeuristic(handle, desc, Af, Bl, Cf, Cf, pref, 8, heur, byref(nret)), "heur")
def cfg(algo, attr):
    v = ctypes.c_int32(); w = ctypes.c_size_t(); lt.cublasLtMatmulAlgoConfigGetAttribute(byref(algo), attr, byref(v), 4, byref(w)); return v.value
for i in range(nret.value):
    print(i, "state", heur[i].state, "ws", heur[i].ws, "id", cfg(heur[i].algo, 0), "custom", cfg(heur[i].algo, 5))
algo = heur[0].algo
alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
def run(Wm, h, out, A, C):
    ok(lt.cublasLtMatmul(handle, desc, byref(alpha), c_void_p(Wm.data_ptr()), A, c_void_p(h.data_ptr()), Bl, byref(beta),
                         c_void_p(out.data_ptr()), C, c_void_p(out.data_ptr()), C, byref(algo), None, ctypes.c_size_t(0),
                         c_void_p(torch.cuda.current_stream().cuda_stream)), "matmul")
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight; del model
H = cache["hidden"].cuda()
h = H[0:1].contiguous(); out = torch.empty(N, dtype=torch.bfloat16, device="cuda")
run(W, h, out, Af, Cf)
print("full via Lt == F.linear:", torch.equal(out, F.linear(h, W)[0]))
A64, C64 = layout(1024, 64, 1024), layout(64, 1, 64)
hr = Heur()
print("algoCheck 64:", lt.cublasLtMatmulAlgoCheck(handle, desc, A64, Bl, C64, C64, byref(algo), byref(hr)), "ws", hr.ws)
g = torch.Generator(device="cuda").manual_seed(1)
bad = bad_flin = rows = 0
o64 = torch.empty(64, dtype=torch.bfloat16, device="cuda")
for t in range(10000):
    h = H[t:t+1].contiguous()
    ref = F.linear(h, W)[0]
    n = int(torch.randint(1, 65, (1,), generator=g, device="cuda").item())
    sel = torch.randperm(N, device="cuda", generator=g)[:n].sort().values
    sel = torch.cat([sel, sel[-1:].expand(64 - n)])
    Wg = W.index_select(0, sel)
    run(Wg, h, o64, A64, C64)
    bad += (o64.view(torch.int16) != ref[sel].view(torch.int16)).sum().item()
    bad_flin += (F.linear(h, Wg)[0].view(torch.int16) != ref[sel].view(torch.int16)).sum().item()
    rows += 64
torch.cuda.synchronize()
print(f"Lt algo(13/11) on 64 gathered rows: mismatches {bad}/{rows};  F.linear on same rows: {bad_flin}/{rows}")
