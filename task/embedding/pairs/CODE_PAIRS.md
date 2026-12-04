# 固定コードペア

コードの比較用に `code_pairs.json` の内容を整形しています。

## rename_only

### kv-window-rename

取得する KV の窓幅とスライスは同じ。

**left**

```python
def recent_kv(keys, values, position, window):
    start = max(0, position - window + 1)
    end = position + 1
    return keys[..., start:end, :], values[..., start:end, :]
```

**right**

```python
def recent_kv(k_cache, v_cache, step, span):
    lower = max(0, step - span + 1)
    upper = step + 1
    return k_cache[..., lower:upper, :], v_cache[..., lower:upper, :]
```

### temperature-rename

温度の下限と除算式は同じ。

**left**

```python
def scale_logits(logits, temperature):
    safe_temperature = max(temperature, 1e-5)
    return logits / safe_temperature
```

**right**

```python
def scale_logits(scores, tau):
    divisor = max(tau, 1e-5)
    return scores / divisor
```

### eos-rename

EOS までの接頭列を返す制御が同じ。

**left**

```python
def trim_eos(tokens, eos_id):
    for index, token in enumerate(tokens):
        if token == eos_id:
            return tokens[:index]
    return tokens
```

**right**

```python
def trim_eos(ids, stop_token):
    for offset, value in enumerate(ids):
        if value == stop_token:
            return ids[:offset]
    return ids
```

### gqa-rename

GQA の KV ヘッド複製と整形が同じ。

**left**

```python
def expand_kv_heads(states, replicas):
    batch, heads, length, width = states.shape
    expanded = states[:, :, None, :, :].expand(batch, heads, replicas, length, width)
    return expanded.reshape(batch, heads * replicas, length, width)
```

**right**

```python
def expand_kv_heads(cache, groups):
    bsz, kv_count, steps, channels = cache.shape
    view = cache[:, :, None, :, :].expand(bsz, kv_count, groups, steps, channels)
    return view.reshape(bsz, kv_count * groups, steps, channels)
```

## comment_only

### softmax-comment

安定化 softmax に説明を追加。

**left**

```python
import torch

def stable_softmax(scores):
    shifted = scores - scores.amax(dim=-1, keepdim=True)
    weights = torch.exp(shifted)
    return weights / weights.sum(dim=-1, keepdim=True)
```

**right**

```python
import torch

def stable_softmax(scores):
    """各行のスコアを確率分布に変換する。"""
    # 指数を取る前に行の最大値を引き、オーバーフローを防ぐ。
    shifted = scores - scores.amax(dim=-1, keepdim=True)
    weights = torch.exp(shifted)
    return weights / weights.sum(dim=-1, keepdim=True)
```

### causal-mask-comment

因果マスクの bool 値の意味を説明。

**left**

```python
import torch

def causal_mask(num_queries, num_keys, device):
    offset = num_keys - num_queries
    query_pos = torch.arange(num_queries, device=device) + offset
    key_pos = torch.arange(num_keys, device=device)
    return query_pos[:, None] >= key_pos[None, :]
```

**right**

```python
import torch

def causal_mask(num_queries, num_keys, device):
    """因果アテンションで参照できるキー位置を True にする。"""
    offset = num_keys - num_queries
    # 末尾のクエリを KV キャッシュ全体の位置に合わせる。
    query_pos = torch.arange(num_queries, device=device) + offset
    key_pos = torch.arange(num_keys, device=device)
    return query_pos[:, None] >= key_pos[None, :]
```

### rmsnorm-comment

RMSNorm の精度と型変換を説明。

**left**

```python
def rms_norm(hidden, weight, eps):
    states = hidden.float()
    rms_inv = (states.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (states * rms_inv).to(hidden.dtype) * weight
```

**right**

```python
def rms_norm(hidden, weight, eps):
    """最後の次元を RMS で正規化して重みを掛ける。"""
    # 二乗と平均を FP32 で計算し、正規化後に入力の型へ戻す。
    states = hidden.float()
    rms_inv = (states.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (states * rms_inv).to(hidden.dtype) * weight
```

### repeat-penalty-comment

反復ペナルティの符号ごとの補正を説明。

**left**

```python
import torch

def penalize_repeats(logits, seen_ids, penalty):
    picked = logits.gather(-1, seen_ids)
    adjusted = torch.where(picked < 0, picked * penalty, picked / penalty)
    return logits.scatter(-1, seen_ids, adjusted)
```

**right**

```python
import torch

def penalize_repeats(logits, seen_ids, penalty):
    """既出トークンのロジットを下げたテンソルを返す。"""
    picked = logits.gather(-1, seen_ids)
    # 負のロジットは乗算、非負のロジットは除算で下げる。
    adjusted = torch.where(picked < 0, picked * penalty, picked / penalty)
    return logits.scatter(-1, seen_ids, adjusted)
```

## same_algo_diff_impl

### decoder-lengths-impl

各デコード系列の長さをループと内包表記で取得。

**left**

```python
def decode_lengths(token_batches):
    lengths = []
    for sequence in token_batches:
        lengths.append(len(sequence))
    return lengths
```

**right**

```python
def decode_lengths(token_batches):
    return [len(sequence) for sequence in token_batches]
```

### first-eos-impl

左から最初の EOS を、条件付きループとジェネレータで線形探索。

**left**

```python
def find_eos(token_ids, eos_id):
    for index, token in enumerate(token_ids):
        if token == eos_id:
            return index
    return len(token_ids)
```

**right**

```python
def find_eos(token_ids, eos_id):
    matches = (index for index, token in enumerate(token_ids) if token == eos_id)
    return next(matches, len(token_ids))
```

### position-ids-impl

左パディングを除く累積位置を、ループと itertools で作成。マスクは 0 または 1。

**left**

```python
def position_ids(attention_mask):
    positions = []
    seen = 0
    for is_token in attention_mask:
        seen += is_token
        positions.append(seen - 1 if is_token else 0)
    return positions
```

**right**

```python
from itertools import accumulate

def position_ids(attention_mask):
    prefix_lengths = accumulate(attention_mask)
    return [total - 1 if valid else 0 for total, valid in zip(prefix_lengths, attention_mask)]
```

### prefix-block-impl

先頭から一致するキャッシュブロック数を再帰と反復で取得。入力は小規模なリスト。

**left**

```python
def shared_blocks(left_blocks, right_blocks):
    limit = min(len(left_blocks), len(right_blocks))

    def count(index):
        if index == limit or left_blocks[index] != right_blocks[index]:
            return index
        return count(index + 1)

    return count(0)
```

**right**

```python
def shared_blocks(left_blocks, right_blocks):
    for index, (left, right) in enumerate(zip(left_blocks, right_blocks)):
        if left != right:
            return index
    return min(len(left_blocks), len(right_blocks))
```

## optimized_version

### kv-preallocate-opt

同じステップ列を KV に格納。毎ステップの cat を容量確保とスライスコピーに変更。

**left**

```python
import torch

def collect_kv(kv_steps):
    cache = kv_steps[0].clone()
    for step in kv_steps[1:]:
        cache = torch.cat((cache, step), dim=-2)
    return cache
```

**right**

```python
def collect_kv(kv_steps):
    first = kv_steps[0]
    capacity = sum(step.shape[-2] for step in kv_steps)
    cache = first.new_empty((*first.shape[:-2], capacity, first.shape[-1]))
    offset = 0
    for step in kv_steps:
        end = offset + step.shape[-2]
        cache[..., offset:end, :].copy_(step)
        offset = end
    return cache
```

### temperature-inplace-opt

呼び出し側が破棄できるロジットを使い、除算結果の新規確保を省略。

**left**

```python
def scale_temperature(logits, temperature):
    return logits / max(temperature, 1e-5)
```

**right**

```python
def scale_temperature(logits, temperature):
    return logits.div_(max(temperature, 1e-5))
```

### project-batch-opt

出力射影を系列ごとの行列積からバッチ全体の行列積に変更。

**left**

```python
import torch

def output_projection(hidden, weight):
    per_sequence = [sequence @ weight.T for sequence in hidden]
    return torch.stack(per_sequence, dim=0)
```

**right**

```python
def output_projection(hidden, weight):
    batch, length, width = hidden.shape
    projected = hidden.reshape(batch * length, width) @ weight.T
    return projected.reshape(batch, length, weight.shape[0])
```

### finished-mask-opt

完了系列の強制 EOS を Python ループからテンソル一括代入に変更。

**left**

```python
def force_eos(logits, finished, eos_id):
    updated = logits.clone()
    for batch_index, done in enumerate(finished):
        if done:
            updated[batch_index].fill_(float("-inf"))
            updated[batch_index, eos_id] = 0
    return updated
```

**right**

```python
def force_eos(logits, finished, eos_id):
    updated = logits.clone()
    updated[finished] = float("-inf")
    updated[finished, eos_id] = 0
    return updated
```

## different_algo

### greedy-vs-topk

次トークンを貪欲に選ぶ方式と top-k から確率的に選ぶ方式。

**left**

```python
def next_token(logits, k):
    return logits.argmax(dim=-1)
```

**right**

```python
import torch

def next_token(logits, k):
    top_logits, top_ids = logits.topk(k, dim=-1)
    probabilities = torch.softmax(top_logits, dim=-1)
    sample = torch.multinomial(probabilities, num_samples=1)
    return top_ids.gather(-1, sample).squeeze(-1)
```

### length-bucket-lookup

ソート済み長さ境界を線形探索と二分探索で検索。

**left**

```python
def bucket_index(boundaries, length):
    for index, max_length in enumerate(boundaries):
        if length <= max_length:
            return index
    return len(boundaries)
```

**right**

```python
from bisect import bisect_left

def bucket_index(boundaries, length):
    return bisect_left(boundaries, length)
```

### top-score-ranking

全候補のソートと固定サイズのヒープで top-k 候補位置を取得。

**left**

```python
def rank_candidates(scores, k):
    indexed = enumerate(scores)
    ordered = sorted(indexed, key=lambda item: (-item[1], item[0]))
    return [index for index, _ in ordered[:k]]
```

**right**

```python
import heapq

def rank_candidates(scores, k):
    heap = []
    for index, score in enumerate(scores):
        candidate = (score, -index)
        if len(heap) < k:
            heapq.heappush(heap, candidate)
        elif k > 0 and candidate > heap[0]:
            heapq.heapreplace(heap, candidate)
    return [-index for _, index in sorted(heap, reverse=True)]
```

### symmetric-vs-asymmetric-quantization

推論前の量子化で対称 int8 とゼロ点付き uint8 を比較。

**left**

```python
import torch

def quantize_weights(weights):
    scale = weights.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
    integers = (weights / scale).round().clamp(-127, 127)
    return integers.to(torch.int8), scale, 0
```

**right**

```python
import torch

def quantize_weights(weights):
    lo = weights.amin(dim=-1, keepdim=True).clamp_max(0)
    hi = weights.amax(dim=-1, keepdim=True).clamp_min(0)
    scale = (hi - lo).clamp_min(1e-8) / 255
    zero_point = (-lo / scale).round().clamp(0, 255)
    integers = ((weights / scale).round() + zero_point).clamp(0, 255)
    return integers.to(torch.uint8), scale, zero_point
```
