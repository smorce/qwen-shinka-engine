# 実行時刻: 2026-12-04T03:22:23.414Z (UTC) / cwd: task/baseline
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 HF_HOME=$PWD/.venv-hf/hf-home .venv-hf/bin/python -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
m=AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-0.8B',dtype=torch.bfloat16,device_map='cuda')
print(type(m).__name__, sum(p.numel() for p in m.parameters())/1e6)
t=AutoTokenizer.from_pretrained('Qwen/Qwen3.5-0.8B'); print(type(t).__name__)
x=t('The capital of France is',return_tensors='pt').to('cuda')
o=m.generate(**x,max_new_tokens=10,do_sample=False); print(repr(t.decode(o[0])))
print(m.generation_config)
" 2>&1 | grep -v Warning | tail -30
