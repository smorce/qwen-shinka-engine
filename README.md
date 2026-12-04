# qwen-shinka-engine

Qwen/Qwen3.5-0.8B 専用推論プログラム（カーネル／デコード手順）を SakanaAI/ShinkaEvolve で進化させるプロジェクト。
開発は 自作のエージェント管理ツールのスウォーム、実行はこのPC（WSL2 / RTX 4090）単体。

## 絶対条件
- 従量課金ゼロ：変異は Claude Code Pro / Codex Plus / Antigravity Free のサブスクのみ。Gemini API 不使用。評価はローカル実行のみ。
- 開発環境は uv の仮想環境のみ（/home/smorce/.local/bin/uv、uv 0.7.13）。システム環境への直接インストール禁止。
- GPUドライバは絶対に更新しない（現行 528.24）。合わない場合はライブラリ側の版をドライバに合わせて固定する。
- 非対話シェルでは PATH に ~/.local/bin と ~/.npm-global/bin が入らない。CLI は絶対パスで呼ぶこと（claude/codex は ~/.npm-global/bin、agy/uv は ~/.local/bin、nvidia-smi は /usr/lib/wsl/lib/nvidia-smi）。
- Codex を駆動するときは標準入力を閉じること（開いたままだと無限に待つ）。

## 前提確認（T1-1、総監督が実測済み 2026-12-04）
- RTX 4090 24GB、VRAM 空き 22,236 MiB（使用 1,919 MiB）— 開始条件クリア
- Claude Code 2.1.336 / Codex 0.172.0 / agy 1.5.23 / CUDA toolkit 12.0 / Python 3.12.3 / Node 22.21.0 / git 2.43.0 / uv 0.7.13
- ディスク空き 160G、メモリ 47G

## 構成
- shinka/ … (A) ShinkaEvolve 本体と改良（headless/antigravity 追加）
- task/ … (B) Qwen 用進化タスク（initial.py / evaluate.py / ベースライン計測）

## MVP 合格条件
1. ベースライン3種（HF Transformers / vLLM / SGLang）の実測値と生ログがある
2. 初期プログラムが精度の門（参照との一致条件）を通る
3. Shinka 5世代の記録（スコア推移・系統・設定一式）が残る
4. 従量課金ゼロの証跡（llm_models は headless のみ、埋め込みはローカル、APIキー未使用）

## 作業ガイドライン
全タスクは [GUIDELINES.md](GUIDELINES.md) に従うこと（合格条件の凍結、変更範囲の限定、上限の事前固定、秘密の扱い等）。
