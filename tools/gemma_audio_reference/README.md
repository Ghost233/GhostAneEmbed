# Gemma 音频塔外部参考与独立验收

本目录为 T36 Gemma 音频塔的外部参考采集/黑盒验收工具，仅外部验收使用本机 Python 环境；原生引擎与转换器运行时不链接 Python、不启动 Python 子进程。

- audio/：真实/确定性 WAV fixtures（16 kHz mono PCM_16）：0.8 s 440 Hz 音、0.5 s 220→1760 Hz chirp、1.6 s 1 kHz 音、macOS say Samantha 语音 2.671 s。
- generate_reference.py：使用官方 google/embeddinggemma-2 @ f9972ac... FP32 CPU PyTorch、官方 AutoProcessor + AutoModel 生成参考 768d 向量、音频 soft token 数、逐用例 log-mel f32 与 tone440 soft tokens。通过 --model-dir 与 --processor-dir 传入只读目录，脚本不写仓库默认路径。
- references/google-embeddinggemma-2/：audio_cases.json（6 条输入/预期/参考向量，SHA-256 8725b6a0…）、audio_manifest.json、*.mel.f32、audio-tone440-only.audio_tokens.f32。输入 fixture 与官方模型文件哈希记录在 manifest。
- collect_evidence.py：仅用 Python 标准库 + numpy，向真实 ghost-ane-embed HTTP /v1/embeddings 逐条发送 6 条官方参考输入，计算有限值、L2 范数、余弦并验证本地路径/data URI 逐字节一致、远程/非法媒体 400 与恢复；写机器可读证据 JSON。
- 运行示例：

    PYTHONPATH=/path/to/torchvision-overlay /path/to/gemma-ref-venv/bin/python \
      tools/gemma_audio_reference/generate_reference.py \
      --model-dir /path/to/read-only-official-model \
      --processor-dir /path/to/read-only-processor-configs \
      --out-dir tools/gemma_audio_reference/references/google-embeddinggemma-2

    /Volumes/外挂/cache/gemma-ref-venv/bin/python tools/gemma_audio_reference/collect_evidence.py \
      --base-url http://127.0.0.1:62739 --out-json docs/evidence/t36-gemma-audio-tower.json

原生端不依赖本目录脚本：gemma_audio_blackbox_tests 直接读取本目录的 WAV/f32 参考，在原生 C++/AudioToolbox 实现上逐值比较 log-mel 与有效 soft token 数。
