# VoXtream3 的 Snapdragon HTP 实验

2026-12-09。以本地 `llama.cpp` 的 `58e8414f5ae42a4f647051ae31d524a9d58526a6` 为实验基线。目标机为 MTN-AN80，SM6650，Android API 36。设备报告 Hexagon v73、4 个 DSP 线程、2 个 HVX、0 个 HMX、2 MiB VTCM。使用该分支已有的 llama/ggml Android 库和 v73 skel。

## 架构和运行边界

```text
流式文本 -> G2P -> 分解 IPA + 语言 ID -> PT -> 与时序帧对齐
参考音频 -> Mimi encoder -> 提示帧 KV          |
         -> ReDimNet2 -> 192 维说话人向量      v
上一帧 token + 256 维残差 -> TT -> 6 x 2050 联合 logits + 1024 hidden
                              |                     |
                    在 6 个时长状态中采样           |
                    再采样该状态下的语义 token      v
                          semantic + hidden -> DT 连续 3 步 -> 3 个声学 token
                                     DT 最后输出 + TT 投影 + AR codec latent
                                                      |
                                MoG MLP -> 选获胜分量 -> 256 维连续残差
                                                      |
                   semantic + 3 个声学 token + 残差 -> Mimi decoder -> PCM
```

Mimi 为 24 kHz、12.5 帧/s，每帧 80 ms，即 1920 个采样。模型保留 1 个语义码本和 3 个自回归声学码本。剩余 28 个声学码本以一个 256 维连续向量表示，该向量同时送入 Mimi 和下一帧 TT。MoG 用 3 层残差 MLP 产生特征，在 1024 个分量中选一个，只读取该分量的坐标投影和 256 x 64 基矩阵。默认 CFG 为 2，TT 和 DT 的两路状态须彼此独立，时长分布用条件路联合 logits 做 logsumexp，语义 token 用引导后的 logits。模型权重使用 CC BY-NC 4.0。 [论文](https://arxiv.org/html/2612.07804v1) · [模型配置和许可](https://huggingface.co/herimor/voxtream3/tree/80b7ba4b2f63a97942408ba07ededdefe1b30f6b) · [采样和 Transformer 实现](https://github.com/herimor/voxtream/blob/main/voxtream/utils/model.py)

| 组件 | 配置 | 官方 CPU 运行边界 |
| --- | --- | --- |
| PT | 6 层，d=1024，8 Q / 2 KV，FFN=4096 | PyTorch，支持音素前瞻。官方默认至少先等 3 个音素 |
| TT | 12 层，d=1024，16 Q / 4 KV，head=64，FFN=4096 | `temp_former-q8_0.gguf`，Llama，F32 embedding 输入。输出向量前 12300 项是联合 logits，后 1024 项是 hidden |
| DT | 2 层，d=1024，8 Q / 2 KV，head=128，FFN=4096 | `dep_former-q8_0.gguf`，Llama，每个音频帧内调用 3 次 |
| MoG | d=1024，3 层，FFN=4096，GEGLU | `mog_head-q8_0.gguf` 将 MLP 包在 Gemma2 中，使用零值注意力分支；分量选择和查表在 PyTorch |
| Mimi | decoder transformer 8 层，d=512，8 头，FFN=2048，窗口 250 帧 | `mimi_decoder_transformer-q8_0.gguf`，GPT-NeoX。封装包含输入扩维和输出还原，codec 卷积和参考音频编码由 PyTorch 处理 |

TT 同时保留提示音频 KV 和近期生成帧。窗口为 625 帧，约 50 秒。官方 GGUF 封装通过统一 KV cache 和额外复制 prompt key 来近似长窗提示偏置。此处短窗回放只验证双序列因果 KV；长窗提示复制、重建和流式音频由正式生成器处理。 [官方 GGUF 导出器](https://github.com/herimor/voxtream/blob/main/voxtream/utils/gguf/convert.py) · [官方运行时](https://github.com/herimor/voxtream/blob/main/voxtream/utils/gguf/backend.py) · [生成配置](https://github.com/herimor/voxtream/blob/main/configs/generator.json)

## 结果

TT 使用官方权重和固定生成的 F32 embedding，双路 CFG 批大小 2，F16 KV，Flash Attention 开启。每次 8 次预热后重置 KV，再跑 64 帧，两个序列每帧同一位置。时间含 llama decode 和 logits 同步，排除模型加载、输入生成和 dump。Q4 候选从官方 Q8_0 权重重数量化，保留 `output.weight`，体积由 212.62 MiB 降至 119.12 MiB。

| TT | KV | CPU 线程参数 | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: |
| Mac CPU Q8_0 | 统一 | 1 | 9.031 | 9.699 |
| SM6650 CPU Q8_0 | 统一 | 1 | 27.545 | 28.834 |
| SM6650 CPU Q8_0 | 统一 | 4 | 26.240 | 28.972 |
| SM6650 HTP Q8_0 | 统一 | 4 | 46.589 | 49.712 |
| SM6650 CPU Q8_0 | 分离 | 4 | 26.737 | 30.039 |
| SM6650 HTP Q8_0 | 分离 | 4 | 46.411 | 47.527 |
| SM6650 CPU Q4_0 | 统一 | 4 | 22.969 | 24.383 |
| SM6650 HTP Q4_0 | 统一 | 4 | 29.310 | 31.218 |

Mac 上两种 KV 布局和统一布局重跑均逐字节一致。SM6650 上两种 CPU KV 布局也逐字节一致。DSP profile 的 4 次图执行共记录 48 次 `FLASH_ATTN_EXT`、48 次 FFN gate/up 融合矩阵乘和 48 次 FFN down 矩阵乘。gate/up 加 down 约占 109 ms，约 27.3 ms/帧，明显大于这组短窗下 Flash Attention 的 1.1 ms/帧。

625 帧 Q8_0 回放以 `--frames 625 --context-frames 626 --threads 4` 运行，实际分配 1280 个统一 KV 单元。SM6650 CPU p50/p95 为 30.060/32.642 ms，HTP 为 54.015/68.353 ms。该运行覆盖窗口大小，未触发保留提示并重建缓存的长窗换页路径。

| 候选 vs 同机 CPU Q8_0 | hidden 相对 RMSE | 联合 logits 相对 RMSE | 时长 top-1 一致 | CFG 语义 top-1 一致范围 |
| --- | ---: | ---: | ---: | ---: |
| HTP Q8_0 | 3.65% | 3.07% | 100% | 81.25%–89.06% |
| CPU Q4_0 | 29.87% | 30.34% | 84.38% | 26.56%–39.06% |
| HTP Q4_0 | 29.79% | 29.99% | 85.94% | 23.44%–42.19% |

语义一致率按 6 个时长状态分别计算。时长 top-1 只用条件路 `logsumexp`。这两项是在固定输入上对拍，真实推理还会受 top-p/top-k、语速控制和前一帧采样影响。

MoG 简化图读取原版 GGUF 的 Q8_0 权重和 F32 norm，逐层检查零权重注意力输出后，直接执行三组 `RMSNorm -> GEGLU -> 投影 -> RMSNorm -> 残差` 和最终 RMSNorm，共 29 个节点。`mog-layout` 逐节点检查设备支持并直接提交图；CPU 和 HTP 都在计时前分配设备缓冲区，图同步的时延取 4 次预热后 31 次运行的分位数。

| SM6650 MoG MLP | CPU p50/p95 ms | HTP p50/p95 ms | CPU vs HTP RMSE |
| --- | ---: | ---: | ---: |
| 1 行 | 2.709 / 2.868 | 8.646 / 10.095 | 0.00872 |
| 2 行 | 3.653 / 3.799 | 8.829 / 9.204 | 0.00742 |

Mac 和 Android CPU 上，直接图和官方 Gemma2 路径双行输出逐元素相同。单行 RMSE 0.00292，与直接图按 1 行和 2 行运行时首行的差异相同。按当前 v73 实测，TT 和 MoG 默认选 CPU Q8_0。保留 HTP 路径用于显式测试。Q4 候选用于本次对拍，尚无音频质量数据支撑部署。

## 复现

命令从仓库根目录运行。需要 C++17、Python 3 + NumPy、已有的 CPU 和 Android llama/ggml 构建。Snapdragon 库构建见 [仓库说明](../README.md)。可在联网环境下载模型，并使用以下 SHA-256 校验。

```bash
exp=docs/backend/snapdragon/voxtream3-htp
repo=$PWD
out=$(mktemp -d)
rev=80b7ba4b2f63a97942408ba07ededdefe1b30f6b
hub=${VOXTREAM_HUB:-https://huggingface.co}
for file in temp_former-q8_0.gguf mog_head-q8_0.gguf voxtream_gguf.json; do
    curl -fL "$hub/herimor/voxtream3/resolve/$rev/$file" -o "$out/$file"
done
(cd "$out" && shasum -a 256 -c "$repo/$exp/weights.sha256")

common=(-std=c++17 -O2 -Wall -Wextra -Werror -Iinclude -Iggml/include)
for name in tt-replay mog-layout; do
    c++ "${common[@]}" "$exp/$name.cpp" -Lbuild-host-cpu/bin \
        -Wl,-rpath,"$PWD/build-host-cpu/bin" -lllama -lggml -lggml-cpu -lggml-base -o "$out/$name"
done
for kv in unified separate; do
    "$out/tt-replay" --model "$out/temp_former-q8_0.gguf" --device CPU \
        --kv "$kv" --dump "$out/mac-$kv.raw" >"$out/mac-$kv.log" 2>&1
done
cmp "$out/mac-unified.raw" "$out/mac-separate.raw"
"$out/mog-layout" "$out/mog_head-q8_0.gguf" CPU >"$out/mac-mog.log" 2>&1

build-host-cpu/bin/llama-quantize --allow-requantize --leave-output-tensor \
    "$out/temp_former-q8_0.gguf" "$out/temp_former-q4_0-keep-output.gguf" Q4_0 4 \
    >"$out/quantize.log" 2>&1
```

Android 示例用 NDK r28c (`28.2.13676358`) 链接本地 r29 构建的共享库。设置 `NDK` 为 NDK 根目录，`NDK_HOST` 为 `darwin-x86_64` 或 `linux-x86_64`，`ADB` 为要使用的 adb。使用与 `libllama.so` 同次构建的 `libc++_shared.so`。本次真机用的是 CMake build 中 `ship/` 的副本。

```bash
adb=${ADB:-adb}
clang="$NDK/toolchains/llvm/prebuilt/$NDK_HOST/bin/aarch64-linux-android34-clang++"
htp=build-adb/ggml/src/ggml-hexagon
remote=$("$adb" shell 'mktemp -d /data/local/tmp/voxtream3-htp.XXXXXX')
for name in tt-replay mog-layout; do
    "$clang" "${common[@]}" "$exp/$name.cpp" -Lbuild-adb/bin \
        -lllama -lggml -lggml-cpu -lggml-base -o "$out/$name.android"
done
"$adb" push "$out/tt-replay.android" "$out/mog-layout.android" "$out/"*.gguf \
    build-adb/bin/libllama.so build-adb/bin/libggml*.so \
    "$htp/libggml-htp-v73.so" "$htp/ship/libc++_shared.so" "$remote/"

"$adb" shell "cd '$remote' && sh -s" <<'ANDROID'
set -e
export LD_LIBRARY_PATH="$PWD" ADSP_LIBRARY_PATH="$PWD" GGML_HEXAGON_LIBHTP_DIR="$PWD"
chmod 755 ./*.android
for kv in unified separate; do
    for threads in 1 4; do
        ./tt-replay.android --model temp_former-q8_0.gguf --device CPU --kv "$kv" \
            --threads "$threads" --dump "q8-CPU-$kv-t$threads.raw" >"q8-CPU-$kv-t$threads.log" 2>&1
    done
    ./tt-replay.android --model temp_former-q8_0.gguf --device HTP0 --kv "$kv" \
        --threads 4 --dump "q8-HTP0-$kv.raw" >"q8-HTP0-$kv.log" 2>&1
done
for dev in CPU HTP0; do
    ./tt-replay.android --model temp_former-q4_0-keep-output.gguf --device "$dev" \
        --threads 4 --dump "q4-$dev.raw" >"q4-$dev.log" 2>&1
done
GGML_HEXAGON_PROFILE=1 ./tt-replay.android --model temp_former-q8_0.gguf --device HTP0 \
    --frames 3 --warmup 1 >tt-profile.log 2>&1
./mog-layout.android mog_head-q8_0.gguf HTP0 >mog.log 2>&1
ANDROID

for file in q8-CPU-unified-t4.raw q8-HTP0-unified.raw q4-CPU.raw q4-HTP0.raw tt-profile.log mog.log; do
    "$adb" pull "$remote/$file" "$out/$file"
done
for file in q8-HTP0-unified.raw q4-CPU.raw q4-HTP0.raw; do
    python3 "$exp/compare-tt.py" "$out/q8-CPU-unified-t4.raw" "$out/$file"
done
python3 scripts/snapdragon/ggml-hexagon-profile.py "$out/tt-profile.log" --filter 'FLASH_ATTN|MUL_MAT'
```

本轮主要回放文件的 SHA-256，可用于同平台同库重跑核对。其他 CPU 架构、编译选项或后端可能产生浮点差异。

| 文件 | SHA-256 |
| --- | --- |
| `mac-unified.raw` 和 `mac-separate.raw` | `a7ab11e5f7aff4a8fb7f3d11143dd892de80e5bf9806760f1a69bfcdb510e221` |
| `q8-CPU-unified-t4.raw` | `1074c718971fd28d442cbaa638bf21d825b3c44ffe7d85b7477d8dd656e1c7c4` |
| `q8-HTP0-unified.raw` | `1f063632123d976fb005255c86d38fa7e7b6243d939a9b78c3520a2f4a5d1e70` |
| `q4-CPU.raw` | `b82b2046ba4e33624b5ad313324815d4186c593b860414e109da9d3e140ec483` |
| `q4-HTP0.raw` | `6f297bf57e38ad9531b8b194dd25dd95e27e8b5d0e61d6fd9f9eb36161f6e4ee` |
| `temp_former-q4_0-keep-output.gguf` | `e6f198c8f9b1f3914a07a874b34b9c5975b879f025afbcd50ca59bde4d244858` |

## 端到端生成和 HTP worker

`run_voxtream.py` 沿用官方生成器的 G2P、提示编码、KV、采样和 Mimi 解码。默认四个 GGUF 栈用 CPU。若 Python 进程所在设备提供 ABI 匹配的 Hexagon 版 `libllama`，可用 `--lib-dir` 和 `--htp-stage tt|dt|mog|mimi` 为指定的 GGUF 栈申请 HTP0。无需设备端 Python 的实验路径使用 `--mog-worker`：Mac 送两行各 1024 个 F32 MoG 特征到 Android，手机用常驻 HTP 图计算并返回两行结果。CFG 特征混合、分量选择和 Mimi 仍由官方生成器执行。

普通话样例以官方 seed 42 和同一条英文提示录音运行，输出为 24 kHz 单声道 PCM。三次均为独立进程，首包时间含参考音频处理，RTF 含本地进程或 ADB 传输开销。

| 测试链路 | MoG worker 调用 | 首包 s | 生成耗时 s | 音频 s | RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方 Mac CPU | 0 | 2.294 | 3.097 | 2.800 | 1.106 |
| Mac CPU + 本机直接 MoG 图 | 36 | 4.942 | 5.790 | 2.800 | 2.068 |
| Mac CPU + USB 连接的 SM6650 HTP MoG 图 | 37 | 2.281 | 3.649 | 2.880 | 1.267 |

前两条 WAV 的 SHA-256 均为 `9eefcb162a98849f19c4087b4475d6f6b78d5adaff618ee00ba1d670fe902995`。HTP WAV 的 SHA-256 为 `73534fbf4f0f68e78b49e7d24cc53912ff2449a31c75779d8da3134ba313e410`。因此直接 MoG 图在这条 CPU 样例上保留了官方输出，HTP 路径能完整出声，输出与 CPU 不同。RTF 为单次观测，真实音频质量和手机整机延迟需要用对应的部署环境和语料衡量。

额外用 `--full-stream` 按片段输入带一个空格的 `今天天气很好， 我们出去走走。`，手机完成 32 次 MoG 调用，输出 31 帧、2.480 s 音频，首包 3.045 s，RTF 1.718。该 WAV 的 SHA-256 为 `e76b51d74509dbaabbd58a0d47f7945fb8420ff7fc30601ebb10e7c650fa4818`。

以下命令接上面的模型下载和 ADB 部署。macOS arm64 用 Python 3.11 和 eSpeak NG 1.52.0，依赖锁只覆盖本次普通话实验。用 `--no-deps` 避免安装本次环境上 PyPI 缺少发行物的 `renikud-onnx`。首次运行还需要访问 Hugging Face、GitHub 和 NLTK 数据。离线复现可用事先填充的 `HF_HOME`、`TORCH_HOME` 和 `NLTK_DATA` 缓存。

```bash
python3.11 -m venv "$out/venv"
py=$out/venv/bin/python
CMAKE_ARGS=-DLLAMA_BUILD=OFF "$py" -m pip install --no-deps -r "$exp/requirements-macos-arm64.txt"
for file in config.json dep_former-q8_0.gguf mimi_decoder_transformer-q8_0.gguf model_cpu.safetensors phoneme_vocab.json; do
    curl -fL "$hub/herimor/voxtream3/resolve/$rev/$file" -o "$out/$file"
done
(cd "$out" && shasum -a 256 -c "$repo/$exp/e2e-assets.sha256")

export NLTK_DATA="$out/nltk"
"$py" -m nltk.downloader -d "$NLTK_DATA" averaged_perceptron_tagger averaged_perceptron_tagger_eng cmudict punkt_tab
export ESPEAK_LIBRARY=$("$py" -c 'import espeakng_loader as e; print(e.get_library_path())')
export ESPEAK_DATA_PATH=$("$py" -c 'import espeakng_loader as e; print(e.get_data_path())')
export HF_HOME="$out/hf" HF_ENDPOINT="$hub" TORCH_HOME="$out/torch"
mimi_rev=2bfc9ae6e89079a5cc7ed2a68436010d91a3d289
mimi_name=tokenizer-e351c8d8-checkpoint125.safetensors
"$out/venv/bin/hf" download kyutai/moshiko-pytorch-bf16 "$mimi_name" --revision "$mimi_rev"
# The official generator looks up the default revision when loading Mimi.
mkdir -p "$HF_HOME/hub/models--kyutai--moshiko-pytorch-bf16/refs"
printf '%s' "$mimi_rev" > "$HF_HOME/hub/models--kyutai--moshiko-pytorch-bf16/refs/main"
export HF_HUB_OFFLINE=1

"$py" - "$out" <<'PY'
import json
import sys
from pathlib import Path
from voxtream.resources import find_file

out = Path(sys.argv[1]).resolve()
with open(find_file("configs/generator.json")) as f:
    config = json.load(f)
config.update(model_repo=str(out), gguf_dir=str(out), gguf=True, cpu_threads=4)
(out / "generator.json").write_text(json.dumps(config))
PY
prompt=$("$py" -c 'from voxtream.resources import find_file; print(find_file("assets/audio/english_female.flac"))')
rate=$("$py" -c 'from voxtream.resources import find_file; print(find_file("configs/speaking_rate.json"))')
launch=("$py" "$exp/run_voxtream.py" --config "$out/generator.json"
        --spk-rate-config "$rate" --prompt-audio "$prompt" --lib-dir "$repo/build-host-cpu/bin"
        --language cmn --text '今天天气很好，我们出去走走。')
"${launch[@]}" --output "$out/cpu-cmn.wav"

cat > "$out/mog-on-cpu" <<SH
#!/bin/sh
exec "$out/mog-layout" "$out/mog_head-q8_0.gguf" CPU --stdio
SH
chmod +x "$out/mog-on-cpu"
"${launch[@]}" --mog-worker "$out/mog-on-cpu" --output "$out/cpu-worker-cmn.wav"
cmp "$out/cpu-cmn.wav" "$out/cpu-worker-cmn.wav"

cat > "$out/mog-on-htp" <<SH
#!/bin/sh
exec "$adb" shell -T 'cd "$remote" && exec env LD_LIBRARY_PATH="\$PWD" ADSP_LIBRARY_PATH="\$PWD" GGML_HEXAGON_LIBHTP_DIR="\$PWD" ./mog-layout.android mog_head-q8_0.gguf HTP0 --stdio'
SH
chmod +x "$out/mog-on-htp"
"${launch[@]}" --mog-worker "$out/mog-on-htp" --output "$out/htp-cmn.wav"
"${launch[@]}" --text '今天天气很好， 我们出去走走。' --full-stream \
    --mog-worker "$out/mog-on-htp" --output "$out/htp-stream-cmn.wav"
```

记录的额外资源校验值为 eSpeak NG 1.52.0 发布源码包 `bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23`，`voxtream==0.3.0` wheel `e134c2585d1af96064f3a374e5b0ecdb240a99d99b38cdbb40cd9aced43e2bc4`，wheel 自带提示录音 `abc26a0c520a060e2e4cf561f2579ff000de5766941c595555c0fe0052491e8b`，Mimi checkpoint `09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50`，ReDimNet2 `b3-vb2+vox2+cnc2_v0-lm.pt` `b64989536ef8822447d72517ad9019b870a951e85a3f176f0ed42d2a4c3d811d`。 [VoXtream 包](https://pypi.org/project/voxtream/0.3.0/) · [Mimi 权重](https://huggingface.co/kyutai/moshiko-pytorch-bf16/tree/2bfc9ae6e89079a5cc7ed2a68436010d91a3d289) · [ReDimNet2](https://github.com/PalabraAI/redimnet2)
