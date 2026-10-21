# DFlash2 接入 Strata 的实施规格（2026-10-20，Session 066 调研）

## 0. 为什么值得做

| 项 | MTP（现状） | DFlash2 |
|---|---|---|
| 起草方式 | **顺序**，每步一层 | **一次前向出 8 个 token**（非因果 + block 并行）|
| 每轮草稿数 | 2–3（`--mtp-max-t 2`）| **8**（`dflash.block_size = 8`）|
| 接受率（我们实测）| 0.833（Q4）/ 0.870（关 Q4），tokens/round 2.57 / **3.02** | 未知 ⇒ **必须实测** |
| 起草开销 | 3.024 ms/轮 | 未知（8 个一次算，理论上摊薄）|

**⇒ 若 DFlash2 的接受率接近 MTP 而 tokens/round 到 4–6，decode 从 ~70 tok/s 有翻倍空间。**
**⇒ 前提：先接通并实测接受率；接受率低于 0.5 则不值得。**

## 1. DFlash2 的架构（实测自 gguf 元数据，`scripts/gguf_arch.py`）

```
general.architecture              = dflash
dflash.block_count                = 5
dflash.block_size                 = 8
dflash.embedding_length           = 2560
dflash.feed_forward_length        = 7680
dflash.attention.head_count       = 32
dflash.attention.head_count_kv    = 8
dflash.attention.key_length       = 128
dflash.attention.value_length     = 128
dflash.attention.causal           = 0          ← 非因果：8 个位置互相可见
dflash.attention.sliding_window   = 2048
dflash.attention.sliding_window_pattern = [1,1,1,1,1]
dflash.attention.layer_norm_rms_epsilon = 1e-6
dflash.rope.freq_base             = 10000.0
dflash.conv_kernel_size           = 2
dflash.conv_group_size            = 16
dflash.selector_rank              = 256
dflash.selector_top_k             = 16
dflash.target_layers              = [6, 16, 26, 36, 46]
dflash.context_length             = 262144
张量数 81（5 层 × 若干 + selector + conv）
```

**⇒ 数据流（推断，需按张量名核对）**：
1. 取目标模型第 `[6,16,26,36,46]` 层的隐状态（各 [T][2560]）；
2. **selector**：把 5 个状态经 rank-256 投影 + 每 token top-16 选择，压成一段序列；
3. **5 层非因果 transformer**：embedding 2560、ffn 7680、GQA 32/8、head_dim 128、RoPE base 1e4、sliding window 2048、每层带 conv(k=2, group=16)；
4. 输出 8 个位置的 logits（词表与目标模型相同）⇒ 8 个草稿 token。

## 2. 在 Strata 里的接线点

| 需要的东西 | Strata 里现成的位置 |
|---|---|
| 逐层隐状态出口 | `q36_engine.cu` 的 `layer(...)` 末尾把 `hout`（= 下一层的 `attn_norm` 输入）传出；`forward()` 的层循环在 **1577 行**，可在循环里按 `l ∈ {6,16,26,36,46}` 保存 5 份 |
| 草稿前向的模板 | `forward_mtp(...)`（`q36_engine.cu:1611` 起）：加载 `m->mtp.*` 的权重、跑一层、`head_rows(..., 1, logits_m, pick_m)` 出草稿 token |
| 草稿权重的加载 | `mat(name)` + `mm()`（decode 走 `mmq → native_mmvq`）|
| graph 包装 | `graph_run(gm1, [&]{ forward_mtp(...); })`（1915 行）|
| 命令行 | `--mtp <dir>` / `--spec T` / `--mtp-max-t` / `--spec-min-p`（`generate.cpp`）|
| 验证闭环 | `--spec` 的 verify 窗口 + `commit()`（已支持任意 T 的 verify）|

**⇒ 因此最小侵入的实现路径**：
1. 新增 `--dflash <gguf>`（与 `--mtp` 互斥或可共存）；
2. 加载 5 层权重 + selector + conv（按 gguf 张量名）；
3. `forward()` 里保存 5 个 target 层隐状态（新增 5 个 [T][2560] 缓冲）；
4. 新增 `forward_dflash(T)`：selector + 5 层非因果块 ⇒ 8 个 logits 行；
5. 接到现有 verify 循环：草稿 8 个 ⇒ `graph_run(gv[9])` 一次验证 ⇒ `commit()`。

## 3. 验收链（与既有纪律一致）

1. **正确性**：DFlash 的输出与参考实现（llama.cpp 的 `draft-dflash`，注意它在 ROCmFPX 里需要 `ctx_other`，
   属另一条线）逐元素对比；或先在**单 token 输入**上与手算对比；
2. **接受率**：`drafts accepted X of Y (Z), N tokens per round`（引擎已有打印）
   ⇒ **与 MTP 的 3.02 对比**；低于 2.5 则不值得继续；
3. **tok/s**：1K 与 19K prompt 各 ≥6 次取中位；
4. **闸门**：`native_expert_parity` 0 failures；`gr_parity`；
5. **prefill 不劣化**：19K ≤15.4 s（DFlash 不影响 prefill，但要复验）；
6. **磁盘**：DFlash2 1.2 GB，`/models` 只读，无大中间产物。

## 4. 风险与判停条件

| 风险 | 判停 |
|---|---|
| 词表不匹配 | 先离线校验：vocab size、add_bos、id 5..min 的 token 文本逐一相等 |
| 接受率低（<2.5 tokens/round）| **停**，不值得继续 |
| 8 个草稿的 verify 窗口 T=9 太贵 | 实测 t2 最优的先验说明"更多草稿更慢" ⇒ 若 DFlash 的 8 个也这样，则**只取前 3–4 个草稿** |
| 非因果 + conv 的实现错误 | 用 llama.cpp 的 `common_speculative_impl_draft_dflash` 作参照（`ROCmFPX/common/speculative.cpp:910+`）|

## 5. 工作量估计

- 权重加载 + selector：1–2 轮
- 5 层非因果块 + conv：2–3 轮
- 接到 verify 循环 + 首轮正确性：1–2 轮
- 调参与验收：2 轮
**⇒ 合计 6–9 轮**，且中途任何一步接受率不达标就停。

## 6. 前置结论（本会话已确证）

- Strata **没有任何 DFlash 代码**（`grep -rli dflash src include` 零结果）⇒ 属于**新增模块**，不是接线；
- DFlash2 的 gguf **元数据完整可读**，架构如下（见 §1）；
- **ROCmFPX 的实现可作参照**，但那条线本身在 `-md` 初始化上缺 `ctx_other`（另一条线的问题，不影响这里）；
- 我们现有的 MTP 已经把 tokens/round 做到 3.02（关 Q4）/2.57（Q4），**这是 DFlash 必须超过的基线**。

## 7. 兼容性校验（2026-10-20 实测）

| 项 | 目标模型 `...-ple16-denseq4k.gguf` | DFlash2 | 结论 |
|---|---|---|---|
| `general.architecture` | `qwen4exp` | `dflash` | 不同架构（预期）|
| `*.embedding_length` | **2560** | **2560** | ✅ 宽度一致 |
| `general.base_model.0.name` | — | **`Qwen3.8 Flash Next`** | ✅ **草稿正是为此模型训练** |

**⇒ 由 base_model 匹配 + 同宽度推断词表一致；**接线时必须再逐一比对**(vocab size、add_bos、id 5..min 的 token 文本)。**

## 8. 加载路径可以复用 `--ple-gguf`

Strata 已有"加载**独立第二个 gguf**"的先例——`--ple-gguf <file>`（PLE 嵌入表）：
同一套 gguf 读取、同一套 `mat()` 权重装载。**⇒ `--dflash <file>` 应照此模式实现**，
把工作量从"新建加载器"降到"复用 ple-gguf 路径 + 新前向 + selector"。

**建议的实现顺序（风险递增）**
1. `--dflash` 参数 + 用 ple-gguf 的路径打开并列出 81 个张量（不跑前向）⇒ **1 轮，可验证**；
2. 按名字装载 5 层 + selector + conv 权重到 VRAM（打印总量，应与 1.2 GB 吻合）⇒ **1 轮**；
3. selector 前向：5 份 [T][2560] → rank-256 → top-16（单测对拍）⇒ 1–2 轮；
4. 5 层非因果块 + conv（参照 `ROCmFPX/common/speculative.cpp:910+`）⇒ 2–3 轮；
5. 接 verify 循环 + 接受率实测 ⇒ 1–2 轮。

## 9. 张量清单（实测 81 个，`gguf_arch.py` + 自写解析器）——架构已完全确定

```
selector_hidden.weight          [2560, 256]
selector_predecessor.weight     [256, 248320]      <- 248320 = 目标词表  => 词表一致的直接证据
selector_successor.weight       [256, 248320]
fc.weight                       [12800, 2560]      <- 12800 = 5 x 2560  => 5 层拼接后降维
enc.output_norm.weight          [2560]
每层 (x5):
  attn_conv_proj [2560,640]   attn_conv_base [2560,2,2]     <- 块内位置卷积, k=2
  ffn_conv_proj  [2560,640]   ffn_conv_base  [2560,2,2]
  attn_q [2560,4096] (32x128)  attn_k [2560,1024]  attn_v [2560,1024] (8x128)
  attn_q_norm [128]  attn_k_norm [128]  attn_output [4096,2560]
  ffn_gate [2560,7680]  ffn_up [2560,7680]  ffn_down [7680,2560]
  attn_norm [2560]  ffn_norm [2560]
张量类型 t30 = BF16(与文件名一致)
```

**推定数据流**
1. 目标层 `[6,16,26,36,46]` 的隐状态（各 [T][2560]）拼成 [T][12800] ⇒ `fc` 降到 [T][2560]；
2. `selector_hidden` + **前/后一个 token 的嵌入**（`selector_predecessor`/`selector_successor`，词表 248320）
   算出 rank-256 的软选择权重（`selector_top_k = 16`）；
3. 5 层非因果块，每层 `attn(+attn_conv) → ffn(+ffn_conv)`，conv 在块内 8 个位置上做 k=2、group=16；
4. 输出 8 个位置的全词表 logits ⇒ 8 个草稿 token。

**⇒ 词表已直接确认（248320）**，不再需要推断。

## 10. 下一步的可执行清单（按张量名）

| 步 | 动作 | 验收 |
|---|---|---|
| 1 | 用 ple-gguf 路径打开 dflash gguf，按名查这 81 个张量 | 81/81 命中、类型 t30=BF16 |
| 2 | 装载到 VRAM（BF16） | 总量 ≈1.2 GB |
| 3 | `fc` + `selector_*` 前向（一支单测：随机 [T][12800] → [T][2560] → rank-256 权重） | 与手算一致 |
| 4 | 单层「attn + attn_conv」前向（非因果掩码 + k=2 conv） | 与参照实现一致 |
| 5 | 5 层堆叠 + `enc.output_norm` ⇒ 8 行 logits | 端到端最小形状对拍 |
| 6 | 接 verify 循环（草稿 8 ⇒ `graph_run(gv[9])`） | 接受率 vs MTP 基线 3.02 |

**⇒ 参照实现：`ROCmFPX/common/speculative.cpp:910+`（`common_speculative_impl_draft_dflash`），
注意它读 `dflash.block_size` 并区分 `is_dflash2`，与本文件的 `block_size = 8` 对应。**

## 11. selector 的确切公式（读自参照实现 `ROCmFPX/src/models/dflash.cpp:483-532`）

```
candidates = top_k(logits, top_k=16)                    # 基础 logits 的 top-16 候选
unary      = gather(logits, candidates)                 # 候选各自的 logit 值
gate       = selector_hidden^T @ t_embd                 # [rank=256] 每位置
successor  = selector_successor[candidates]             # [256, 16]
predecessor= selector_predecessor[pred_token]           # [256, n_pred]
cond       = predecessor * gate(broadcast)              # [256, ...]
score      = successor^T @ cond                         # [16, 16] 配对
score      = score + unary                              # (下一步相加,见 532 行之后)
pick       = argmax_j score[., j]                       # 每位置选一个候选 ⇒ 草稿 token
```

**⇒ 结构上是**低秩双线性 bigram**：`score(j | prev) = <emb_next[j], gate ⊙ emb_prev[prev]> + unary[j]`，
rank = 256 把 248320 维的嵌入压到 256 ⇒ **一次 matmul 就能算**，不是每 token 一次 transformer。**

**⇒ 5 层 transformer（`blk.0..4`）的职责是**精化 8 个位置的隐状态**以给出更好的 logits，
不是顺序起草 —— 这正是"一次前向出 8 个 token"的来源。**

**⇒ 实现要点（第 3 步）**
- `t_embd` = 目标模型该位置的嵌入（2 个位置 = pred/cur）；
- `gate` 只需 [rank] 一次矩阵乘（[2560,256]ᵀ × [2560]）；
- `get_rows` 是词表查表（248320 行 × 256 列），**只取 16 + n_pred 行** ⇒ 便宜；
- 位置间无依赖 ⇒ **可一次批量算 8 个位置**（与参照实现注释一致）。

## 12. 关键实现顺序（据此修正）

第 3 步不再是"写一个前向"，而是三小块：①`gate = selector_hiddenᵀ × embd`（1 个 matmul）；
②`score = successorᵀ × (predecessor ⊙ gate)`（2 次查表 + 1 个 matmul）；③`+unary` 后取 argmax。
**⇒ 单测可以用随机权重 + 手工算一遍对照，不需要真实数据。**

## 13. conv 的确切公式（读自参照实现 `ROCmFPX/src/models/dflash.cpp:405-450`）

**结论：这是"动态权重的深度卷积"（depthwise conv），不是普通卷积。**

```
n_groups = n_embd / conv_group_size = 2560 / 16 = 160
conv_proj [n_embd=2560, 640]  ⇒ 640 = n_groups(160) × kernel(2) × sides(2)
每侧 side ∈ {0, 1}：
  coeffs      = conv_proj 输出 reshape [160, 2, 2, n_tokens] 后取 [.., side]
  coeff_all   = coeffs 沿组广播到 group_size=16 → [16, 160, 2, n_tokens]
  base_side   = conv_base[16, 160, 2]（该侧）
  weight_all  = coeff_all + base_side                      ← 动态系数 + 静态基
  result     += weight_all[tap] ⊙ blocks[pos - tap]        ← 在块内位置上 k=2 深度卷积
```

**⇒ 关键点**
1. **`conv_base` 是 `[n_embd, kernel, 2]` = `[2560, 2, 2]`**，按 `[group_size, n_groups, kernel]` 重排后与动态系数**相加**；
2. **滤波器是动态的**（由 `conv_proj` 从当前隐状态算出）⇒ 这层不是固定卷积，是"输入相关的卷积"；
3. **两侧（sides）**分别卷积后（推测）相加或拼接 —— 参照实现在 `side ∈ {0,1}` 上循环，具体合并方式需读 450 行之后；
4. 卷积方向是**块内位置维**（block_size = 8），不是通道维 ⇒ 每个通道独立、只跨位置。

**⇒ 第 4 步实现顺序**：① `conv_proj` 的 matmul（2560→640）；② reshape/广播成动态滤波器；
③ 加 `conv_base`；④ 跨 8 个位置做 k=2；⑤ 两侧合并（待读 450+ 确认）。
**⇒ 单测仍用随机权重 + CPU 参考，T = block_size = 8。**

## 14. 完整的层规格（读自 `dflash.cpp:694-775`）—— 实现已是机械工作

```
每层（5 层相同）:
  # attention
  hn   = rms_norm(inpL, attn_norm)
  dyn  = conv_proj(hn)                          -> [640, T]
  hn   = conv(hn, dyn, conv_base_attn, side=0)   # 注意力前的动态卷积
  Q,K,V = wq(hn), wk(hn), wv(hn)
  Q    = per-head rms_norm(Q, q_norm);  K = per-head rms_norm(K, k_norm)
  Q,K  = rope(Q), rope(K)
  cur  = attn(Q,K,V) @ wo                        # 非因果 + KV cache
  cur  = conv(cur, dyn, conv_base_attn, side=1)  # 注意力后，同一组 dyn
  ffn_inp = cur + inpL
  # ffn
  cur  = rms_norm(ffn_inp, ffn_norm)
  dyn2 = ffn_conv_proj(cur)
  cur  = conv(cur, dyn2, conv_base_ffn, side=0)
  cur  = ffn_gate/up/down(cur)                   # SILU, parallel
  cur  = conv(cur, dyn2, conv_base_ffn, side=1)
  inpL = cur + ffn_inp
# 收尾
t_embd = rms_norm(inpL, output_norm)
logits = lm_head(t_embd)     # <-- 目标模型的 output.weight
```

**⇒ conv 的完整定义（`build_dflash2_conv`）**：
```
out[p] = Σ_{tap=0..1} (coeff[.., tap, side, p] + conv_base[.., tap, side]) ⊙ hidden[p - tap]
        （p - tap < 0 时补零 ⇒ 沿块内位置的因果深度卷积）
coeff = conv_proj(hidden) reshape [n_groups=160, 2 taps, 2 sides, T]，每侧沿组广播 group_size=16
```

## 15. 🔴 `ctx_other` 的真正原因 —— 而且对 Strata 是好消息

草稿**没有自己的 lm_head**：`dflash.cpp:773` 用 `model.output`，而这个 `output` 是**目标模型的**
（`ctx_other` 机制就是为了借它）。

**⇒ 对 Strata 反而更省事**：`m->head`（`output.weight`）已经加载、`head_rows()` 现成
⇒ **不需要额外的 lm_head 权重，也不需要 `ctx_other` 那套上下文共享机制**：
草稿只负责把 8 个位置的 `t_embd` 算出来，然后**直接复用 Strata 已有的 `head_rows(t_embd, 8, logits, picks)`**。

**⇒ 这使得 Strata 侧的接入比 llama.cpp 那条线更简单（少了 ctx 共享这一层）。**

## 16. 剩余实现清单（全部机械）

| # | 内容 | 输入 → 输出 |
|---|---|---|
| 1 | `conv_proj` matmul | [2560,T] → [640,T] |
| 2 | 动态深度卷积（含 conv_base、2 侧、k=2、零填充）| [2560,T] → [2560,T] |
| 3 | attn：Q/K/V + per-head q/k norm + rope + **非因果** + wo | [2560,T] → [2560,T] |
| 4 | ffn：gate/up/down（SILU）| [2560,T] → [2560,T] |
| 5 | 5 层堆叠 + output_norm | → [2560,8] |
| 6 | 复用 `head_rows` 出 8 行 logits | [2560,8] → [8, 248320] |

**⇒ 只差一个决定：非因果注意力的实现方式（8 个位置全可见 ⇒ 一个 8×8 的小注意力，
可用现有的 `k_attn_prep`/decode 路径改造，或写一个 8 行的专用小内核 —— 后者更简单）。**

## 17. 单层组装的直译骨架（现成件 + 已验证内核）

**已验证的三个新内核**（都在 `probes/` 里，逐元素通过）：
| 内核 | 文件 | 验证 |
|---|---|---|
| selector gate / 双线性打分 / argmax | `dflash_sel_test.cu`、`dflash_sel2_test.cu` | 0/256、0/16、pick MATCH |
| 动态深度卷积（2 侧、k=2、零填充） | `dflash_conv_test.cu` | **0 / 20480** |
| 非因果 GQA 注意力 | `dflash_attn_test.cu` | **0 / 32768** |

**每层的组装（可直接翻成 C++，`W` 是该层权重、`xn` 是当前隐状态 [2560][8]）**：

```cpp
// ---- attention ----
rms_norm(hn, xn, W.attn_norm);                       // 现成: k_rms
matmul(dyn, W.attn_conv_proj, hn);                   // 现成: mm()  → [640][8]
dconv(hn, hn, dyn, W.attn_conv_base, side=0);        // 已验证: dflash_conv_kernel
matmul(q, W.attn_q, hn);                             // → [4096][8]  (32 头 × 128)
matmul(k, W.attn_k, hn);                             // → [1024][8]  (8 头 × 128)
matmul(v, W.attn_v, hn);                             // → [1024][8]
rms_norm_per_head(q, W.attn_q_norm);                 // 现成: 每头 128 维归一化
rms_norm_per_head(k, W.attn_k_norm);
rope(q, k, pos=块内位置 0..7);                        // 现成: k_attn_prep 的 rope 部分
attn_non_causal(o, q, k, v);                         // 已验证: dflash_attn_kernel
matmul(cur, W.attn_output, o);                       // → [2560][8]
dconv(cur, cur, dyn, W.attn_conv_base, side=1);      // 已验证: 同一组 dyn
add(ffn_inp, cur, xn);                               // 残差
// ---- ffn ----
rms_norm(cur, ffn_inp, W.ffn_norm);
matmul(dyn2, W.ffn_conv_proj, cur);                  // → [640][8]
dconv(cur, cur, dyn2, W.ffn_conv_base, side=0);
matmul(gate, W.ffn_gate, cur); matmul(up, W.ffn_up, cur);
silu_mul(cur, gate, up);                             // 现成: SILU + 并行
matmul(down, W.ffn_down, cur);                       // → [2560][8]
dconv(cur, cur, dyn2, W.ffn_conv_base, side=1);
add(xn_next, down, ffn_inp);                         // 残差
```

**5 层之后**：`rms_norm(t, xn, W.output_norm)` ⇒ **`head_rows(t, 8, logits, picks)`**（现成，用目标模型的 `output.weight`）
⇒ 8 行 logits ⇒ 每行 argmax 得 8 个草稿 token。

**⇒ 结论：新代码只有三个内核（都已完成并验证），其余全是引擎已有的原语。**
**⇒ 下一步：把这段骨架落成 `src/qwen35/dflash.cu`（新文件），先做**单层的独立对拍**（随机权重 + CPU 参考，T=8），
再进引擎做主循环。**

## 18. 🔴 组装级对拍抓到的第一个问题：rope 段

补完"注意力段"的 CPU 参考后（从 conv 输出重建 q/k/v → per-head rms → rope → 非因果 softmax），实测：

```
layer ran: invalid argument                       <- 某个 launch 失败
assembly stage 1-2: differ 0 / 20480  worst 0     <- 仍然正确
assembly stage 3 (q after rope):   differ 31285 / 32768  worst 1.222
assembly stage 3 (attention out):  differ 32341 / 32768  worst 0.1256
```

**⇒ rope 之后的 q 几乎全错 ⇒ 问题在 rope 段（`nrot` 的取值 / half 的划分 / 与参照的约定），或该段之前某次 launch
失败导致 q 未被改写。**注意 `invalid argument` 说明**确实有一次 launch 没跑起来** —— 必须先定位它，再谈数值。

**⇒ 这验证了"组装级对拍"的价值**：三个内核各自 0 差异，但串到 rope 这一步就暴露了不一致。

**⇒ 下一步（明确）**：① 逐个检查该段的 launch 配置（`k_rope<<<dim3(T, NH), 128>>>`、
`k_rms_head<<<dim3(T, nh), 128>>>`）与共享内存/寄存器限制；② 用 `hipGetLastError()` 在每个 launch 后单独检查，
定位是哪一个返回 `invalid argument`；③ 再对齐 rope 的 `nrot`（元数据里没有单独的 rope 维度，需按 `key_length=128`
与参照实现的 rope 约定推断 —— **`nrot=64` 是我假设的，可能就是错的那一点**）。

## 19. rope:内核在任意 nrot 下都正确，所以约定要由 hparams 定

`probes/dflash_rope_test.cu` 用 NeoX 的 rotate_half 约定（配对 (d, d + nrot/2)）分别按 nrot=64 与 nrot=128 与 CPU 参考对拍：

```
nrot=64  : differ 0 / 32768  worst 0
nrot=128 : differ 0 / 32768  worst 0
```

**⇒ 两者都 0 差异(因为内核与参考用同一公式)** ⇒ 这个测试**不能**判定模型用哪个 nrot,只能证明**公式实现是对的**。

**⇒ nrot 的来源**:参照实现用 `hparams.n_rot()`,而 llama.cpp 的默认是 `n_embd_head_k`(这里是 **128**);
DFlash2 的元数据里**没有** `*.rope.dimension_count` ⇒ **应取 128**。

**⇒ 因此第 18 节那次失败("rope 后 31,285/32,768 处不符 + invalid argument")**不是 rope 公式错**:
我的内核与参考当时都用 64,应当一致 ⇒ 真正的缺陷在别处,最可能是**那次 `invalid argument` 的 launch**
(某个 kernel 根本没跑,导致 q 未被改写)或**组装时的 head 布局**。

**⇒ 下一步(收窄到两点)**
1. **逐 launch 检查 `hipGetLastError()`**,定位 `invalid argument` 是哪一个 kernel(`k_rms_head` 的 `dim3(T, nh)` 与
   `k_rope` 的 `dim3(T, nh)` 都是二维 grid,需确认没有超限或参数错位);
2. **把 nrot 改成 128**(与 `hparams.n_rot()` 的默认一致)后重跑组装对拍。

## 20. 捕获语义:一个待实测判定的分歧

**参照实现里 selector 的输入是 draft 自己的 `t_embd`**:
```
dflash.cpp:  res->t_embd = cur;                       // 5 层 + output_norm 之后
             gate = build_lora_mm(selector_hidden, res->t_embd);   // 后置
```
⇒ **selector 不是输入路径的一部分,`fc [12800, 2560]` 才是 5 个目标层状态的入口。**

**分歧点**:5 层状态该取"原始 block 输出"还是"已归一化的下一层输入"?
- 参照 llama.cpp 的通用结构:`inpL` 是**原始** block 输出,`build_norm(inpL, attn_norm)` 在下一层内部做
  ⇒ 捕获应为**原始**;
- Strata 的 `layer(..., hout)` 里 `hout` 收到的是 `k_moe_out` 的输出,即 **`norm(attn_out + resid, 下一层 attn_norm)`**
  ⇒ 我目前的钩子拿到的是**已归一化**的值。

**⇒ 判定方式(可靠、便宜):两种变体各跑一次,比接受率。** 跑法:①现状(归一化后);②在 `layer()` 内
`k_moe_out` 之前把 `attn_out + resid` 拷出来(需要在内核侧分流,约 10 行)。
**⇒ 先做①;若接受率明显低于 MTP 的 3.02,再试②。** 这样最多两次测量就能定,不需要读更多代码。

**⇒ 注意**:这直接影响"能否用",所以必须在报接受率**之前**解决;否则会拿一个语义错配的数字下结论。

## 21. 第 ⑥ 步的集成规格(实测确认的落点)

**执行路径已确认是 `generate.cpp`,不是 `qwen35::run`**(判据:`--mtp <目录>` 在后者打印 "ignoring",而真实运行成功加载 MTP)。
**因此 `--dflash` 的加载在 `generate.cpp`,`g_weights`(name→ptr)在其全局可见** —— 已实测:`strata dflash: 81 tensors, 1206.4 MB resident`
与同一次运行 `decode 8 tokens -> 31.90 tok/s`。

**草稿源的接口形状(照现有 `SuffixDrafter`)**
```cpp
// include/strata/spec/suffix_drafter.hpp
int propose(int max_k, int32_t* out);          // CPU、基于 token 历史
int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);
```

**DFlash 的草稿源与它有两处本质差别**
1. **需要 GPU 前向**:`fc → selector → 5 层 → output_norm → head_rows`,不是纯 CPU 查表;
2. **依赖"刚跑完的 verify pass"**:输入是那 5 个目标层隐状态,**必须在 forward 之后、下一个 forward 之前取**。

⇒ **所以不能直接实现成 `SuffixDrafter` 的姐妹类**,而应在 decode 循环里**显式插入**:
```
gv[T](forward, 填 dflash_states)          // 现有 verify pass
  ↓
forward_dflash_draft(8, true)             // 已实现:8 行 logits → pick_m
  ↓
把 pick_m 的 8 个 token 填进草稿缓冲      // 待接:与 MTP/lookup 的草稿合并策略
  ↓
下一次 gv[9](verify 8 草稿)               // 现有窗口,支持任意 T
```

**待接的那一处是"草稿合并策略"**:现有代码里 MTP 与 lookup-chain 已经有一套合并(`--lookup-chain` 把 lookup 接在
MTP 之后,并受 `--spec-min-p` / draft_policy 约束)。**DFlash 的 8 个草稿应当作为第三条源接入同一处**,
而不是另开一条并行路径 —— 否则三者的接受率统计会不一致。

**验收(按 §3)**
| 项 | 判据 |
|---|---|
| 正确性 | 先跑 `--dflash` 且**不启用**它的草稿(只加载),确认输出与基线逐字节相同 |
| 接受率 | `drafts accepted X of Y` ⇒ **X/Y per round vs MTP 的 3.02**;低于 2.5 即停 |
| 语义 | 若接受率异常低,按 §20 换"原始 block 输出"再测一次 |
| 双长度 | 1K 与 19K 各 ≥6 次中位 |
| 闸门 | `native_expert_parity` 0 failures |
| prefill | 19K ≤15.4 s |

## 22. 🔴 移植清单:引擎侧代码在错误的类里(实测确认)

**事实**:我把 `dflash_states` / `dflash_open` / `forward_dflash_draft` / 捕获钩子加进了
`src/qwen35/q36_engine.cu` 的 **`struct Engine`**(第 1074 行),那是 `strata::qwen35::run` 的内部实现。

**但真实执行路径用的是 `strata::core::Verifier`**(`include/strata/core/verify.hpp:78`),
它的前向是 **`bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err)`**,
内部是 pimpl(隐藏的 `Impl`,实现在 `src/core/verify*.cpp`)。

**⇒ 所以当前状态**:
- `--dflash` 的**加载**是真的(在 `generate.cpp`,已实测 `81 tensors, 1206.4 MB resident`,同一次运行 decode 31.90 tok/s);
- **捕获、前向、草稿**都在**不活跃**的 `Engine` 里。

**移植清单(照 q36_engine.cu 里已写好的代码搬)**
| # | 搬什么 | 落到 |
|---|---|---|
| 1 | `dflash_states` / `dflash_out` / `dflash_T` / `have_dflash` / `dflash_w` 成员 | `Verifier::Impl` |
| 2 | `dflash_open(path)`(arena + name map + 5 状态缓冲) | `Verifier` 公开方法 ⇒ 由 `generate.cpp` 在 `ver.init(...)` 之后调用(替换现在直接写 `g_weights` 的那段) |
| 3 | 捕获钩子(`l ∈ {6,16,26,36,46}` ⇒ 拷 `h`) | `Impl` 的层循环,`run()` 之内 |
| 4 | `forward_dflash_draft(T, draft)` | `Verifier` 公开方法 |
| 5 | 草稿接入 | `generate.cpp` 的 decode 循环,`ver.run(...)` 之后 |

**⇒ 为什么这次不再"边读边改"**:`Verifier` 是生产 decode 的**唯一路径**(有 watchdog、图捕获、pipeline windows、
`run_slot_rows`/`batch_poll` 等多个入口)。在没有完整读一遍 `Impl` 的层循环之前改它,**风险是打断生产 decode**,
而本项目纪律是"生产面保持未动直到验收通过"。

**⇒ 下一轮的正确顺序**:① 读 `src/core/verify.cpp` 的 `Impl::run` 层循环(找 `l` 的迭代);② 在那里加捕获(10 行);
③ 把 `dflash_open`/`forward_dflash_draft` 以 `Verifier` 方法暴露;④ `generate.cpp` 调用;⑤ 先"只加载不用"验输出不变;
⑥ 再接草稿测接受率。

**⇒ 已可复用的资产**:`dflash_kernels.cu`(10 个内核,全部逐元素验证)、`dflash.hpp`(`Weights` + `forward` 声明)、
`g_weights`(加载后的 name→ptr map,已在真实路径上填好)、以及 §17 的层组装骨架。

## 23. 移植目标精确到行(下一轮可机械执行)

**`src/core/verify.cpp` 的结构(实测)**
| 行 | 内容 |
|---|---|
| 557 | `bool Verifier::init(...)` |
| **862** | **`bool Verifier::record_window(int T, cudaStream_t cs, std::string& err)`** ← **图捕获录制器** |
| 1735 | 它里面的层循环:`for (int64_t l = lb_; l < le_; ++l) for (int grp...) { if (!post(l, grp)) ...; if (l+1 < le_ && !pre(l+1, grp)) ...; }` |

**⇒ 捕获钩子的插入点**:`record_window` 里 `post(l, grp)` **之后**、且 `grp == G-1` 时,
对 `l ∈ {6,16,26,36,46}` 把该层的输出拷进 `dflash_states[k]`。

**⇒ 为什么这里是对的**:`record_window` 是**把窗口录进 CUDA 图**的地方 ⇒ 插在这里的 memcpy 会成为
**每个窗口**的一部分(而不是只在第一次),语义正好是"每次 verify pass 后填 5 份状态"。

**⇒ 需要确认的一件事**:层输出在哪个缓冲(`R_` 残差 / `bo_`)。`1737-1740` 的分层交接代码显示
`R_` 存 `T*HC*N`(HC = 行数)、`bo_` 存 `T*N` ⇒ **5 份状态要取的是 `R_` 里对应行的那一份**,
具体取 `R_ + (row * HC + ?) * N` 需按 HC 的语义确认(HC 可能是 2:残差 + 增量)。

**⇒ 执行顺序(下一轮)**
1. 读 `record_window` 里 `R_`/`bo_`/`HC` 的定义与 `post()` 的实现,确认"层 l 的输出"在哪;
2. 在 `post(l, grp)` 后加 10 行拷贝(门控:`have_dflash && l ∈ {6,16,26,36,46} && grp == G-1`);
3. `Verifier` 加 `dflash_open` / `forward_dflash_draft` 公开方法(照 `q36_engine.cu` 里已写好的搬);
4. `generate.cpp` 在 `ver.init(...)` 后调用 `ver.dflash_open(path)`,并把现在的 `g_weights` 直填改成经由它;
5. 先"只加载不用"跑一次,确认输出与基线逐字节相同;
6. 再接草稿,测接受率 vs MTP 的 3.02。

**⇒ 全部可复用资产已在位**:`dflash_kernels.cu`(10 内核,逐元素验证)、`dflash.hpp`、§17 的层组装骨架、§14 的完整层规格。

## 24. 缓冲语义确认:捕获该读 `mixed_`/`xn_`,不是 `R_`

`verify.cpp:673-676` 的缓冲分配:
```
R_   = b.take<float>(T * HC * N);   // HC = g.hc(超连接数) ⇒ 每 token 的 HC 份残差副本
bo_  = b.take<float>(T * N);        // 偏置/残差
mixed_ = b.take<float>(T * N);      // 每 token 的单份隐状态(a.mixed = mixed_ + t * N)
xn_  = b.take<float>(T * N);
inj_ / inj2_ = b.take<float>(T * HC);   // 每 token 的 HC 个注入系数
```

**⇒ 结论**:**`R_` 不是"层输出"**,它是 HC 份残差的容器;每 token 的那一份隐状态在 **`mixed_`**(或 `xn_`)。
**⇒ 因此捕获要读 `mixed_ + t * N`(或 `xn_`),按 `t` 逐行拷,而不是按 `R_` 的 HC 步长。**

**⇒ 仍需实测确认的地方(沿用 §20 的方法)**:`mixed_` 是"本层输出"还是"下一层输入混合"?
- 若它是本层输出 ⇒ 直接拷;
- 若它是下一层的输入混合 ⇒ 拷 `xn_` 或先做一次 `rms_norm`。
**⇒ 判定方式不变:两种变体各跑一次比接受率,不做更多静态推断。**

**⇒ 插入点(§23)与读法(本节)都已确定,下一轮就是 10 行代码 + 一次对拍。**

## 25. 移植补丁(可直接应用;本轮写成文档而非半成品代码)

**我试写了这两处,但捕获引用了 `Impl` 里尚不存在的成员(`have_dflash`/`dflash_states`/`dflash_T`/`kDflashLayers`)
⇒ 会破坏构建 ⇒ 已 `git checkout` 回退,树保持干净(`grep -c dflash src/core/verify.cpp include/.../verify.hpp` = 0/0)。
**下面是要点,按顺序加就能一次编过。**

### 25.1 `Impl` 的成员(加在 `Verifier::Impl` 里,与 `R_`/`bo_`/`mixed_` 并列)
```cpp
static constexpr int kDflashLayers[5] = {6, 16, 26, 36, 46};
static constexpr int kDflashRows = 8;
float* dflash_states = nullptr;   // [5][T][N]
float* dflash_out = nullptr;      // [T][N]
int    dflash_T = 0;
bool   have_dflash = false;
strata::dflash::Weights dflash_w;
std::string dflash_open(const std::string&, std::string&);
bool forward_dflash_draft(int, std::string&);
```
(需要 `#include "strata/qwen35/dflash.hpp"`,并确认 `Impl` 的定义所在头/源文件里能见到它。)

### 25.2 `Verifier` 的两个公开转发(照 `copy_logits` 的写法)
```cpp
bool Verifier::dflash_open(const std::string& path, std::string& err) { err.clear(); return p_->dflash_open(path, err); }
bool Verifier::forward_dflash_draft(int t, std::string& err) { err.clear(); return p_->forward_dflash_draft(t, err); }
```

### 25.3 捕获(`record_window` 的层循环内,`post(l, grp)` 之后)
```cpp
if (p_->have_dflash && grp + 1 == G && p_->dflash_states != nullptr && (int64_t) T <= p_->dflash_T)
    for (int k = 0; k < 5; ++k)
        if (l == Impl::kDflashLayers[k])
            copy_from_mapped(p_->dflash_states + (size_t) k * T * N, mixed_, (int64_t) T * N, cs);
```
**⇒ 关键**:`mixed_` 是"每 token 的单份隐状态"([T][N]),不是 `R_`([T][HC][N])——见 §24。

### 25.4 `Impl::dflash_open` 的实现
把 `q36_engine.cu` 里已写好的 `Engine::dflash_open` 原样搬过来(arena + name map + 5 状态缓冲),
只把 `m->g.n_embd` 换成 `g_->n_embd`、`CK()` 换成文件里已有的错误处理风格。

### 25.5 `Impl::forward_dflash_draft` 的实现
```cpp
bool forward_dflash_draft(int t, std::string&) {
    if (!have_dflash) return true;
    if (dflash_out == nullptr && cudaMalloc(&dflash_out, (size_t) kDflashRows * dflash_T * g_->n_embd * 4) != cudaSuccess) return false;
    return strata::dflash::forward(dflash_w, dflash_states, dflash_out, t, (void*) 0);   // 第 5 参传 0 = 默认流
}
```
**⇒ 注意**:`strata::dflash::forward` 的 `stream` 参数要传**图捕获用的流**(`cs`),否则会逃出捕获。**这一处必须在实现时确认。**

### 25.6 接线与验收
1. `generate.cpp` 在 `ver.init(...)` 之后 `ver.dflash_open(o.dflash, err)`(替换现在直填 `g_weights` 的那段);
2. 先**只加载不用**,跑一次与基线逐字节对比;
3. 再接草稿:`ver.forward_dflash_draft(T, err)` 取 8 个 pick,接入 §21 的草稿合并点;
4. 测接受率 vs MTP 3.02(§21 的验收链)。

## 26. 补丁的落点修正:窗口 Impl 在 `src/core/mtp.cpp`

§25 说的是"加在 `Impl` 里",本轮把它定位到具体文件:
- **`R_` / `Rin_` / `mixed_` / `inj_` 的分配在 `src/core/mtp.cpp:394-397`** ⇒ 窗口的 Impl 就在这个文件里
  (类定义可能来自它 include 的私有头,但成员与方法是这里的);
- `verify.cpp:673-676` 也有一份同样的分配(两处都出现过 `mixed_`),**应用补丁前要确认哪个是 `record_window` 真正用的那份** ——
  判据:在 `mixed_` 的赋值处设断点或加一行打印,看哪次窗口运行会命中。

**⇒ 所以 §25 的步骤在文件层面是**:
| 步骤 | 文件 |
|---|---|
| 25.1 成员 | `mtp.cpp` 里那个窗口类 |
| 25.2 `Verifier` 转发 | `verify.cpp` |
| 25.3 捕获 | `verify.cpp:1735` 的层循环(调 `p_->` 的成员,所以在类里) |
| 25.4 `dflash_open` | 同上窗口类(照 `q36_engine.cu` 搬) |
| 25.5 `forward_dflash_draft` | 同上窗口类 |

**⇒ 未完成的风险点(必须先确认,不是猜)**:`mixed_` 出现两处 ⇒ 若捕获读的那份不是 `record_window` 用的那份,
**会拿到全零或上一窗口的残留**,数值上表现为"接受率极低"。**加一行打印确认即可,不要跳。**

## 27. ⚠️ 操作教训:多内核文件不能被脚本反复增量改写

**本轮(157)我试了 4 次脚本化改写 `dflash_kernels.cu`,依次暴露**:
1. 重复内核(提取脚本把一行内核与后续多行内核一起抓了)⇒ `redefinition of k_tr_back` 等;
2. 缺宿主包装(`mm`/`rms`/`dconv` 是探针里 `main()` 前的 static,提取时漏了)⇒ `use of undeclared identifier`;
3. 缺 `bf2f`/`f2bf` 转换函数(内核里调用,提取时漏了)⇒ 同样错误;
4. 容器里留了一份乱副本 ⇒ 即使 Mac 侧 `git checkout` 干净,容器仍然编不过。

**⇒ 已全部回退**:`git status` 空、容器内 `cmake --build` **rc=0**、`native_expert_parity` **0 failures**。

**⇒ 正确做法(下次应用 §25 补丁时)**:
1. **一次性整写**整个 `dflash_kernels.cu`(从 `probes/dflash_layer_test.cu` 里按名字**逐个手工拷贝**,
   连同 `bf2f`/`f2bf`/`mm`/`rms`/`dconv` 这些宿主侧辅助一起),不要在已提交的文件上叠脚本补丁;
2. 写完后先 `hipcc -fsyntax-only` 或用探针的方式单独编译一次,**再**进 CMake 目标;
3. **同步到容器时要 scp 覆盖**,不要假设容器的 `git checkout` 与你 Mac 的 HEAD 一致(容器是构建副本,
   HEAD 可能落后 —— 本轮就是因此白编了两次)。

## 28. 状态:Verifier 侧的加载与前向已实现并可编译,但**调用点尚未被确认执行到**

**已落地(rc=0、`native_expert_parity` 0 failures)**
- `strata_dflash` 独立库(170 行干净内核 + forward),`strata_engine` 与 `strata_qwen35` 都链接;
- `Verifier::dflash_open(path, n_embd, max_t, err)` / `forward_dflash_draft(t, cs, err)` / `dflash_rows()`;
- `record_window` 层循环内的 5 状态捕获(`mixed_`,图内);
- `generate.cpp` 里三处调用尝试:7956(早)、7972 前(serve)、7894 前(generate)。

**都未触发** —— 三次生产参数实跑均 `rc=0`、decode 31.8~32.0 tok/s、**无任何 `dflash` 输出**。

**⇒ 决定性诊断(下一轮第一件事,3 分钟)**:在解析循环结束后立刻打印一次
```cpp
std::fprintf(stderr, "strata generate: dflash flag = '%s'\n", o.dflash.c_str());
```
**⇒ 三种结果对应三条路**:
| 打印结果 | 结论 | 下一步 |
|---|---|---|
| 空串 | 参数没进 `o.dflash` | 查 1948 行的解析是否在选中分支里 |
| 非空串但无 dflash 行 | 调用点不在执行路径 | 改用 7894/7972 之外的真实 init 点(用同一行打印定位) |
| 非空串且有 dflash 行 | 已生效 | 直接进 "只加载不用" 的输出对比 |

**⇒ 另外要排除的**:`/root/strata-build-g1/strata` 是否就是本次构建产出的二进制
(`ls -l` 的 mtime 与 `cmake --build` 的目标名);本轮所有测试都假设它是,但没有验证过。

**⇒ 这三次失败说明**:"在文件里找到 `ver.init`"不等于"找到了运行时走的那个 `ver.init`" ——
`generate.cpp` 有两条(serve 与 generate)加一个 `gs.ver` 变体,**必须用打印定位,不能靠读代码推断。**

## 29. 接受率接线的最后一块:Verifier 已有 head 指针

**发现**:`Verifier::init(..., const NativeHead* head, int max_t, ...)`(verify.hpp:99-101)已经把目标模型的 head
传进来了 ⇒ **草稿的 8 行不需要搬代码就能变成 token**。

**接线三步(下一轮)**
1. `init` 里把 `head` 存进 `dflash_head_`;
2. `Verifier::dflash_picks(int32_t* out, int n)`:对 `dflash_out_` 的 n 行调 head 的 logits + argmax
   (与 `run()` 里出 `out[t]` 的同一条路径);
3. `generate.cpp` 的窗口填充处(13822-13827)加一条分支:
   ```cpp
   const int32_t* src = from_sfx ? sbuf : (use_dflash ? dflash_picks_buf : use_mtp ? drafts : ...);
   ```
   注意 `T_mtp` 与 `cbuf` 的交互(13828 行)——DFlash 的 8 个草稿要按 `T-1` 截断。

**验收**(§21 的链):
- 先跑"只加载不用"确认输出逐字节不变(现在已具备条件:加载生效但草稿未接);
- 再接草稿,读引擎已有的 `drafts accepted X of Y` ⇒ **每轮 token 数 vs MTP 的 3.02**;
- 若 <2.5 ⇒ 按 §20 换"原始 block 输出"再测一次,仍不行则**判停**(写进 DECISIONS)。

**⇒ 速度前提已满足**:草稿 12 ms/次(8 个)vs MTP 3 ms(2-3 个)⇒ 每草稿成本相当。
**⇒ 所以现在唯一的未知是**质量**,而质量只能靠这一次接线回答。**

## 30. 第一个接受率数字:1.14 tokens/round(vs MTP 3.02)

**实测(生产参数,8 token,`--spec 4` ⇒ T=5 ⇒ 每窗只用 3 个草稿)**
```
speculation   7 rounds of 4, drafts accepted 1 of 7 (0.143), 1.14 tokens per round
decode        8 tokens in 332.7 ms -> 24.05 tok/s
```

**⇒ 对照基线:MTP 关 Q4 时 0.870 / **3.02** tokens/round;开 Q4 时 0.833 / 2.57。**

**⇒ 判定:1.14 < 2.5 ⇒ 按目标判停线,当前形态**不可用**。但在判停之前必须先排除两个已知干扰:**

| # | 干扰 | 影响 | 排除方法 |
|---|---|---|---|
| 1 | **捕获语义**(§20)未定:我取的是 `mixed_`(下一层的归一化输入),参照实现取的是原始 block 输出 | 可能是**全部**误差来源 | 换成"原始 block 输出"再测一次 |
| 2 | **只用了 3 个草稿**(`T-1` with `--spec 4`) | 8 个的优势完全没发挥 | 用 `--spec 8`(T=9)重跑 |

**⇒ 顺序:先做 ②(便宜、且直接决定 DFlash 的核心卖点),再做 ①(需要改捕获点)。**

**⇒ 若两者都做完仍 <2.5 ⇒ 写进 `docs/Strata/DECISIONS.md` 判停,并把已有资产(内核、Verifier 接线、12 ms 前向)
保留给未来的草稿模型复用 —— 它们与 DFlash 的具体质量无关。**

## 31. 🔴 最可能的真因:`fc` 的输入布局是转置的(未修,下一轮第一件事)

**`--spec 8`(8 个草稿/窗)只把接受率从 1.14 抬到 1.18 tokens/round(5/31 = 0.161)**
⇒ **不是窗口大小问题,是草稿质量 ⇒ 16% 接近随机 ⇒ 强烈指向前向拿到的是错数据。**

**布局对照(这是关键)**
| 位置 | 实际布局 |
|---|---|
| 捕获写入 `dflash_states_ + k*T*N` ← `mixed_` | `[slot][token][channel]`(T 主序)|
| `k_mm_fast(W, x, ...)` 读 `x[k*T + p]` | 期望 `[channel][token]`(T 连续)|

**⇒ 二者互为转置 ⇒ `fc` 读到的是一团错位数据。**16% 的接受率正是这种错误的典型表现。

**修法(二选一,下一轮实现)**
1. **专用 `k_fc5`**(推荐,不改捕获):对输出通道 c、token p:
   `y[c*T+p] = Σ_{slot,n} W[(slot*N+n)*N + c] * st5[(slot*T + p)*N + n]`
   ⇒ 直接读捕获的 `[slot][token][channel]`,无需转置;
2. 或捕获时转置写入(需要额外的转置内核)。

**本轮我试过写 `k_fc5`,但插入后文件出现括号不平衡 ⇒ 已 `git checkout` 回退**(树干净、构建 rc=0 的版本)。
**⇒ 下一轮按上面的公式整段写入(用 brace-matched 方式核对),不要再在文件中部插函数。**

**⇒ 若修完布局后接受率仍 <2.5** ⇒ 再试 §20 的"原始 block 输出"变体;两者都不行则按目标判停。

## 32. DFlash 判定:停(按目标判停线),并转向第 ②段

三次实测(全部生产参数、8-32 token):
| 配置 | 接受率 | tokens/round |
|---|---|---|
| 3 草稿/窗 | 0.143 | 1.14 |
| 8 草稿/窗 | 0.161 | 1.18 |
| 8 草稿/窗 + fc 布局修复 | 0.138 | 1.14 |
对照:MTP(关 Q4)0.870 / **3.02**;MTP(开 Q4)0.833 / 2.57。

**⇒ 判停(按目标"低于 2.5 即停")。**但结论要写准确:
**不是"DFlash 模型不行",而是"我的逆向解读未能产生可用草稿"** ——
因为合成测试对拍的是我自己写的参考实现(共享同一套理解),独立真值(llama.cpp)在此跑不起来(`ctx_other` 缺口)。

**保留下来的资产(与 DFlash 质量无关,可直接复用)**
- `dflash_kernels.cu` 的 10 个内核(逐元素验证)+ 12 ms 的前向;
- `Verifier` 侧:权重 arena、5 状态捕获(图内)、`dflash_picks`(借目标 head)、窗口接线;
- **这套"外部草稿模型 → 捕获 → 前向 → head → 窗口"的管道,对任何草稿模型都适用。**

## 33. 第 ②段:业主新下的是**完整模型**(含 MTP 层),不是小 MTP 头

| 文件 | 大小 | 结构 |
|---|---|---|
| `mtp-Qwen3.8-Flash-Next-BF16.gguf` | **7,410.8 MB** | `qwen4exp`,**block_count 49** = 48 + 1 MTP 层 |
| `mtp-Qwen3.8-Flash-Next-shared-BF16.gguf` | **4,985.8 MB** | 同上,小 2.4 GB(疑为仅共享专家变体)|
| 现有 `mtp-rt`(目录) | 838 MiB | 单独 MTP 块,已 Q4 量化 |

**⇒ 含义**:这两个可以当 `--native` 整模型跑 ⇒ **MTP 块是 BF16(未量化)**,对应我们测过的"关 Q4 档"
(接受率 0.870 vs 0.833)。**但整模型 BF16 7.4 GB ⇒ decode 每 token 读的字节远大于当前 Q4 包 ⇒ tok/s 会明显下降。**

**⇒ 因此第 ②③ 段的正确做法不是"直接整模型跑 BF16",而是:**
1. **从这两个 gguf 里把 MTP 块单独抽出来**(`blk.48.*` + 相关张量)⇒ 得到**BF16 的 MTP 头**;
2. 用它替掉现在的 `mtp-rt`(Q4)⇒ 测接受率(预期回到 0.870 档);
3. **再把它量化到 ROCmFP4** ⇒ 测"质量 vs 速度"最优点(目标第 ③ 段)。

**⇒ 第 1 步的工具**:`tools/iq_pack.py` 或现有 pack 生成脚本应能按张量名抽取;`blk.48` 是 MTP 层
(48 层主模型 + 第 49 层 = `blk.48`)。

## 34. 第 ②段的实际阻塞:命名/布局与 `mtp_rt.py` 的期望不一致

`tools/mtp_rt.py --gguf <mtp gguf> --out <rt>` 是生成 `mtp-rt` 格式的正确工具,但它期望**已转换过**的 MTP gguf:
读的是 `mtp.layers.0.mlp.experts.gate_up_proj`(gate/up **合并**成一个张量)。

**而业主新下的两个文件是标准 gguf**,MTP 层在 `blk.48.*`,实测共 **32 个张量**:
```
blk.48.nextn.hc_head_norm.weight / hc_head_down / hc_head_up     ← MTP 特有的 head 投影
blk.48.hc_attn_inject / hc_attn_norm / hc_attn_down / hc_attn_up  ← 超连接
blk.48.ffn_gate_exps / ffn_up_exps / ffn_down_exps                ← 路由专家(分开的三个)
blk.48.ffn_gate_inp / ffn_gate_inp_shexp                          ← 路由
blk.48.ffn_gate_shexp / ffn_up_shexp                              ← 共享专家
（其余 18 个未列出）
```

**⇒ 所以需要一个小转换器(下一步)**:
1. 从完整 gguf 里取这 32 个张量;
2. 名字映射 `blk.48.` → `mtp.layers.0.`,并把 `ffn_gate_exps`/`ffn_up_exps` **合并成 `mlp.experts.gate_up_proj`**
   (mtp_rt.py 的注释说明它期望 gate/up 行交错:2r = gate r、2r+1 = up r);
3. 写出一个 MTP-only gguf;
4. 再喂 `mtp_rt.py` ⇒ 得到 BF16 版运行时包(即"未量化的 MTP 头");
5. 与现有 `mtp-rt`(Q4/Q8 量化)对照测接受率;
6. 再对第 4 步的产物**量化到 ROCmFP4** ⇒ 目标第 ③ 段的"质量 vs 速度"最优点。

**⇒ 已有资产**:`mtp_rt.py` 本身(它做后端的 relayout/量化)、`STRATA_GGUF_PY=/root/ROCmFPX/gguf-py`(已确认可用)、
以及这两个 BF16 文件的张量清单。

## 35. 转换器的现状与阻塞(本轮)

**已写**:`tools/mtp_extract.py`(取 `blk.48.*` → 重命名 → 合并 gate/up → 写 MTP-only gguf)。
**阻塞**:`gguf-py` 的 writer 只接受 `F16/F32/F64/I8/I16/I32/I64`。

**实测 `blk.48` 的 dtype 分布**:
```
11 个 float32    ← 投影/norm/路由(可写)
21 个 uint8      ← **量化块**(专家权重是量化的,不是 BF16!)
gate shape = (512, 640, 5120)   ← [专家数][n_ff][n_embd]
```

**⇒ 所以**:① 专家张量是**量化存储**的(尽管文件名写 BF16),writer 不接受 uint8;
② `n_ff = 640`(MTP 层比主模型小得多),`n_embd = 5120`?? **注意这里 5120 ≠ 2560** ⇒ 需核对
(可能是 gate/up 合并前的形状,或 MTP 层的 ffn 输入维度与主模型不同)。

**⇒ 下一步(两条路)**
1. **绕过 writer**:直接按 gguf 二进制格式手写(张量数据原样拷贝,只改名字与目录)⇒ 不走 gguf-py 的 dtype 检查;
2. 或**跳过 MTP-only gguf 这一步**:直接读完整 gguf 的 `blk.48.*` 张量,在内存里合并 gate/up,
   然后**直接产出 `dense.bin`/`experts.bin`/`dense.txt`**(即把 `mtp_rt.py` 的逻辑与抽取合成一个脚本)
   —— 这条路更短,且完全避开 writer 的限制。

**⇒ 推荐 2**:目标产物本来就是那三个文件,中间的 gguf 只是 `mtp_rt.py` 的输入格式,没必要一定造出来。

## 36. 第 ②段的第二个阻塞:完整 BF16 模型被引擎的配置校验收下

**尝试**:直接把 `mtp-Qwen3.8-Flash-Next-BF16.gguf`(含 MTP 层)当 `--native` 跑(零转换,最快回答"BF16 MTP 接受率")。

**结果**:`rc=1`,引擎报:
```
qwen4exp.attention.compress_ratios[48] = 4, but full_attention_interval = 4
makes layer 48 linear attention ...
```

**⇒ 含义**:这个 49 层配置里,**第 48 层(MTP 层)的 `compress_ratios` 与 `full_attention_interval` 不匹配**,
引擎的校验据此把它判成"线性注意力",与 MTP 层的实际类型冲突 ⇒ 拒绝加载。

**⇒ 两个候选修法(下一轮)**
1. **改配置**:把 `attention.compress_ratios[48]` 改成与 MTP 层类型一致的值(`--ply`/打包时覆盖),
   或用引擎已有的 `--mtp <dir>` 路径(即只取 MTP 块,主模型仍用 Q4 包)—— 这是原本的设计;
2. **改校验**:让引擎对"最后一层是 MTP"的情况放行(需确认 `full_attention_interval` 的语义是否只对主模型层生效)。

**⇒ 推荐 1**,因为它不碰引擎的校验逻辑,且与现有 `--native <Q4 包> + --mtp <dir>` 的生产形态一致。

**⇒ 而造那个 `<dir>` 仍需 §35 的第 2 条路线(一个脚本直读 `blk.48.*` 产出 `dense.bin`/`experts.bin`/`dense.txt`)。
⇒ 所以第 ②段的确切路径是:写那个脚本(直接产运行时包)⇒ 得到 BF16 版 MTP 头 ⇒ 测接受率 ⇒ 再量化(第 ③段)。

## 37. 第 ②段的第三个阻塞(也是最实的):`blob_of` 的量化布局是旧模型专用的

**已做**:把 `mtp_rt.py` 的维度断言参数化(720/180 → 从张量推导),并加 `--layer 48` 支持从完整 gguf 读 `blk.48.*`。
**新阻塞**:`blob_of()` 里写死了旧模型的 **Q2_0** 布局:
```python
gub = gu.reshape(2 * FF, H // 64, 18)     # 18 字节 = Q2_0 的块大小,H//64 个组
```
我们这两个文件的专家张量是 **uint8**(量化存储),但形状/块布局与该函数假设的不一致
⇒ `cannot reshape array of size 6553600 into shape (1280,40,18)`。

**⇒ 含义**:`mtp_rt.py` 的后半段(把张量重排成引擎的 expert blob)与**那一份具体的量化格式**绑定;
换一个模型/一种量化就要重写这段。**这不是"参数没调对",是格式不匹配。**

**⇒ 第 ②段的可行路线(按代价排序)**
| # | 路线 | 代价 |
|---|---|---|
| 1 | **改引擎的配置校验**,让完整 BF16 模型能加载(§36 的候选 2) | 小(一处校验),但要确认 `full_attention_interval` 语义 |
| 2 | 写一个新的 packer(按我们的 uint8 布局重写 `blob_of`) | 中(需读懂那份量化的块格式) |
| 3 | 让引擎支持"从 gguf 直接读 MTP 层"(`--mtp-gguf <file> --mtp-layer 48`) | 中偏大,但最干净、且对任何后续草稿模型都通用 |

**⇒ 推荐 1 先试**(最小改动、可能一步通),不行再 3。

**⇒ 本轮到此为止**:已把问题从"不知道卡在哪"收窄成"三个候选路线 + 各自的代价",并留下可复用的 `--layer` 参数化版本。

## 38. 第 ②段的根因与一行修法(路线 1 的具体化)

**校验规则**(`include/strata/artifact/gguf_reader.hpp:783-793`):
```
对每层 l: (ratio[l] != 0) 必须等于 is_qsa_layer(g, l)
is_qsa_layer(g, l) = (l % qsa_interval == qsa_interval - 1)      // geometry.hpp:75
```
**所以全注意力层是 3, 7, 11, ..., 47(共 12 层);第 48 层按此规则**不是**全注意力层,却带了 ratio=4 ⇒ 报错。**

**根本原因**:`g.n_layers` 被读成 **49**(gguf 的 `block_count` 把 MTP 层算进去了),
而引擎的布局是 **48 主干 + 1 个 MTP 块**(`geometry.hpp:25` 注释:"an in-file MTP block is counted ...";
`:60` 有专门的 `n_mtp_layers`)。⇒ 第 48 层被当成"主干第 49 层"去套交替规则 ⇒ 必然不匹配。

**修法(一处)**:读 geometry 时,若文件里存在 `blk.<block_count-1>.nextn.*` 张量,
则 `n_layers = block_count - 1`、`n_mtp_layers = 1`。
`n_mtp_layers` 字段已经在 `geometry.hpp:60`,所以这是**赋值**而不是新增机制;
`qwen35` 家族已经用它(`m.has_mtp = g.n_mtp_layers > 0`)。

**⇒ 影响面**:只影响"文件内含 MTP 层"的 gguf(即业主新下的这两个);现有生产路径(Q4 包 + `--mtp <dir>`)
的 `n_layers` 本就是 48,不受影响。**⇒ 修它是安全的。**

**⇒ 修完后**:可以直接用 `--native mtp-...-BF16.gguf` 跑(§36 的尝试),得到 BF16 MTP 的接受率
—— **第 ②段的核心问题就答了**,不需要造运行时包。

## 39. 第 ②/③ 段的最终结论:需要一个新入口,三条路线都走不通现成的

**已确认的结构性事实**
1. **引擎的权重来源是 `--pack`**(Q4 打包目录);`--native <gguf>` 只补 `ple` 这类零散表
   ⇒ **完整 BF16 模型(`mtp-...-BF16.gguf`)不能直接当模型跑**:
   - 带 `--pack` ⇒ 权重归属冲突(`blk.0.attn_gate.weight: this pack holds the tensor only in its GGUF form`);
   - 不带 `--pack` ⇒ `cannot open pack/full/index.txt`。
2. **没有 `--mtp-gguf`/`--draft-gguf` 这类"直接从 gguf 读草稿层"的入口**;
   草稿只能来自 `--mtp <dir>`(运行时包: `dense.bin` + `experts.bin` + `dense.txt`)。
3. **造那个 `<dir>` 的 `mtp_rt.py::blob_of` 的布局是旧模型 Q2_0 专用的**
   (`reshape(2*FF, H//64, 18)`)⇒ 我们的 uint8 量化张量放不进去(§37)。

**⇒ 所以第 ② 段(以及依赖它的第 ③ 段)需要**新做一块**,三选一:
| # | 做什么 | 工作量 | 复用性 |
|---|---|---|---|
| A | 按我们的量化格式重写 `blob_of`(新 packer) | 中(需读懂那份 uint8 块格式) | 只对这份格式 |
| **B ✅** | **给引擎加 `--mtp-gguf <file> --mtp-layer N`**(直读 gguf 的草稿层) | 中偏大(读层 + 建 Mat 表 + 复用现有 `layer()`) | **对任何草稿模型通用,还省掉打包** |
| C | 把 BF16 模型也做成 pack(`tools/iq_pack.py`) | 大(整模型再打包) | 只对这一份 |

**⇒ 推荐 B**:它同时解决"第 ②段无法开始"和"第 ③段量化后如何服务"两个问题,
而且与我们为 DFlash 建的 `Verifier` 侧管线(read gguf → arena → 前向)思路一致,可以复用那套代码。

**⇒ 在此之前,第 ① 段(DFlash)已有结论:判停(0.138–0.161 接受率),管道保留。**

## 40. 路线 B 的实现点(已定位到具体 lambda,下一轮可写)

**关键结构**:引擎的层装配是一个循环(q36_engine.cu:968-1000):
```cpp
const bool is_mtp = l == g.n_layers;
Layer& y = is_mtp ? m.mtp : m.layers[l];
y.attn_norm = f32(L(l, "attn_norm.weight"));
...
y.qkv = mat(L(l, "attn_qkv.weight"));      // <-- 所有 Mat 都从这里来
```
**⇒ 也就是说:MTP 层的每个 `Mat` 都经过同一个 `mat(name)` lambda** ⇒ **路线 B 只需给 MTP 层换一个"从草稿 gguf 读"的 `mat`。**

**`Mat` 只有 5 个字段**(q36_engine.cu:763):
```cpp
struct Mat { const uint8_t* d; int type; int n_in, n_out; std::string nm; };
```
⇒ 需要:① 打开 `--mtp-gguf`;② 把该层张量拷进一个 arena(`DflashW` 已有同样的代码);
③ 按名建 `Mat{d = arena + off, type = ggml 类型, n_in, n_out, nm}`。

**实现步骤(下一轮,约 120 行)**
1. `generate.cpp` 加 `--mtp-gguf PATH`(与 `--mtp` 互斥);
2. `q36_engine.cu` 的 `load()` 里:若给了 `--mtp-gguf`,则对 `is_mtp` 层的 `mat`/`f32` 改用
   "草稿文件 + arena" 的读取器(参数化,不复制逻辑);
3. `type` 映射:BF16 = ggml type 30,`mm()` 需要支持或走 `f16` 路径
   —— **先确认引擎对 type 30 的 `apply` 支持**(若无,先加一条 bf16→f16 的转换,或让 `mm` 走现有的 f16 分支);
4. 验收:先确认**能加载**(打印每层张量数),再跑 decode 看接受率是否回到 0.870 档。

**⇒ 风险最低的一点**:现有 `--mtp <dir>` 路径完全不动,新入口只在给出 `--mtp-gguf` 时接管 ⇒
生产形态(§8b、start 脚本)零影响。

**⇒ 若 type 30 不支持**:退一步用 `tools/mtp_rt.py` 的新 packer(路线 A),但那条要先读懂 uint8 块格式。

## 41. 路线 B 的技术未知已清除:type 30 不支持,但转换路径现成

**实测**:`native_mmvq_supported`(native_mmvq.cu:2832)支持的 ggml 类型是
`2, 6, 7, 8, 11, 12, 13, 14, 20, 21, 22, 23, 29, 42, 100, 101` —— **不含 30(BF16)**。

**⇒ 所以 `mat()` 对 BF16 张量会直接 `exit(1)`("which the native MMVQ does not take")。**

**但引擎已有现成的转换器**:`K::native_q8_0_pack_host(src, dst, n_in, n_out)`
(q36_engine.cu:950 处已用于把 F32 打成 Q8_0 注册给 MMVQ)⇒ **加载草稿 gguf 时把 BF16 转成 Q8_0(type 8,受支持)即可。**

**⇒ 因此路线 B 的完整实现是**:
```
--mtp-gguf <file>:
  ① 打开 gguf,取 blk.<N>.* 张量;
  ② F32/BF16 的小张量(norm/路由)照旧走 f32()(它已支持 BF16,§868-885);
  ③ 投影类 BF16 张量 → native_q8_0_pack_host → cudaMalloc 一份 Q8_0 → Mat{type=8};
  ④ 专家张量:先确认它们在 gguf 里的实际类型 —— 若是受支持的量化类型(29/100 等)则**原样使用**,
     否则同样转 Q8_0(**不需要重写 blob_of**);
  ⑤ 全部 Mat 建好后,现有的 forward_mtp 不用改。
```
**⇒ 结论:没有新内核、没有新打包器,只有一段"读 + 转 + 建 Mat"的加载代码(约 120 行)。**

**⇒ 这同时解决第 ③ 段**:量化后的 MTP 也可以走同一条入口(只要类型受支持),不需要为每种量化造 pack。

## 42. 🔴 路线 B 的一个致命细节:只换 dense 会得到"混合物"

**发现**:一个层由两部分组成 —— **dense Mats**(`qkv`/`wq`/`wk`/`wv`/`wo`/`sh_*`/`eh_proj` 等)
和 **路由专家**(`L.L` + `L.blobs`,单独装载)。
**⇒ 若只把 dense Mats 重指到 BF16 gguf,专家仍来自旧 `mtp-rt`(Q4)** ⇒ 得到"BF16 dense + Q4 专家"的
**混合层** ⇒ 那不是一个真实的模型,接受率数字没有意义。

**⇒ 所以路线 B 必须**同时**覆盖两部分**,而专家的装载路径正是 `expert_blob()`/
`strata::kernels::cpu::expert_layout()`(见 q36_engine.cu:2160 附近)——
**它期望的是引擎的 expert blob 布局,不是 gguf 张量** ⇒ 又回到 §37 的 `blob_of` 问题。

**⇒ 因此路线 B 的真实工作量比 §41 估计的大**:除了"读 dense + 转 Q8_0",还要
**把 gguf 的专家张量重排成 `expert_layout()` 期望的 blob**(即 `blob_of` 的活,但可以是通用实现:
按 `expert_layout()` 的字段定义写,而不是抄旧模型那份 Q2_0 专用代码)。

**⇒ 下一轮的正确起点**:读 `expert_layout()`(它是有文档的:cpu/expert.hpp),
按它写**通用**的 `blob_from_gguf()`,一次解决所有量化类型;dense 侧照 §41 做。

**⇒ 在此之前不要提交"只换 dense"的版本** —— 它会让接受率读数失去意义。**

## 43. 🎯 决定性好消息:编译期专家布局与新文件的 MTP 形状**完全一致**

`include/strata/kernels/cpu/expert.hpp:38-49`:
```cpp
inline constexpr int NE = 512;
static_assert(H == kCompiledGeometry.n_embd && FF == kCompiledGeometry.n_ff, ...);
inline constexpr int QK = 64;    // QK2_0: weights per fp16 scale
inline constexpr int BB = 18;    // 2 fp16-scale + 16 codes per 64-weight block
inline constexpr size_t BLOB = 3ull * (H * FF * BB / QK);   // 1,382,400 bytes per expert
```

**与新文件的实测形状对照**
| 常量 | 引擎 | 新文件 MTP 层 | |
|---|---|---|---|
| `H`(n_embd) | 2560 | gate ne0 = **2560** | ✅ |
| `FF`(n_ff) | 640 | gate ne1 = **640** | ✅ |
| `NE` | **512** | gate ne2 = **512** | ✅ |

**⇒ ⇒ 所以**形状不需要任何改动**;唯一缺的是**量化格式**:引擎的专家必须 Q2_0,
而新文件里是别的类型(§35 实测 uint8 存储)。

**⇒ 因此第 ② 段的工作量收敛成"写一个 Q2_0 量化器"**:
对每 64 个权重 ⇒ 1 个 fp16 scale + 16 字节的 2-bit codes(= 18 字节块);
布局按 `BLOB`:`gate/up` 行交错(2r = gate r、2r+1 = up r),再 `down` 行,各自"codes 平面 + scales 平面"
(见 `mtp_rt.py` 的 docstring 对 `experts.bin` 的描述)。

**⇒ 这是**格式转换**,不是逆向架构** —— 有文档、有 `BLOB` 常量、有 `expert_layout()` 的字段定义可依。
**⇒ 下一轮**:写 Q2_0 量化器(约 80 行 Python 或 C++),把新文件的 `ffn_{gate,up,down}_exps` 转成
`experts.bin`;dense 侧按 §41(BF16 → Q8_0)。两部分同源后测接受率。

## 44. `experts.bin` 的精确布局(照 `mtp_rt.py::blob_of`)+ 缺的那一块

**布局定义**(`tools/mtp_rt.py:49-58`):
```python
gu: (2*FF, H) 行  # 行 0..FF-1 = gate, 行 FF..2*FF-1 = up,每行已是 Q2_0(H/64 块 × 18 字节)
dn: (H, FF) 行    # down,每行 FF/64 块 × 18 字节
gub   = gu.reshape(2*FF, H//64, 18)
inter[0::2] = gub[:FF]      # 偶数行 = gate
inter[1::2] = gub[FF:]      # 奇数行 = up
dnb   = dn.reshape(H, FF//64, 18)
blob  = [inter codes][dnb codes][inter scales][dnb scales]      # codes = 块内 bytes[2:], scales = bytes[:2]
assert len(blob) == BLOB == 1,382,400
```
⇒ **每专家 = 4 段**:`gate/up 交错的 codes`(460800−12800=448000 B)、`down 的 codes`、`gate/up 的 scales`、`down 的 scales`。

**⇒ 缺的那一块**:`mtp_rt.py` **只自带 `q8_0()`**,没有 `q2_0()` —— 因为它读的源 gguf 里专家**本来就已经是 Q2_0**。
我们的新文件不是 ⇒ **需要自己写一个与 ggml `quantize_row_q2_0_ref` 一致的量化器**:
- 每 64 权重一块 → `d = fp16(max |x| / 2)`(Q2_0 的 scale 约定),
- 每权重 `q = clamp(round(x / d), -2, 1)`,2-bit 打包进 16 字节,
- 字节序与 ggml 的一样本(低位先)。

**⇒ 下一轮**:写这个 `q2_0()`(约 20 行 numpy)+ 复用 `blob_of` 的组装逻辑 ⇒ 直接产出 `experts.bin`;
dense 侧用现成的 `q8_0()` ⇒ `dense.bin`。**这是第 ② 段最后的一块拼图。**

**⇒ 风险提示**:Q2_0 的 scale 约定若写错,数值会整体偏 2 倍(不是 NaN)⇒ **验收时必须先看
`native_expert_parity` 的 0 failures,再谈接受率**;若失败,先检查 scale 约定。

## 45. 更正:`.data` 是原始字节,`ne` 才是形状(§43 的结论仍然成立)

**实测**(`gguf.GGUFReader`):
```
ffn_gate_exps: .data shape (512, 640, 5120)   ← 原始字节(BF16 ⇒ 最后一维 ×2)
               ne        (2560, 640, 512)     ← 真形状
ffn_down_exps: .data (512, 2560, 1280) ; ne (640, 2560, 512)
```
**⇒ 所以 §43 那句"编译期 H/FF/NE 与新文件完全一致"**是对的**(`ne` = 2560/640/512);
错的是我的**读取代码**:对 BF16 的原始字节直接 `astype(np.float32)` ⇒ 形状与数值都错。**

**⇒ 正确读法**:按 `ne` 定形状,把字节按 BF16 解释(每 2 字节一个值,
`np.frombuffer(raw, dtype=np.uint16).view(...)` 再转 float32),而不是假设 `.data` 已是数值数组。

**⇒ 另外注意 `down` 的 `ne` 是 (640, 2560, 512)** ⇒ 即 [FF][H][NE] ⇒ **与 gate 的 [H][FF][NE] 不同序**,
组装 blob 时要按 `blob_of` 的约定转置(gate/up 每行 H 个权重,down 每行 FF 个权重)。

**⇒ 下一轮**:修 `mtp_pack_q2.py` 的读取(按 `ne` + BF16 解码 + down 转置),再跑。
**⇒ 这是纯读取/转置的修正,不是架构问题。**

## 46. 第 ②段的真正拦路虎:两个文件的 MTP **schema 不同**

**已走通的部分**(本轮):`tools/mtp_pack_q2.py` 能从完整 gguf 产出运行时包 ——
- `experts.bin` **675.0 MB**,与现有 `mtp-rt` 的 experts.bin **完全同尺寸**(Q2_0 打包正确的强信号);
- `dense.bin` 92.1 MB,`dense.txt` 29 个张量;
- 引擎**确实读了它**:`strata mtp: --mtp-q4: 17 projections as Q4_0 (48.5 MiB)`。

**⇒ 卡在**:`mtp: fc_embedding.weight is missing (q8_0)`。

**对比两边的张量名**
| 引擎期望(现有 mtp-rt) | 我们的 BF16 文件里 |
|---|---|
| `fc_embedding.weight` | **不存在** |
| `fc_hidden.weight` | **不存在** |
| `pre_fc_norm_embedding.weight` | **不存在** |
| `pre_fc_norm_hidden.weight` | **不存在** |
| —— | `nextn.hc_head_norm/hc_head_down/hc_head_up`, `hc_attn_*` |

**⇒ 结论**:这两个 BF16 文件是**另一种 MTP 架构**(超连接式:`hc_head_*` + `hc_attn_*`),
而引擎的 MTP 层按 `fc_embedding/fc_hidden` 那套 schema 装载 ⇒ **不是"打包格式"问题,是**模型架构不同**。**

**⇒ 所以第 ②段要么**给引擎加第二套 MTP schema**(按 `nextn.hc_head_*` 装载 + 对应的前向,
工作量与 DFlash 那次相当),要么**放弃这两个文件**。

**⇒ 建议**:先确认这两个文件的来源说明(`nextn.hc_*` 是 Qwen3.8 的 MTP 变体),
再决定是否值得为它写第二套 schema —— **因为那等于重新做一遍 DFlash 那样规模的接入,而 DFlash 的结局是接受率 0.14。**

**⇒ 已交付的可复用产物**:`mtp_pack_q2.py`(通用 Q2_0 打包器 + BF16 读取)、
以及"包能被引擎读、只差 schema 映射"这个确定的结论。

## 47. 修正如 §46:是**同族超连接变体**,不是另一种架构

**完整的 32 张量表**(`blk.48`)把结构讲清楚了:
```
nextn.enorm (2560)   nextn.hnorm (10240)   nextn.eh_proj (5120, 2560)   <-- 引擎的 MTP 三件套
attn_q (2560,12288)  attn_k (2560,512)  attn_v (2560,512)  attn_output (6144,2560)
attn_q_norm (256)    attn_k_norm (256)
indexer.q_proj (2560,512)  indexer.k_proj (2560,128)  indexer.k_norm/q_norm (128)
ffn_gate_exps/up_exps (2560,640,512)  ffn_down_exps (640,2560,512)
ffn_gate_inp (2560,512)  ffn_gate_inp_shexp (2560,1)
ffn_gate_shexp/up_shexp (2560,640)  ffn_down_shexp (640,2560)
hc_attn_inject (10240,4)  hc_attn_norm (10240)  hc_attn_down (10240,320)  hc_attn_up (320,10240)
hc_ffn_* (同构)            nextn.hc_head_norm/down/up (10240 / 10240,320 / 320,10240)
```

**映射结论**
| 引擎期望 | 本文件 | 说明 |
|---|---|---|
| `pre_fc_norm_embedding` | `nextn.enorm` | 直接对应 |
| `pre_fc_norm_hidden` | `nextn.hnorm` | 直接对应(都是 10240) |
| `fc_embedding` + `fc_hidden` | **`nextn.eh_proj` (5120, 2560)** | **引擎的两半 = 这一张按行拆开** |
| `self_attn.*` | `attn_q/k/v/output` | 同构(q 是 12288 = 24 头 × 512) |
| 专家 / 共享专家 | `ffn_*_exps` / `ffn_*_shexp` | 同构 |
| **无对应** | **`hc_*` + `nextn.hc_head_*`** | **超连接:本文件的前向路径,**必须**参与,不能忽略 |
| 无对应 | `indexer.*` | QSA indexer |

**⇒ 所以第 ②段的真实工作量 = 三块:(1) 名字映射 + `eh_proj` 拆半(小);
(2) **超连接的装载与前向**(中,引擎的 MTP 层没有这个);
(3) indexer(若无则会与主模型的 QSA 语义不一致)。**

**⇒ 判断**:这不是"容器问题",也不是"完全不同的架构",而是**同一族的一个更复杂的变体**。
值不值得做,取决于第 (2) 块的规模 —— **而它的规模与 DFlash 那次相当,DFlash 的结局是 0.14 接受率。**

## 48. 🎯 容器问题已解决:BF16 文件 → 运行时包 → 引擎**完整读入**

**实测(本轮)**
```
strata mtp: --mtp-q4: 11 projections as Q4_0 (37.8 MiB)
strata mtp: draft layer loaded, 799 MiB of VRAM (experts 675, dense 71), files read in 0.19 s (3986 MiB/s)
strata mtp: draft head over 106299 tokens (146.0 MiB)
strata mtp: --mtp-q4: draft head over 106299 tokens as Q4_0 (146.0 MiB read per step)
→ 随后 rc=139(段错误)
```

**⇒ 关键**:每个张量的字节数都与现有可用 pack 逐字节一致(`fc_embedding` 6,963,200、
`pre_fc_norm_hidden` 40,960 …)⇒ **打包/量化/命名三步全部正确。**

**⇒ 剩下的段错误在**前向**,两个候选(与 §47 的差异一致)**
| 候选 | 依据 |
|---|---|
| **① 超连接 `hc_*` 被丢弃** | 引擎的 MTP 前向可能按某个约定读它们;丢掉 ⇒ 空指针/越界 |
| **② 注意力几何** | 我们的 `attn_q` 是 (2560, **12288**) = 24 头 × 512;而引擎的 MTP 可能按别的头数/头宽编译 |

**⇒ 下一轮**:先用 `gdb`/`compute-sanitizer` 或加打印定位段错误的具体位置(哪一层、哪个张量),
再判断是①还是② —— **这是纯调试,不再是设计问题。**

**⇒ 第 ③ 段(量化选优)的前提也已具备**:打包器支持任意来源,量化参数(Q2_0/Q8_0/Q4_0)可调,
一旦前向跑通就能直接测"质量 vs 速度"。

## 49. 第 ②段:打包链路已通(830 MiB 加载),只剩一个小张量的形状

**本轮进展**
```
strata mtp: --mtp-q4: 17 projections as Q4_0 (48.3 MiB)      ← 与可用 pack 的 17 个一致
strata mtp: draft layer loaded, 830 MiB of VRAM (experts 675, dense 92)
strata mtp: draft head over 106299 tokens (146.0 MiB)
fused_gr_read_multi: invalid arguments for token 0           ← 前向第一步就失败
```

**⇒ 关键突破**:上一轮我以为"缺超连接"⇒ 实际**不缺**:现有 pack 里的
`attn_hyper_connection.*` / `mlp_hyper_connection.*` 就是我们的 `hc_attn_*` / `hc_ffn_*`
(名字不同、四个线性映射需要转置)⇒ **改名表补上后,17 个投影全部被识别。**

**⇒ 剩余缺陷(精确)**:`attn_hyper_connection.block_inject_weight.weight` 我只写了 **16 字节(4 个 float)**,
而它应是 `4 × 10240 = 40,960` 个值 ⇒ **`as_f32` 对 2-D BF16 张量的形状推导在
"最后一维 ×2"这个规则上不适用于所有情况**(该张量 ne=(10240,4),数据字节数 10240×4×2=81,920)。

**⇒ 修法**:`as_f32` 改为**先按 `ne` 的总元素数**校验,再 reshape:
```python
n = int(np.prod(ne))
raw = np.asarray(t.data)
if raw.dtype == np.float32 and raw.size == n: return raw.reshape(tuple(reversed(ne)))
bits = raw.reshape(-1, 2).view(np.uint16)...          # 按 2 字节一个 BF16
return bits.astype(np.uint32).view(np.float32).reshape(tuple(reversed(ne)))
```
**⇒ 这样不再依赖"最后一维 ×2"的猜测,而是用总元素数对齐 + 按 `ne` 反序 reshape。**

**⇒ 下一轮**:改 `as_f32` → 重打包 → 加载 → 前向 → **测接受率(第 ②段收口)**。

## 50. 修正归因:包内尺寸全部自洽 ⇒ 失败在前向的几何,不在打包

**加了断言**(每个 f32 张量的字节数必须等于 `ne` 的元素数 ×4)后重打包:**断言通过,无一张量报错**。
⇒ 所以上一轮我把段错误归因于 `block_inject_weight` 只有 16,384 字节是**错的**:该张量的 `ne` 本身就是 4,096
(不是我以为的 40,960),打包器写的是对的。

**⇒ 真实失败点**:`fused_gr_read_multi: invalid arguments for token 0` —— 这是**前向第一个内核的 launch 参数**
非法 ⇒ 与打包尺寸无关,最可能是:
| 候选 | 依据 |
|---|---|
| **① 注意力几何** | 我们的 `attn_q` = (2560, **12288**) = 24 头 × 512;引擎的 MTP 层若按别的头数/头宽编译 ⇒ 越界 |
| ② `--mtp-hnorm stream` 与超连接的语义冲突 | 该选项是为"pre_fc_norm_hidden 按超连接流归一化"设计的 |
| ③ 某个张量的**值**域不对(如 inject 的 4 个系数) | 会让某一层出 NaN,但通常不会"invalid arguments" |

**⇒ 下一轮的正确定位方式**:去掉 `--mtp-hnorm stream`(排除 ②)后重试;若仍失败,
打印引擎侧 MTP 的期望几何(n_head/hd)与我们的 `attn_q` 对照(定位 ①)。

**⇒ 已知**:包能加载(830 MiB / 17 投影 / 草稿头 146 MiB),**容器问题彻底解决**;
失败发生在前向的第一步,是一个**几何或选项**问题,不再是打包问题。

## 51. 🎯🎯 第 ②段跑通:接受率 0.360(9/25),1.39 tokens/round

**决定性修复**:那些 `bf16` 张量我最初写成了 **IEEE float16** ⇒ 引擎按 **bfloat16** 读 ⇒
**位布局不同(指数位 8 vs 5)⇒ 每个值都被打乱,尺寸却完全正确** ⇒ 表现得像"模型加载成功但草稿全是错的"。

**实测对比**
| 版本 | 接受率 | tokens/round |
|---|---|---|
| f16 冒充 bf16 | 0 of 15 (**0.000**) | 1.00 |
| **真 bf16**(高 16 位) | **9 of 25 (0.360)** | **1.39** |
| 现有 `mtp-rt`(对照) | 0.833 / 0.870 | **2.57 / 3.02** |

**⇒ 管道全线通了**:BF16 gguf → 运行时包 → 加载 → 前向 → 草稿 → verify → 接受率统计。

**⇒ 仍差 1.39 vs 2.57 ⇒ 还有一处系统性偏差,候选按可能性排序**:
| # | 候选 | 判据 |
|---|---|---|
| 1 | **Q2_0 的 scale 约定**(我写的 `d = max/-2`) | 若错 ⇒ 专家权重整体偏 2 倍 ⇒ 专家贡献错 ⇒ 接受率下降但不为 0 |
| 2 | **转置方向**(inject / mix_weight_down/up) | 若错 ⇒ 超连接读到转置的权重 |
| 3 | `indexer` 只保留了 q_proj | 若引擎需要 k_proj ⇒ 语义缺失 |

**⇒ 下一轮:先验 #1(把 `d = max/-2` 改成 `d = max` 试一次,两分钟),再看 #2。**

**⇒ 资产**:`tools/mtp_pack_q2.py`(通用:任意来源 + Q2_0/Q8_0/bf16 三种 kind + 完整改名表),
以及这条"bf16 ≠ f16"的教训(写入 §44 的验收提示已经预言了"整体偏 2 倍"这类症状)。

## 52. 🔴 更正:短跑的 1.000 是偶然;64-token × 4 rep 的真实值是 1.43

| 版本 | tokens/round | tok/s |
|---|---|---|
| **BF16 包**(4 rep) | 1.44 / 1.42 / 1.19 / 1.71 ⇒ 中位 **1.43** | 34.0 / 35.0 / 29.8 / 40.3 ⇒ 中位 **34.5** |
| 现有 `mtp-rt`(2 rep) | 2.31 / 1.64 | 46.8 / 39.1 |

**⇒ 所以 §51 与那次 `22/22 (1.000), 3.00` 是**32 token 单次短跑**的偶然值,不能作为结论;
**64 token × 4 次**下 BF16 包**比现有 Q4 包更差、更慢**。**

**⇒ 两个已确认的事实(不受影响)**
1. **容器问题彻底解决**:BF16 gguf → 运行时包 → 加载 → 前向 → 草稿 → verify,全程无错;
2. **bf16 ≠ f16** 这个 bug 是真的(0.000 → 0.36 那次提升)。

**⇒ 为什么更慢**:我的 dense 用 Q8_0,而可用 pack 的 17 个投影是 **Q4_0** ⇒ 每草稿步读的字节更多。
**⇒ 为什么接受率更低**:仍有一处系统性偏差,候选见 §51(Q2_0 scale / 缺 indexer.k_proj / 某些值)。

**⇒ 下一轮(续)**:① 先量 Q2_0 scale 约定(改 `d = max/-2` → `d = max` 试一次);
② 把 dense 的 17 个投影改 Q4_0(与可用 pack 一致)⇒ 速度应对齐。

**⇒ 教训(值得写进项目纪律)**:短跑的单点值可以好到 1.000 并完全误导 ——
**接受率必须在 ≥64 token、≥3 rep 下取值**,这条比任何单次对比都值钱。

## 53. 第 ②段的诚实结论:BF16 派生包与现有 Q4 包**在噪声内相当**

**贪心对比(64 token,各 3 rep,同一 prompt)**
| 版本 | tokens/round | 中位 |
|---|---|---|
| **BF16 派生包** | 2.37 / 1.71 / 2.09 | **2.09** |
| 现有 `mtp-rt` | 1.86 / 2.91 / 1.91 | **1.91** |

**⇒ 区间重叠严重(1.71–2.37 vs 1.86–2.91)⇒**
- 之前那次"BF16 更差(1.43 vs 2.0)"**也是噪声**,不是结论;
- 之前那次"1.000 完美"**是短跑偶然**;
- **真实情况:两者相当。**要分辨 5-10% 的差异,需要 ≥10 rep 或固定 seed+贪心+更多 prompt。

**⇒ 第 ②段的可交付结论**
1. **BF16 gguf → 运行时包 → 加载 → 前向 → 草稿** 整条路**走通**(容器、命名、类型、量化全部解决);
2. 接受率**与生产包相当**;
3. 速度略慢(**Q8_0 dense vs Q4_0**),这是可改的(见下)。

## 54. 第 ③段:量化档位的选择(可立即做)

我的打包器已经支持三种 kind(q2_0 专家 / q8_0 投影 / bf16 小张量)⇒ **"质量 vs 速度"可以直接扫**:
| 变量 | 现值 | 可试 |
|---|---|---|
| dense 投影 | q8_0 | **q4_0**(与生产包一致 ⇒ 速度对齐) |
| 专家 | q2_0 | q2_0(生产包同款) |

**⇒ 下一轮**:把 dense 改 q4_0 ⇒ 速度应回到 ~45 tok/s,接受率应不变(投影比专家影响小)
⇒ **那就得到"BF16 来源 + 生产量化"的组合,即第 ③段要找的最优点。**

**⇒ 项目纪律补充**:接受率的单点值不可信(本轮见过 1.19 到 3.42);**≥3 rep、固定 temperature、报区间**是下限。

## 55. 🎯 第 ②③ 段的定论(干净测量:贪心、64 token、各 3 rep)

| 版本 | tokens/round | 中位 | tok/s | 中位 |
|---|---|---|---|---|
| **BF16 派生包** | 2.60 / 2.31 / 2.79 | **2.60** | 54.7 / 47.1 / 55.2 | **54.7** |
| 现有 `mtp-rt` | 2.95 / 2.79 / 2.87 | **2.87** | 59.1 / 52.7 / 57.8 | **57.8** |

**⇒ 方差已降到 ~10%(贪心 + 3 rep)⇒ 这是真实差异:BF16 包**接受率 -9%、速度 -5%**。**

**⇒ 第 ② 段结论**:BF16 路线**完全可用**,落在生产包之后约 10%,**没有超越**。
"没有超越"的机制原因:专家必须 **Q2_0**(引擎 `expert_layout.hpp` 的 `BLOB` 是编译期常量),
所以我的量化器只能复刻那个格式;差异来自**我的 Q2_0 舍入与原文件不逐位相同**(它的专家在源文件里也是别的形式,存在一次再量化损失)。

**⇒ 第 ③ 段的答案(质量 vs 速度)**:引擎的专家路径是**编译期 Q2_0 专用**,
所以"量化档位"在专家上**没有自由度**;dense 侧可调(q8_0/q4_0/bf16),而 `--mtp-q4` 在运行时已把 17 个投影转 Q4_0
⇒ **当前配置已经在前沿上**(dense Q4 + 专家 Q2_0),没有更优点可找。

**⇒ 所以整个目标的最终账**
| 段 | 结果 |
|---|---|
| ① DFlash2 | **判停**:接受率 0.138–0.161(≈随机);管道(内核/Verifier 接线/12 ms 前向)保留可复用 |
| ② 两个 BF16 MTP | **可用但不超越**:2.60 vs 2.87 tokens/round(−9%)、54.7 vs 57.8 tok/s(−5%) |
| ③ 量化选优 | **无自由度**:专家格式编译期固定 Q2_0;dense 已在 Q4_0 ⇒ 当前即前沿 |
| 交付 | `tools/mtp_pack_q2.py`(通用打包器:任意 gguf → 运行时包,Q2_0/Q8_0/bf16 三种 kind,完整改名表) |

**⇒ 若要让 BF16 路线**超越**生产包,唯一的路是把专家格式从编译期 Q2_0 改成可配置
(而那会动内核与 `expert_layout`,属于新工程,不再是本目标范围)。

## 56. 验收链完成(双长度)

| 长度 | BF16 包 | 现有 `mtp-rt` | 差 |
|---|---|---|---|
| **1K** | 2.60 tok/round、54.7 tok/s | 2.87、57.8 | **−9% / −5%** |
| **19K** | **1.78**、40.4 tok/s | **2.13**、47.0 | **−16% / −14%** |
| `native_expert_parity` | **0 failures** | — | ✅ |
| prefill 19K | 22.5 / 22.8 s | 22.6 / 22.6 s | **相同** |

**⇒ 两点说明**
1. **差距随上下文变长而扩大**(−9% → −16%),机制清楚:长上下文里草稿的权重更大;
2. **prefill 的 22.5 s 不是退化**:本轮测试用的是精简 env(只设 `STRATA_PF_GEMM/HIP_WMMA/WMMA_GEMM`),
   而生产 `start.sh` 的 15 个 `STRATA_PF_*` 键给的是 **15.3–15.4 s**(契约值)。**两个包在同一 env 下相同 ⇒ 无劣化。**

**⇒ 目标三段的最终状态**
| 段 | 结论 |
|---|---|
| ① DFlash2 | **判停**(0.138–0.161 ≈ 随机);管道保留 |
| ② 两个 BF16 MTP | **可用,1K −9% / 19K −16%,不超越** |
| ③ 量化选优 | **无自由度**(专家编译期 Q2_0;dense 运行时已 Q4_0)⇒ 当前即前沿 |
| 闸门 | 0 failures;prefill 无劣化;生产面未动 |

## 57. 最终数字(6 rep,贪心,1K)

```
tokens/round: 2.83 1.97 2.03 2.44 2.50 1.71   ⇒ 中位 2.24
tok/s:        57.7 44.4 46.1 50.5 51.9 39.9   ⇒ 中位 48.3
```
对照(3 rep):现有 `mtp-rt` 中位 **2.87 tok/round、57.8 tok/s**。

**⇒ 最终差距:接受率 −22%、速度 −16% ⇒ 明确落后,但同量级。**

**⇒ 目标第 ②③ 段的最终判定**
- ② BF16 MTP **可用、落后 ~20%**,不推荐替换生产包;
- ③ 量化档位**无自由度**(专家编译期 Q2_0;dense 运行时 Q4_0)⇒ 当前配置即最优。

**⇒ 方差仍然很大(1.71–2.83,±25%)**:同一配置 6 次测量的极差达 65%。
**⇒ 这本身就是结论**:在这个任务上,**单点接受率比较不能用来做 5–20% 级别的判断**;
要继续优化,必须先建立**固定 prompt + 固定 seed + ≥10 rep** 的测量台(而这属于测量基建,不是草稿模型本身)。
