# 第 4 章　显存与 KV Cache：分页块池与定长状态池的两套账本

在标准的 Transformer 推理引擎（如原版 vLLM）里，所有层的 KV Cache 都长得一模一样：序列每增长 1 个 token，所有层都往分页块（Paged Block）里追加 1 个位置的 K 和 V。

但在 **DeepSeek-V4.1-Flash** 中，这种“一刀切”的分页方案行不通了。因为它的每一层可能同时包含四种截然不同的缓存对象：

1. **压缩注意力 KV（`ca_cache`）**：把连续若干个 token 门控压缩成一个潜在向量，随序列长度线性增长；
2. **稀疏索引 KV（`ica_cache`）**：给稀疏注意力选择器（DeepSelect）打分用的超低比特索引，同样随序列长度线性增长；
3. **滑动窗口注意力 KV（`swa_cache`）**：无论是主模型的 SWA 层还是 DFlash 草稿模型，都只看最近 $W = 128$ 个 token，跟序列总长是 500 还是 50,000 毫无关系；
4. **压缩边界累加器（`ca_state` / `ica_state`）**：在相邻压缩窗口交界处暂存未凑齐一个压缩步长的残余状态，大小同样是固定的。

如果把第 3、4 种“固定大小、循环覆写”的数据也硬塞进按全长分配的分页块表里，不仅会白白浪费海量显存，还会让块回收逻辑变得极其拧巴。因此，DeepInfer 的核心设计是**建立两套独立的显存账本**：

- **账本一：`block_manager`（分页 KV 池）**——按 token 块动态增长，管理 `ca_cache` 和 `ica_cache`；
- **账本二：`state_manager`（定长状态池）**——每条活跃请求独占 1 个定长槽位（`state_id`），以环形缓冲区（Ring Buffer）方式管理 `swa_cache` 与压缩状态。

---

## 4.1 启动探底：GPU 到底能切出多少个分页块？

在分配这两本账之前，引擎先要在 `Worker.profile_num_available_blocks`（`deepinfer/worker/base.py` L209–L290）里摸清家底：

```{.mermaid caption="图 4-1　可用 KV 分页块数的探测与计算流程（deepinfer/worker/base.py L209–L290）"}
flowchart TB
  subgraph Step1["第一阶段：实测最大批次前向的峰值显存"]
    direction LR
    P1["清空缓存并重置统计<br/>empty_cache + reset_peak"] --> P2["执行 profile_run()<br/>用最大批次跑一次假前向"]
    P2 --> P3["记录前向峰值显存 peak：<br/>PyTorch 峰值 + 非 PyTorch 显存占用"]
  end

  subgraph Step2["第二阶段：扣减定长 State 池并折算分页块数"]
    direction LR
    Q1["可支配总池 = 总显存 × gpu_memory_utilization − peak"] --> Q2["优先扣除定长 State 池：<br/>减去 state_cache 字节数 × 2（主池 + 拷贝缓冲）"]
    Q2 --> Q3["跨卡对预算 all_reduce(SUM) 取均值；<br/>昇腾再按 1G 大页可用量取最小值，最后对齐到偶数"]
  end

  Step1 --> Step2
```

这里有两个值得留意的工程细节：

1. **定长 State 池优先扣除，且留双份（`× 2`）**：State 池的大小只取决于最大并发请求数 `num_state_seqs`，因此先把它的显存扣掉（乘 2 是因为除了主状态池 `state_cache`，还要留一份同尺寸的 `state_cache_to_copy` 供落盘拷贝使用，见 `base.py` L241–L243），剩下的显存再全部切成分页 KV 块。
2. **先取平均，昇腾再按 1G 大页取最小**：代码第 261–288 行先对每张卡的 KV 预算做 `all_reduce(SUM)` 再除以 `world_size`；昇腾路径还会把计划字节数向下对齐到 1G，再按各卡 1G 大页可用块数做 `all_reduce(MIN)`，最后 `// 2 * 2`。NVIDIA 路径没有这道 1G 收缩。`llm_engine.py` L449–L451 的注释仍写着取最小值，读代码时以 `base.py` 的可执行路径为准。

---

## 4.2 账本一：分页 KV 块有多大？每个 Token 占多少字节？

在 DeepInfer 中，一个分页块代表多少个原始 token 是由模型元数据锁定的：`ModelMetadata.resolved_tokens_per_block` 固定返回 **`128`**（`model_metadata_utils.py` L133–L134）。

也就是说，**逻辑上一个物理块对应 128 个原始 token**。但由于压缩注意力层每 `ratio` 个 token 才产出一个压缩 KV 条目，物理张量的第二维长度实际上是 `128 // ratio`。我们对照 `deepinfer/worker/cache_engine.py`（L150–L157）和 `layers/tilelang_ops/cache_common.py`（L95–L125），可以把两套池子的张量形状和字节账算得一清二楚：

| 所属账本 | 缓存名称 | 物理张量形状（`cache_engine.py`） | 数值格式与每条目字节数 |
| --- | --- | --- | --- |
| **分页 KV 池**<br/>（`block_manager`） | `ca_cache`<br/>（压缩注意力 KV） | `[num_blocks, 128 // ratio, 1, bytes]` | **MXFP8**：512 个 `e4m3` + 16 个 `ue8m0` 缩放因子 = **528 B**<br/>**FP4 (per-16)**：512 个 `e2m1`(256B) + 32 个 `e4m3` 缩放因子 = **288 B** |
| **分页 KV 池**<br/>（`block_manager`） | `ica_cache`<br/>（稀疏索引 KV） | `[num_blocks, 128 // ratio, 1, idx_bytes]` | **MXFP4**：`index_head_dim / 2` 字节数据 + `index_head_dim / 32` 字节 `ue8m0` 缩放因子 |
| **定长 State 池**<br/>（`state_manager`） | `swa_cache`<br/>（滑动窗口 KV） | `[num_state_seqs, swa_block_size, 1, 528]` | **MXFP8**：每个窗口槽位固定 **528 B**，环形缓冲区长度 `swa_block_size = 144` |
| **定长 State 池**<br/>（`state_manager`） | `ca_state` / `ica_state`<br/>（压缩边界状态） | `[num_state_seqs, ring_size, 2, dim]` | **FP32**：保存压缩窗口交界处的残余向量，环形长度 `ring_size = ratio + 15` |

注意表中第三列那个醒目的 **`1`**：`_kvcache_layout`（L569、L619）明确断言 `num_key_value_heads == 1`——这就是 DeepSeek 标志性的 **MLA（多头潜在注意力）** 架构：所有注意力头共享同一份压缩后的潜在 KV 向量，把 KV 显存占用压缩到了传统多头注意力的几十分之一！

---

## 4.3 账本二：为什么压缩 Ring 是 `ratio + 15`，而 SWA Ring 是 `128 + 16 = 144`？

现在我们来看定长状态池（`state_manager`）。每条进入系统的请求都会分到一个独立的 `state_id`，同时指向自己的 SWA 环形缓冲区和压缩状态环形缓冲区：

```{.mermaid caption="图 4-2　单条请求同时持有分页块表（block_table）与定长状态槽（state_id）"}
flowchart TB
  Seq["活跃请求 Sequence<br/>cache.block_table = [7, 3, 12] · cache.state_id = 5"]

  subgraph Paged["账本一：block_manager（随序列长度动态追加块，块 0 保留）"]
    direction LR
    B7["物理块 7<br/>tokens 0..127"] --> B3["物理块 3<br/>tokens 128..255"] --> B12["物理块 12<br/>tokens 256.."]
  end

  subgraph State["账本二：state_manager（每请求独占 1 个定长槽，按下标取模循环覆写）"]
    direction LR
    S5A["槽 5 · Stored 区<br/>前 20 层 SWA Ring（144 槽 × 528 B）"] --- S5B["槽 5 · Dropped 区<br/>YoCo 后半段 SWA + 压缩状态 Ring（ratio + 15 槽）"]
  end

  Seq --> B7
  Seq --> S5A
```

这里有一个极其深刻、很多读者第一次看源码都会疑惑的问题：

> 既然滑动窗口大小是 $W = 128$，投机解码草稿数是 $\text{nextn} = 5$（即一步 decode 最多送入 $k = 1 + 5 = 6$ 个 token），为什么**压缩状态 Ring** 的长度是 $\text{ratio} + 15$，而 **SWA Ring** 的长度却是 $128 + 16 = 144$？那个相差的 **`1`** 到底是从哪儿来的？

我们先把源码里的公式摆出来（见 `deepinfer/environ.py` L138–L140、L232–L235 与 `deepinfer/worker/cache_engine.py` L90–L93、L230–L231）：

1. 环境变量 `DEEPINFER_MAX_BACKTRACKING_TOKENS` 是业务回退上限，默认 `0`。真正决定 Ring 长度的是运行时函数：
   $$\text{runtime\_backtracking} = \max(\text{DEEPINFER\_MAX\_BACKTRACKING\_TOKENS},\ 3 \times \text{max\_nextn} + 1)$$
   开启投机且 `max_nextn = 5` 时，这个值是 $3 \times 5 + 1 = 16$。关闭投机解码（`DEEPINFER_USE_NEXTN_DECODE == 0`）时，该配额为 1（`environ.py` L234）。源码注释写明：要为两轮目标模型前向和一轮草稿前向预留回退历史。
2. **压缩状态 Ring 大小**（`cache_engine.py` L230–L231）：
   $$\text{compress\_ring\_size} = \text{compress\_ratio} + \text{runtime\_backtracking} - 1 = \text{ratio} + 15$$
3. **主模型 SWA Ring 大小**（`get_inference_swa_block_size`，`cache_engine.py` L90–L93）：
   $$\text{swa\_block\_size} = \text{window\_size} + \text{runtime\_backtracking} = 128 + 16 = 144$$

官方 Q&A 的 SWA 小节仍写着旧的 `134` 槽、`+6` 回退和 `20 × 134 × 528 B`。正文以当前可执行代码为准，读 Q&A 时请把这组数字换成 144 / 16。

为什么两边一个减了 1、一个没减 1？我们先用单步小数字看清最小下界，再看运行时为什么把余量放大到 16。

### 第一步：单步前向与投机回退的理论最小下界是 `W + k - 1 = W + nextn`
假设窗口大小是 $W$，本步从位置 $L$ 开始一口气往环形缓冲区里写入 $k = 1 + \text{nextn} = 6$ 个新位置：$L, L+1, \dots, L+k-1$。
- 在这一步内部，排在最前面的第 1 个 query（位置 $L$）需要回头看它前面最近的 $W - 1$ 个历史位置：$[L - (W - 1), \dots, L - 1]$。
- 同时，万一本步验证后 5 个草稿全部被拒绝，下一步要退回到位置 $L+1$ 重新开始，那 $W - 1$ 个旧历史加上位置 $L$（共 $W$ 个有效位置）也绝不能被那 5 个废草稿覆盖！
- 因此，在环形缓冲区里必须同时共存的位置总数是：
  $$\underbrace{(W - 1)\text{ 个旧历史}}_{L-(W-1)\,\dots\,L-1} + \underbrace{k\text{ 个本步新写入位置}}_{L\,\dots\,L+k-1} = W + k - 1 = W + \text{nextn}$$
- 这正是 **DFlash 草稿层 SWA** 仍取 `128 + 5 = 133`（`get_kv_index.py` L185）的原因。`minidi` 第 15 章也用这个下界画槽位覆盖图：少 1 个槽位就会覆盖历史。

### 第二步：为什么主模型要把余量放大到 16，Ring 取 `128 + 16 = 144`？
ZOS 开启后，CPU 会在第 $N$ 步还没落账时就调度第 $N+1$ 步，Prefill 与 Decode 的后处理也都会延后一步。主模型 Ring 因此要同时容纳：
- 最近一整窗 128 个历史位置；
- 两轮目标模型前向加一轮草稿前向可能写下、但尚未确认的位置。对 `max_nextn = 5`，这正好是 16 个回退槽。

压缩状态 Ring 仍比 SWA Ring 少 1，因为压缩边界只需要保住“窗口内尚未凑齐的残余 + 回退余量减 1”，与单步下界里那个减 1 是同一类账。

另外还有两件和 128 边界有关的事，读源码时不要和 Ring 公式混在一起：

1. **Decode 跨 128 边界时的状态快照（`llm_engine.py` L816 `do_copy_state` 与 `state_cache.py` L12 `select_state_slice`）**：线上系统只在序列长度跨过 **128 的整数倍**（`KVSTORE_GRAIN = 128`）时，才把当前请求的 SWA 状态拷出来。Ring 必须大到：边界后已经写入的超调位置，不会把边界前那一整窗 128 个位置挤掉。
2. **Prefill 历史窗口加载（`prepare_tensor_input_v4.cpp` L389 起 `make_swa_block_load_plan`）**：新 chunk 开始前，加载计划读取 `[history_end - 128, history_end)` 这 128 个严格先前的历史位置，再叠加上面的回退余量。

YoCo 截断的尾部保留是另一笔账：`DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` 必须满足 `keep_tokens >= window_size + DEEPINFER_MAX_BACKTRACKING_TOKENS`（`prepare_tensor_input_v4.cpp` L379–L384）。这里用的是业务回退上限，默认 0，所以检查下限是 128；README 对 V4.1 推荐 `keep_tokens = 140`。

另外，在 `StateBlock`（`cache_engine.py` L160 起）内部，槽位还被精心地划分为前半段 **Stored 区**（前 20 层 Producer SWA，每请求 `20 × 144 × 528 B = 1,520,640 B`，需要跨请求落盘复用）和后半段 **Dropped 区**（YoCo Consumer 层的 SWA 与压缩状态，可通过重算最后 128 个 token 恢复，无需落盘）。

---

## 4.4 `BlockManager` 源码剖析：为什么块 0 不用？为什么需要双锁？

不管是分页 KV 池还是定长 State 池，底层用的都是同一个 229 行的 C++ `BlockManager`（`csrc/engine/block_manager.hpp`），空闲块的具体挑选策略下沉到 `block_allocator.hpp`。

```{.mermaid caption="图 4-3　BlockManager 中单个物理块的生命周期与引用计数流转（block_manager.hpp）"}
flowchart TB
  subgraph InitPool["1. 空闲池（FIFO 双向链表，块 0 永久保留为空指针哨兵）"]
    direction LR
    Init["初始化：块 1..N-1 依次入队"] --> Free["空闲状态 (Free)<br/>ref_count = 0，allocate() 从表头弹出"]
  end

  subgraph ActivePool["2. 活跃引用池（支持 fork_seq 零拷贝共享前缀）"]
    direction LR
    Used1["独占使用 (Used)<br/>ref_count = 1"] -- "pin_block() 引用加 1" --> Shared["多请求共享 (Shared)<br/>ref_count > 1"]
    Shared -- "free() 引用减 1" --> Used1
    Used1 -- "free() 归 0 挂回空闲链表尾" --> Ret["归还空闲池"]
  end

  InitPool --> ActivePool
```

读 `block_manager.hpp` 时记住三个要点：

1. **为什么物理块 0 永远不用？** 分配器把下标 `0` 当作空指针哨兵（`block_allocator.hpp` L7：“Block 0 为保留块”），真正可分配的物理块编号是 `1 .. num_blocks - 1`。同时，在 `clone_blocks` 传递 `(src_block, dst_block)` 时，`dst_block = 0` 也天然代表“无需克隆”。
2. **三态分配检查 `can_allocate_nolock`（`block_manager.hpp` L43–L51）**：
   - 若请求所需的块数 `>= num_blocks`（超过总容量上限），返回 `AllocStatus::NEVER`，调度器直接将该请求标为 `FINISHED_IGNORED`；
   - 若所需块数 `<=` 空闲块数，返回 `AllocStatus::OK`；
   - 否则返回 `AllocStatus::LATER`，调度器暂停本轮 prefill 扩批，等待在途请求释放块。
3. **为什么单线程调度器还要加互斥锁？** `BlockManagerMutexAcquire`（`block_manager.hpp` L175–L190）按**先锁 `state_manager`、再锁 `block_manager`** 的固定顺序同时锁住两本账。原因在于 `_schedule` 一进门就调用了 `py::gil_scoped_release` 释放了 Python GIL（`scheduler.hpp` L321）！此时后台的结构化输出（SO）编译线程或多模态预处理线程可能正在并发调用 `free` 或 `fork`，固定加锁顺序既保证了线程安全，又彻底消除了死锁风险。

---

## 4.5 本章小结

- **两套显存账本各司其职**：随长度增长的压缩 KV（`ca_cache`）与索引 KV（`ica_cache`）走 128-token 粒度的分页块池；固定窗口的 SWA KV（`swa_cache`）与压缩边界状态走每请求一槽的定长 State 池。
- **两个环形缓冲区长度的精确含义**：运行时回退余量是 `max(业务上限, 3 * max_nextn + 1)`。V4.1 开启投机时该余量为 16，压缩状态 Ring 取 $\text{ratio} + 15$，主模型 SWA Ring 取 $128 + 16 = 144$。单步下界 $W + k - 1$ 仍用来理解 DFlash 的 133 槽和 `minidi` 的覆盖图。
- **轻量级 C++ 块管理**：用块 0 作哨兵、用数组双向链表实现 $O(1)$ 分配与释放、用引用计数支持 `fork_seq` 零拷贝共享前缀。

理解了显存是怎么管账的，下一章我们来看 DeepInfer 是怎么用 **零开销异步调度（ZOS）** 把 CPU 的调度开销藏进 GPU 的计算阴影里的。
