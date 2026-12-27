# Acknowledgments, References, and Source Code Errata Notes

## 1. Acknowledgments and Version Statement

- **The DeepInfer Open-Source Project**: Open-sourced by the DeepSeek-AI team (repository: `https://github.com/deepseek-ai/DeepInfer`, licensed under Apache License 2.0). All source file paths, function names, line numbers, and default configurations in this book are strictly locked to and verified against commit **`cdd32f0ce5827ccdb817745d961d27c5353ec61e`** (2026-12-16, `fix(sampler): fall back to EOS for fully masked logits`). Copyright of quoted source snippets and documentation excerpts belongs to their original authors and is used solely for technical analysis and educational purposes.
- **Official Technical Q&A Document (Official Q&A)**: Refers to `doc/inference_deployment_qa.md` included in the repository (currently v0.2; a later commit corrected the asynchronous scheduling order). Wherever this book cites production deployment figures—such as online E/P/D disaggregation ratios, 3FS distributed KVCache storage, production throughput numbers, or empirical EPLB metrics—it explicitly labels them as "Official Q&A" to indicate their source. The Q&A SWA section still prints 134 slots and an `L − 134` hit cap; the main text follows the executable 144-slot ring.
- **Open-Source Community Lineage**: DeepInfer's `README.md` acknowledges vLLM, SGLang, and TensorRT-LLM; the Official Q&A also notes that its zero-overhead asynchronous scheduling (ZOS) draws inspiration from SGLang and Nanoflow.
- **Companion Code and Licensing**: The CPU pedagogical engine `minidi/` implemented in Part II of this book, along with all unit tests in `tests/`, plotting scripts in `scripts/`, and the build pipeline, are original works of this book open-sourced under **MITNC-1.0**; the text and diagrams of the book are released under the **CC BY 4.0 License**.

---

## 2. Notes on Two "Comment vs. Implementation Discrepancies" in DeepInfer's Source Code

During our line-by-line verification of commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`, we found two places in the upstream codebase where a function comment contradicts or diverges from the actual executable logic. We record them here as a reference for readers browsing the upstream code (both the main text of this book and `minidi` strictly follow the **actual executable code**):

1. **Preemption direction in `_schedule_decode` (`csrc/engine/scheduler.hpp` L601 vs. L666–L677)**:
   - *What the comment says*: The function header comment on line 601 states that when blocks are insufficient, it preempts the sequence with the *shortest* output ("block 不足时抢占 output 最短的 seq").
   - *What the code actually does*: Lines 668–669 sort `running` in descending order via `a->get_output_len() > b->get_output_len()` (so `running[0]` has the longest output and `running[r-1]` has the shortest output). The right pointer then schedules sequences into the batch starting from `r - 1` (shortest output, matching the `// LCFS` comment on line 666), whereas when blocks run short, the left pointer calls `_preempt(running[l])` starting from `l = 0` (**longest output**). This actual behavior is completely consistent with the comment on `insufficient_system_resource` in `csrc/engine/sequence.hpp` L56 ("if kvcache is about to overflow, the task occupying the most kvcache will be forcibly terminated by us").
2. **Multi-GPU block count aggregation in `profile_num_available_blocks` (`deepinfer/engine/llm_engine.py` L449–L451 vs. `deepinfer/worker/base.py` L261–L288)**:
   - *What the comment says*: The docstring of `LLMEngine._init_cache` (L449–L451) states that it takes the **minimum** number of available blocks across all workers.
   - *What the code actually does*: `Worker.profile_num_available_blocks` first `all_reduce(SUM)`s each rank's KV budget and divides by `world_size`, which is the average. On Ascend it then caps that plan by the minimum free 1G-hugepage capacity across ranks, and finally aligns with `// 2 * 2`. The NVIDIA path has no 1G cap.

---

## 3. Feedback and Errata

If you spot any typos, technical oversights, or have suggestions for improvement while reading this book or running `minidi`, you are warmly welcome to open an issue for discussion at `https://github.com/cluster1900/deepinfer-reader/issues`.
