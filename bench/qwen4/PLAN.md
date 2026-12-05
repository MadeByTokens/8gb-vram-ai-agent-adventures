# Qwen4-35B-A3B: plan and state

Started 2026-12-04. Branch `qwen4-35b-a3b` in this repo; fork branch `adventures-sync-2026-12-04`.
Read this first after a restart, then continue with the first unchecked step.

## Facts established (2026-12-04)

- Model: `Qwen/Qwen4-35B-A3B` revision `849378c`, Apache 2.0, released 2026-12-03. GGUF arch `qwen4exp`
  (the same as Qwen3.8-Flash-Next). 35B / 3B active + 20B n-gram table (`per_layer_token_embd`, layer 2)
  + 1-layer MTP head. Qwen3.6's layout (40 layers, 30 DeltaNet + 10 attention, 256x512 experts, 8+1 active,
  2 KV heads x 256) plus sparse attention (indexer, 2048-token budget) and 4-branch hyper-connections.
- File: Unsloth `UD-IQ4_XS` at revision `85a5118`, pinned in `scripts/download-models.sh` (`qwen4`):
  shard 1 = 20.5 GB (model + MTP head, `nextn_predict_layers=1`), shard 2 = 11.5 GB (only the n-gram
  table, read from disk on demand under `--lazy-mode auto`), `mmproj-F16.gguf` 0.9 GB.
- Estimated from config (not measured): KV at 128K q8_0 ~1.33 GiB, indexer ~0.08 GiB, DeltaNet state 60 MiB.
- Our old default build (`adventures-sync-2026-11-08`) can't load it: tokenizer pre `qwen4` unknown.
  Needs upstream `74e7f4465` (#33626).
- Fork: a full merge of upstream into our branch gave 66 conflicted files (mostly PrismML CUDA kernels),
  and Dory, LocateAnything, the LFM2.5-VL template fix and the test port no longer cherry-pick cleanly.
  So `adventures-sync-2026-12-04` = upstream `df636cd87` (2026-12-04) + `--moe-cache-max-batch`
  only (`7fd00690b`, hand-applied: upstream's `max_batch` constant became the configurable member).
  It lives in a worktree, `../llama.cpp-sync1204`, built in its own `build/`. **The default build and
  every other model are untouched**; only `QMODEL=qwen4` uses the new build (`QWEN4_LLAMA`).
  Bonsai 2 (PTQ1_0), Dory and LocateAnything still need the old build. Pushed to origin 2026-12-04.
- Smoke test of the new build: LFM3-1.7B 104 tok/s (old build: 106).
- Known upstream bug: #33673, CUDA illegal memory access with MTP draft depth >= 2. Use `--spec-draft-n-max 1`.
- Template: `reasoning_effort` must be one of xhigh/high/low/off (anything else raises). pi entry
  `qwen4-35b-a3b` in `config/pi-provider.json` maps minimal/low->low, medium/high->high, xhigh->xhigh.
  `preserve_thinking` defaults to true.
- pibench firewall re-added 2026-12-04 07:04 (preflight: SEALED). Lost again on reboot/Docker restart.
- Desktop VRAM by day: ~1.9 GB in use (measure before sizing NCMOE / the cache).

## Steps

- [x] 1. Fork branch + worktree + CUDA build (`adventures-sync-2026-12-04`, `7fd00690b`)
- [x] 2a. Pin + `run-qwen.sh` block (`QMODEL=qwen4`, NCMOE 34 placeholder) + pi provider entry
- [x] 2b. Download finished (2026-12-04 07:55, all three sha256 OK; sda has ~11 GB free after it) and sha256 OK (`bash scripts/download-models.sh qwen4`; log in the scratchpad).
      **Load nothing big while it runs** (oomd).
- [x] 3. (done: all three **clean**, see docs/security.md; Unsloth's template renders identically to Qwen's on 180 cases, `bench/audits/2026-12-04/render_cmp.py`) Audit: `utils/audit-gguf.py` on both shards and the mmproj, `--ref` = Qwen's
      `tokenizer-compat/chat_template.jinja` at `849378c` (fetch it into `bench/audits/2026-12-04/`).
      Save output in `bench/audits/2026-12-04/`, read every WARN, add a row to docs/security.md.
      Unsloth's template (11373 chars) differs from Qwen's (11897): read the diff.
- [x] 4. (done 2026-12-04: RSS 20.3 GB, so the n-gram table stays on disk; PSI 0; KV 128K q8_0 = 1360 MiB measured) First load: `systemd-run --user --scope`, watch `/proc/pressure/memory` (stop if `some avg10` > 30),
      log RSS, VRAM, and whether the n-gram table stayed on disk (load log / RSS ~20 GB not ~32).
- [x] 5. (done: NCMOE 34 OOM at KV; NCMOE 38 -ub 2048 OOM at the 1.5 GiB compute buffer; NCMOE 38 -ub 1024 fits,
      own peak 7356 MiB with the desktop: decode 25.3, prefill 273 tok/s, tool call OK. MOE_CACHE=1100 mb128: 25.5 / 159,
      so static it is; run-qwen.sh now has _ncmoe=38 _ubatch=1024. Raw: bench/qwen4/raw/) Speed, tool-less: `scripts/qwen-bench.py` for an NCMOE sweep (find the fit at 128K q8_0, batch 2048),
      then the expert cache (`MOE_CACHE=<MiB>`, `MOE_CACHE_MAX_BATCH=128`); set `_ncmoe`, `_moecache`,
      `_moecache_desk`, `_moecache_maxbatch` in `run-qwen.sh` from the measurements. Compare with Qwen3.6
      (22.8 static / 39.4 cache, prompt 221 tok/s).
- [x] 6. (done: doctests pass, 0/500 wrong, 991 tokens, 27.9 tok/s; bench/qwen4/raw/qwen-codecheck.txt) Code check: `scripts/qwen-codecheck.py` (sandboxed, never run model code on the host).
- [x] 7. (done 2026-12-04: **17/18 full passes** (Qwen3.6 16/18); only login-goodreads r3 failed, 1/3 tests.
      First attempt died: pi sent reasoning_effort "medium", which the template rejects; run-bench.sh now copies
      qwen4's thinkingLevelMap into its models.json. Log: bench/qwen4/raw/pibench-qwen4-r3.log; ran without the cache: `systemd-run --user --scope --unit=pibench-qwen4 env MODELS=qwen4 REPEATS=3 bash bench/run-bench.sh`, log scratchpad/logs/pibench-qwen4.log) pibench: `MODELS=qwen4 MOE_CACHE=auto REPEATS=3 bash bench/run-bench.sh` (preflight first);
      compare with Qwen3.6 16/18. Check reasoning is echoed back (preserve_thinking) and tool calls parse.
- [x] 8. (done: at NCMOE 38 the MTP context's 571 MiB compute buffer does not fit, nor at 39; fits at NCMOE 39 with
      `-ot blk\.40\.ffn_.*_exps=CPU` (7321 MiB). Acceptance 90%, mean len 1.9, but decode 24.7 vs 25.3 and prefill 246 vs 273
      without MTP: verifying 2 tokens reads ~2x the CPU experts. Not worth it; raw/qwen-bench-mtp1-*.txt) MTP: add `--spec-type draft-mtp --spec-draft-n-max 1` via EXTRA_ARGS (run-qwen's MTP=1 is dense-only);
      measure decode and acceptance vs no MTP; VRAM cost comes out of the cache.
- [x] 9. (done 2026-12-04 except the vision probe and docs/up-next.md, which has unrelated uncommitted edits) Vision probe (optional), docs: `docs/models/qwen4-35b-a3b.md`, `scripts/llm` entry (NAMES, model(),
      page()), scoreboard row, cheatsheet (`scripts/llm list --md`), `docs/up-next.md`, `docs/reproduce.md`,
      `bench/check_numbers.py`. Commit inputs + raw outputs with the write-up.
- [x] 10. (both repos pushed 2026-12-04 with the user's OK) Ask the user before: pushing either repo, making the new build the default, or retrying the
      full merge (Bonsai 2 / Dory / LocateAnything onto the new upstream).
