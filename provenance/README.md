# Provenance

The originating project is [susuhu/VLM_temporal_reasoning](https://github.com/susuhu/VLM_temporal_reasoning). The December 7 M5 freeze was based on `e782cfb28ac3c1ae130677b749b7d8f81abc10a4` plus its saved source snapshot. The original full source manifest SHA-256 is `34e9655f1da51d2846642b420ecdbfa0b78f787aaa281b81ddff446ebcdff24f`; the original checkout diff SHA-256 is `2db86d655a29a0df904297efc4de24b0fabedc89f78df0e25c75b5bd2ee0ae7f`. A checkout of the base commit alone does not identify the executed files.

The exported runtime, trace verifier and synthetic retrieval tests were copied from the verified frozen snapshot. From this repository root, verify their exact bytes with:

```bash
sha256sum --quiet -c provenance/frozen-files.sha256
```

The portable command line, setup files, CPU walkthrough and handoff tests are additions. The supported entry point bypasses the historical storage setup in `heico.main`. Its baseline calls reuse `heico.predict`, `retrieval.make_selections` and `heico.score`. M5 calls the frozen `M5Trajectory` with the temporal-grammar profile explicitly selected. Run configuration records the executing source fingerprint, resolved assets, installed core versions and frame limits. Preserve the exact source snapshot for future experiments involving local changes.

| Original study | Identifier in the originating archive |
| --- | --- |
| Full test report | `analysis/post_m4/26_qwen_agent_full_test/REPORT.md` |
| Full test source, diff and source hashes | `runs/m5-grammar-full-YHyDtivJ/{source,checkout.diff,source.sha256}` |
| Full test traces and dashboard inputs | `runs/m5-grammar-full-YHyDtivJ/<backbone>/questions/<question_id>/events.jsonl` and `runs/m5-grammar-full-YHyDtivJ/<backbone>/agent_scored/` |
| Temporal-grammar development pilot | `analysis/post_m4/25_m5_temporal_grammar/REPORT.md`, archive `runs/m5-grammar-27b-zASf45XP/` |
| Role-specific pilot | `analysis/post_m4/24_m5_role_specific_pilot/REPORT.md`, archive `runs/m5-27b-dev-gYN6LD9b/` |

The new repository contains aggregate results, source and synthetic test inputs. Ask the project maintainer for access to the protected adapter directories, videos or original traces. Repository visibility and a software license are decisions for the project owner.
