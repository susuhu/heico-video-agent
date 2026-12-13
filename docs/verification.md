# Handoff verification

The source checksum check and the following CPU commands were exercised on Linux with Python 3.12. The CPU walkthrough uses the production controller and synthetic model replies. It emitted 21 events, two distinct frames, five image presentations, six calls, a voluntary finish and the expected clock answer. The 21 unit tests cover request filtering, clocks, variable frame rate boundaries, quotas, lookup exclusions, empty indexes, duplicate frames, worker errors, immutable output directories and offline request matching.

```bash
sha256sum --quiet -c provenance/frozen-files.sha256
python -m unittest discover -s tests -v
python -m examples.walkthrough runs/first-look
```

Additional checks used authorized assets for the 27B development case 1559383. These commands use the original development index when configured in the local asset file. Full private outputs were kept outside the repository.

- Exported the Segment training-split request and compared all six fields with the frozen pilot request.
- Loaded the CPU PeskaVLP encoder, validated the existing 2-fps index, selected 64 AKS frames with the portable selection launcher and passed the original selection-manifest validation.
- Decoded 64 Uniform frames and 64 AKS frames, then prepared both inputs with the real local 27B processor. Each input contained 8,190 tokens.
- Verified the archived M5 trajectory against the frozen verifier. It contained 21 events, six model calls and 14 distinct frames. Rejoined its saved prediction to the annotation offline and ran FOCUS 0.4.0. The verdict was incorrect, matching the archived verdict. This temporal case used deterministic scoring.
- The host exposed no NVIDIA device. Fresh Qwen generation, an LLM-judged answer, a newly computed full-video index and a full benchmark evaluation remain unverified through the portable launcher. Dependency installation into a new model or retrieval environment was not exercised. Real-asset checks reused the originating environments.

See [setup](setup.md) for the commands to repeat the request, index, live comparison and offline scoring with your local assets.
