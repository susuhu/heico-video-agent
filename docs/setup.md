# Set up a real development run

Use the commands below from the root of this repository on Linux. The supported workflow runs one question at a time so a new maintainer can inspect all of its inputs and outputs. Full-test counts in the results document come from the historical 6,000-question runs. Keep real videos, model files, local configuration and all generated traces outside version control.

## Assets

| Asset | How to obtain it and expected layout |
| --- | --- |
| HeiCo-FOCUS questions and videos | Obtain access to the [HeiCo-FOCUS release](https://huggingface.co/datasets/orena-dkfz/heico-focus-vqa) and the underlying Heidelberg videos under their respective terms. Set `data` to a directory containing `data/{segment,procedure}/{train,test}.parquet` and `videos/<original filename>.avi`. Preserve original filenames and video timestamps. |
| Base model | Download the full model snapshot, including tokenizer, processor and generation config. The `model` and `revision` entries and weight-shard SHA-256 values in [27B](../configs/Qwen3.6-27B.json) and [9B](../configs/Qwen3.5-9B.json) identify each upstream snapshot. Only the selected backbone is required. |
| Frame-SFT LoRA | Use the [matching private adapter](#frame-sft-adapters). The runner checks the weights against the selected model profile. |
| PeskaVLP | Obtain the pinned SurgVLP source, config and PeskaVLP weights as shown below. Use its CPU environment for the worker and indexing. Its BERT tokenizer and image-backbone initialization use local caches after the first load. The [encoder manifest](../configs/PeskaVLP.json) records their source, preprocessing, library versions and hashes. |
| FOCUS judge | For official offline scoring, download the full [Qwen3.5-4B snapshot identified here](../configs/Qwen3.5-4B.json). The scorer checks its weight shards. Some answer types are graded directly by the official evaluator. |
| Historical traces | Request authorized access from the originating project maintainer using the exact [archive identifiers](../provenance/README.md). The portable commands create fresh runs directly from your own assets. |

## Environments

The frozen answering environment used Python 3.12, bfloat16, SDPA and one GPU. The 27B pilot reached about 59 GB allocated GPU memory. The full-test launcher waited for 70,000 MiB free before launch. The worker used Python 3.11 and CPU PyTorch. The files below pin the principal packages observed in those environments. Platform-specific GPU wheels and drivers must be compatible with the host. Keep both environments separate.

```bash
python3.12 -m venv .venv-model
.venv-model/bin/python -m pip install -r requirements/model.txt
python3.11 -m venv .venv-retrieval
.venv-retrieval/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/retrieval.txt
mkdir -p assets/weights
git clone https://github.com/CAMMA-public/SurgVLP.git assets/SurgVLP
git -C assets/SurgVLP checkout 85e858998eec47614614b89f6af1363e0ad3f47b
curl -L --fail 'https://seafile.unistra.fr/f/65a2b1bf113e428280d0/?dl=1' -o assets/PeskaVLP.zip
python3 -m zipfile -e assets/PeskaVLP.zip assets/weights
cp configs/assets.example.json configs/assets.local.json
```

Set the paths in `configs/assets.local.json`. Relative entries are resolved against that file's directory. `retrieval_python` must point to the worker environment's Python. Set `hf_cache` and `torch_cache` to populated caches, or allow the first worker/index run to fetch Bio_ClinicalBERT and ImageNet initialization weights. If your machine uses a model mirror, place the pinned base snapshots in the configured directories. A Hugging Face CLI installation can fetch each public snapshot with `hf download MODEL_ID --revision REVISION --local-dir DIRECTORY` using the values in its JSON profile.

## Frame-SFT adapters

Choose one model and use its matching base and adapter. The adapter contains both
LoRA weights and the trained visual merger. The processor comes from the base.
Review the [HeiCo-FOCUS access conditions](https://huggingface.co/datasets/orena-dkfz/heico-focus-vqa)
and accept the applicable terms before requesting the files from the maintainer.

The adapter repositories are private to the maintainer. A repository URL alone
does not grant access. For an authorized offline handoff, put
`adapter_config.json` and `adapter_model.safetensors` together in the adapter
directory below. Keep the default paths in `configs/assets.local.json` or
update them to point to your local copies.

For accounts with Hub access, run `.venv-model/bin/hf auth login` with your own
account before downloading. Run the commands for your chosen model from the
repository root. Skip the adapter download if the maintainer provided the files
directly. The final command checks the adapter against the frozen profile.

### Qwen3.6-27B

Use `assets/adapter-27b/` for the adapter from `qwen3.6-27b-frame-sft-brciIf6z/sft/adapter`.

```bash
.venv-model/bin/hf download Qwen/Qwen3.6-27B --revision 1cda14dd71a3f47115850eb790f416f165da1cb5 --local-dir assets/Qwen3.6-27B
.venv-model/bin/hf download HuSusu/heico-focus-qwen3.6-27b-sft --revision 0416a7cda64e4f32adbb686e3cf1da0503387080 --local-dir assets/adapter-27b
echo 'cdf60af2014239f5692d7c2d12ebfa80a7e763e734af04414acd26ed9bd878a4  assets/adapter-27b/adapter_model.safetensors' | sha256sum -c -
```

### Qwen3.5-9B

Use `assets/adapter-9b/` for the adapter from `qwen3.5-9b-frame-sft-rYgw9EJ9/sft/adapter`.

```bash
.venv-model/bin/hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir assets/Qwen3.5-9B
.venv-model/bin/hf download HuSusu/heico-focus-qwen3.5-9b-sft --revision 4b9df618821a8f018376bcac0cbef7d3d9c4fb9f --local-dir assets/adapter-9b
echo '2abfb2697367282cb4418f839885c1f6de4a52c48b6d725dc49ab177db37db0a  assets/adapter-9b/adapter_model.safetensors' | sha256sum -c -
```

## Run one development question

Here `train` selects the annotation file containing the sealed development cohort. The command performs inference on an existing question. Request export selects five annotation columns and adds the supplied track. No answer or temporal reference is written to the request.

```bash
source .venv-model/bin/activate
asset_config=configs/assets.local.json
request_file=runs/1559383/request.json
python -m handoff request --assets "$asset_config" --split train --track segment --id 1559383 --output "$request_file"
python -m handoff index --assets "$asset_config" --request "$request_file"
export CUDA_VISIBLE_DEVICES=0
python -m handoff run --method m5 --model Qwen3.6-27B --assets "$asset_config" --request "$request_file" --output runs/1559383/m5
python -m handoff run --method uniform --model Qwen3.6-27B --assets "$asset_config" --request "$request_file" --output runs/1559383/uniform
python -m handoff run --method aks --model Qwen3.6-27B --assets "$asset_config" --request "$request_file" --output runs/1559383/aks
python -m vlm_reasoning.dashboard runs/1559383/m5 runs/1559383/uniform runs/1559383/aks --video-root assets/heico-focus/videos
```

Set the dashboard video root to your actual videos directory. The index command builds a 2-fps index of the **whole requested video** or validates a compatible existing index. Video fingerprints include absolute path, size and modification time. After moving a video, point `index` to a fresh directory and rebuild there. Indexing can dominate the first run. Uniform can run with just the video, question, checkpoint and adapter. AKS adds a separate selection manifest. M5 also loads the retrieval model for interactive lookups.

Each inference invocation checks the weight hashes and uses a fresh output directory. Reserve time for reading large checkpoint shards at startup. For a retry choose a new directory and keep the original for diagnosis. Open `events.jsonl` for M5's full event trace, `predictions.jsonl` for the output and `trace_verification.json` for the verifier summary. A failed run may contain only a partial trace. For the baselines, `predictions.jsonl` includes selected frame IDs, timestamps, token counts and latency; the AKS manifest also contains selection costs and provenance.

## Score the saved predictions

Run scoring independently of inference and choose the same annotation split used to export the request. Each invocation joins by identity, verifies the question and its time window, and writes the exact FOCUS 0.4.0 verdicts and summaries to a fresh directory.

```bash
for method in m5 uniform aks; do
  python -m handoff score --assets "$asset_config" --split train --run "runs/1559383/$method" --output "runs/1559383/${method}-scored"
done
```

Read `segment/results.csv` or `procedure/results.csv` for the verdict. Compare methods by question ID. The scored directory contains reference-bearing records and belongs in the authorized working environment. For a cohort study, aggregate per video within each track using the official evaluator. An average of single-case score summaries does not reproduce the official bucket-weighted FOCUS SCORE.
