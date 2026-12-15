# Continuing the work

Start with the CPU walkthrough, then run the [one-question comparison](docs/setup.md#run-one-development-question) on a development video. Record the selected timestamps, question ID and official verdict for M5 and the baselines. To see why they disagree, use the dashboard to put the selected views in temporal order, identify the first packet that contains relevant evidence, and inspect the observer's report and the subsequent decision. Read references only during this offline analysis.

**First research task.** Find a development question that Uniform answers correctly and M5 misses. Does M5 miss the relevant interval, retrieve a relevant frame and leave it undisplayed, misread it, or lose the evidence at final answering? Development question 1559383 is a separate known formatting example. The grammar made its early timestamp parseable and it still received an incorrect verdict. Check Uniform's saved or newly scored verdict before counting any paired disagreement.

## Experimental practice

- Keep Uniform and AKS as independently selectable frozen controls. Compare by question ID, report Segment and Procedure separately, and report both gains and losses. Changes to frame selection can also change how much evidence the answerer sees.
- Keep inference label-free. Freeze development IDs, checkpoint, prompts, seed, decoding, image size and budgets for a matched comparison. Keep the official timestamp tolerance, parser, label mapping and split intact.
- Start every live agent run at the question with empty evidence. Save all calls, raw outputs, frame IDs, timestamps, stop reason, costs, source revision and settings. Use archived traces offline. Preserve failed trajectories alongside successful ones.
- Count distinct frames, cumulative presentations, calls, tokens and latency. Review individual paired examples before scaling up. The development cohort uses the training split; the test set has already informed prior analysis.
- A later GRPO experiment depends on beating matched AKS under predefined per-track criteria. That prerequisite remains open.

## Lineage and navigation

The original work moved from one-shot Uniform/AKS through frozen ReAct policies, then split visual observation from text-only selection in the provisional-QA controller. M5 retained that bounded controller and introduced role-specific prompts. Its last evaluated profile added temporal output grammar. Some trace fields still say `provisional-qa-v1` because that is the parent controller's schema. Check `prompt_profile` for the experiment identity.

Edit [role prompts](vlm_reasoning/m5_prompts.py) for what Qwen sees, [the controller](vlm_reasoning/adaptive_controller.py) for how it decides and stops, and [the tool layer](vlm_reasoning/adaptive_tools.py) for which frames can be returned. New behavior should have its own named configuration. Use the [ordered question IDs](configs/heico-dev96-ids.json) to reproduce the sealed 96-question pilot in its original order: 48 Segment questions followed by 48 Procedure questions. The [cohort grouped by video and track](configs/development-cohort.json) records the six training videos and the checksum of the ordered list. The index hashes in that historical cohort file identify its original index build. Relocated indexes have their own recorded identities.
