# How step4_finetune_mask_decoder.py was built (for reference only; not needed to run anything)

Step 4 was generated from the project's original box-prompt trainer by two small scripts that apply fixed text
replacements, so every change is visible:

1. `original_box_prompt_trainer.py` - the original trainer (box prompts).
2. `build_point_prompt_trainer.py` - turns it into `point_prompt_trainer.py` (one point prompt per crown, fixed test points).
3. `build_step4_trainer.py` - turns that into step 4 (adds options used in other experiments; the paper uses `--fusion none`).

These files keep their original folder references (`code/`, `tool/`) from the main repository.
