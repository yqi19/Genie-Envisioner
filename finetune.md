# Genie-Envisioner Finetune Notes

This note records the local workflow used to prepare ManiSkill data, compute action statistics, finetune Genie-Envisioner, and run inference.

## 1. Convert Replay Data To LeRobot Video

If `replay_data/.../*_rgb.h5` already exists, run the video conversion script first. This does not recollect trajectories; it converts existing replay files to the LeRobot video layout expected by Genie-Envisioner.

```bash
cd /root/workspace/Maniskill_gen_new
PIPELINE_OUT=/root/workspace/demo NUM_DEMOS=200 bash collect_demo_all_video.sh
```

The script writes LeRobot-style video datasets under paths like:

```text
/root/workspace/demo/200/huggingface_data_video/verb_color/stair_f6
/root/workspace/demo/200/huggingface_data_video/verb_color/stair_f18
```

The generated dataset should contain the standard LeRobot folders:

```text
data/chunk-000/episode_*.parquet
meta/info.json
meta/episodes.jsonl
meta/tasks.jsonl
videos/chunk-000/observation.images.base_camera/episode_*.mp4
videos/chunk-000/observation.images.hand_camera/episode_*.mp4
```

## 2. Compute Genie-Envisioner Action Statistics

After conversion, compute action and state statistics for each domain. These statistics are used by `data/lerobot_like_dataset.py` through the `stat_file` config field.

Example for `verb_color_stair_f6`:

```bash
cd /root/workspace/Genie-Envisioner

python scripts/get_statistics.py \
  --data_root /root/workspace/demo/200/huggingface_data_video/verb_color/stair_f6/data/chunk-000 \
  --data_name verb_color_stair_f6 \
  --data_type joint \
  --action_key action \
  --state_key observation.state \
  --save_path stats/verb_color_stair_f6.json
```

Example for `verb_color_stair_f18`:

```bash
cd /root/workspace/Genie-Envisioner

python scripts/get_statistics.py \
  --data_root /root/workspace/demo/200/huggingface_data_video/verb_color/stair_f18/data/chunk-000 \
  --data_name verb_color_stair_f18 \
  --data_type joint \
  --action_key action \
  --state_key observation.state \
  --save_path stats/verb_color_stair_f18.json
```

The generated files are currently:

```text
/root/workspace/Genie-Envisioner/stats/verb_color_stair_f6.json
/root/workspace/Genie-Envisioner/stats/verb_color_stair_f18.json
```

Each file contains keys like:

```text
verb_color_stair_f6_joint
verb_color_stair_f6_delta_joint
verb_color_stair_f6_state_joint
```

The domain name in the config must match the prefix in the stats file.

## 3. Finetune GE-Act

The existing local runs were action-only finetuning runs, not video-only adaptation runs. The important config fields are:

```yaml
return_action: true
return_video: false
train_mode: 'action_full'
add_state: true
```

The model starts from:

```text
deploy/deploy/genie_envisioner/GE_base_fast_v0.1.safetensors
```

### f6 Run

Config:

```text
configs/ltx_model/policy_model_lerobot.yaml
```

Dataset:

```text
/root/workspace/demo/200/huggingface_data_video/verb_color/stair_f6
```

Run:

```bash
cd /root/workspace/Genie-Envisioner
bash scripts/train.sh main.py configs/ltx_model/policy_model_lerobot.yaml
```

Output:

```text
output_checkpoints/2026_04_16_08_09_35
```

Saved checkpoints:

```text
output_checkpoints/2026_04_16_08_09_35/step_8000/diffusion_pytorch_model.safetensors
output_checkpoints/2026_04_16_08_09_35/step_16000/diffusion_pytorch_model.safetensors
```

### f18 Run

Config:

```text
configs/ltx_model/policy_model_lerobot1.yaml
```

Dataset:

```text
/root/workspace/demo/200/huggingface_data_video/verb_color/stair_f18
```

Run:

```bash
cd /root/workspace/Genie-Envisioner
bash scripts/train.sh main.py configs/ltx_model/policy_model_lerobot1.yaml
```

Output:

```text
output_checkpoints/2026_04_16_11_54_57
```

Saved checkpoints:

```text
output_checkpoints/2026_04_16_11_54_57/step_8000/diffusion_pytorch_model.safetensors
output_checkpoints/2026_04_16_11_54_57/step_16000/diffusion_pytorch_model.safetensors
```

## 4. Run Inference

Use `scripts/infer.sh`. Pass the actual `.safetensors` file, not only the `step_*` directory.

Example for `verb_color_stair_f6`:

```bash
cd /root/workspace/Genie-Envisioner

CUDA_VISIBLE_DEVICES=0 bash scripts/infer.sh main.py \
  configs/ltx_model/policy_model_lerobot.yaml \
  output_checkpoints/2026_04_16_08_09_35/step_16000/diffusion_pytorch_model.safetensors \
  outputs/f6_infer \
  verb_color_stair_f6
```

Example for `verb_color_stair_f18`:

```bash
cd /root/workspace/Genie-Envisioner

CUDA_VISIBLE_DEVICES=0 bash scripts/infer.sh main.py \
  configs/ltx_model/policy_model_lerobot1.yaml \
  output_checkpoints/2026_04_16_11_54_57/step_16000/diffusion_pytorch_model.safetensors \
  outputs/f18_infer \
  verb_color_stair_f18
```

The inference script uses one GPU:

```text
torchrun --nnodes=1 --nproc_per_node=1
```

## 5. 4090 Notes

For the current GE-Act action inference setup, a single RTX 4090 24GB should likely be enough. The local config uses bf16, `sample_size: [192, 256]`, two cameras, and action-only inference.

For training, a single 4090 is not recommended with the current config. The existing runs used multi-GPU Deepspeed:

```text
verb_color_stair_f6  -> train_batch_size 64, 8 GPUs
verb_color_stair_f18 -> train_batch_size 32, 4 GPUs
```

For video generation inference, memory pressure is higher than action inference. If it OOMs on a 4090, reduce `chunk`, `num_inference_step`, camera count, or other video generation settings.

## 6. Local Checkpoint Summary

Current local finetuned outputs:

```text
output_checkpoints/2026_04_16_08_09_35  -> verb_color_stair_f6, action_full
output_checkpoints/2026_04_16_11_54_57  -> verb_color_stair_f18, action_full
```

Both runs contain validation videos under `Validation_step_*` and model weights under `step_8000` / `step_16000`.

The training logs show the jobs were interrupted with `KeyboardInterrupt`, but valid checkpoint files were already saved at step 8000 and step 16000.
