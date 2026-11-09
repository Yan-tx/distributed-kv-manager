# L600 Configuration Profiles

## Delivery Profile

`config_l600_dkv_s8_r50.json` is the validated single-L600 profile:

- fixed 1024-token chunks
- sparse frontier interval S8
- layer split 0 and load warmup 0
- restore admission ratio 0.50
- four load, stage, and save workers
- LFU host hash cache policy

## Experiment Profiles

`experiments/` contains synchronization and layer-split profiles used to validate the asynchronous layer pipeline. `joint_tuning/` contains generated configurations retained for experiment reproducibility.

The profiles use container paths such as `/kvcache`, `/kvcache_v1/local`, and `/kvcache_v1/remote`. Mount these paths to persistent host storage when cross-restart reuse is required.

