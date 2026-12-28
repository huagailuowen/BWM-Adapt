# Reproducing the released checkpoints

This folder records what is needed to retrain the 13 released checkpoints
(Hugging Face `huagailuowen/T2-z-Files`, full set on ModelScope dataset
`huagailuowen/T2-z-ckpt`). It adds the pieces that previously lived only in
untracked `tmp/` folders or outside the repo.

- `run_configs/`: the exact generated configs the sim runs trained with. They
  were written by the committed launchers from committed templates in
  `configs/train/`; they differ from the templates only in machine paths and
  resume fields (`model_paths`, `ckpt_path`, `output_path`,
  `grouped_context_resume_*`).
- `rebuttal_mass_friction_canonical_144073/`: launcher, config, data-prep and
  training entry of job 144073, which was launched from
  `/hai/scratch/cyzhou05/tmp/massfric_mainview_training_20261021/` and never
  committed before. `train.sbatch` expects these files in its `RUN` folder;
  edit `REPO`/`RUN`/`BENCH` paths before reuse. `dataset/` holds the training
  manifest snapshot.
- `rebuttal_friction_main120/`: the exact copy of
  `train_stage1_cached_mainview.py` that the run executed (the committed
  `scripts/train_stage1_cached_mainview.py` is a generalised rewrite reading
  the same 6 env x 8 action batch from the config) and its training manifest.
- Training manifests that no committed script rebuilds are committed under
  `data/` at the paths the configs reference.

Full source datasets (all environments and episodes, not only the training
subset) are on ModelScope `huagailuowen/T2-z-ckpt` as
`dataset/<checkpoint>.tar.zst`; `dataset/SOURCES.tsv` lists the original path,
file count and sha256 of each archive. Not in the repo: Wan2.2-TI2V-5B weights,
the base checkpoint `ckpt/BLM/step-12000.safetensors`, and the Python env.

## Per checkpoint

**Exact training manifests for all 62 released checkpoints** (13 Ours, 33 baselines, 9 ablations, 12 rebuttal):
`reproduce/MANIFESTS.tsv` maps each checkpoint to the manifest it was trained on. Shared manifests are under
`data/<name>/`; manifests that a launcher generated inside its run directory are copied to
`reproduce/run_local_manifests/<run>/` (copy them back to `outputs/<run>/` and replace the absolute
prefix `/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt` or `/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt`
with your repo root). The launch files of the canonical Mass x Friction oracle run (job 161431), which lived outside
the repo, are in `reproduce/rebuttal_mass_friction_oracle_161431/`. The same files are on ModelScope
`huagailuowen/T2-z-ckpt/manifests/`.

Trainer commit = version of `scripts/train_stage1_grouped_context.py` current
when the job started (HEAD is newer; older versions are in git history).

| Checkpoint | Jobs (resume chain) | Launcher | Exact config | Manifest | Trainer commit |
|---|---|---|---|---|---|
| sim_pushbox_friction | 88823 | `jobs/run_stage1_6fric_65_105_grouped_c_uniform_structured4f8a_2gpu_48h.sh` | `run_configs/curc32r65ib2-nc015_88823.yaml` | `data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/` | `d54037d` |
| sim_gravity | 89152 | `jobs/run_stage1_event80_curriculum_c32_variant_2gpu_24h.sh` | `run_configs/gravity80_full61_c32_oldrandom_s1_89152.yaml` | `scripts/prepare_gravity_bwm_dataset.py` (defaults) | `906f53f` |
| sim_mass_collision | 108592 -> 108989 | `jobs/run_stage1_mass20of30_noleak_mainview_c32_8action_highmass2x_2gpu_36h.sh`, then `jobs/run_resume_mass20of30_noleak_8action_highmass2x_108592_step3146_same_output_2gpu_16h.sh` | `run_configs/mass20of30_collision_noleak_mainview_c32_oldrandom_8action_highmass2x_s1_108592.yaml`, `run_configs/massnl_highmass2x_resume_3146_same_output_108989.yaml` | `data/mass_collision_noleak_original20_mainview_bwm_full61_20260827/` (input: `data/mass_collision_linear_theory_distance_bwm_full61_20260717/`) | `de7bf1a`, `d895796` |
| sim_light_switch | 107549 | `jobs/run_stage1_lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_2gpu_high_24h.sh` | `run_configs/lightswitch_physicalpress33jitter11to22_maincam_group20_c32_3wave1400_actions8_high2gpu_107549.yaml` | `data/lightswitch_randominitial_absolute_eef_physicalpress33jitter11to22_maincam_group20_20260827/` | `de7bf1a` |
| sim_mass_balance | 118346 | `jobs/run_train_mass_balance_workspace_random_30ratio_train20_ours_2gpu_high_24h.sh` | `run_configs/mass_balance_random30_ours_118346.yaml` | `data/mass_balance_workspace_random_30ratio_train20_mainview_stride2_41f_20260902/` (prep args in its `manifest_summary.json`) | `f208c60` |
| sim_mass_friction | 90971 -> 91267 (step 3837) -> step 7172 | `jobs/run_stage1_mass_friction100_c32_random_4h200_4env6action_add12_newlr009_24h.sh`, `jobs/run_stage1_mass_friction100_c32_random_resume90971_latest_pair_4h200_24h.sh` | `run_configs/mass_friction100_c32_oldrandom_4h200_pergpu4e6a_add12_newlr009_90971.yaml`, `run_configs/mass_friction100_c32_oldrandom_4h200_pergpu4e6a_add12_newlr009_resume90971_latestpair_91267.yaml` | `scripts/prepare_mass_friction_joint_bwm_dataset.py` (defaults) | `1f2f2e0` |
| sim_multi_background | 103424 -> 104188 (from step 4000) | `jobs/run_train_push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_original1000_tailc200m200_alllr003_newlr009_4gpu_high.sh`, then `jobs/run_continue_push_box_matchedphysics5bg30fric_alllr003_roi10x_from103424_step4000_4gpu_high.sh` | `run_configs/pb5-r10-c3_103424_r0.yaml`, `run_configs/pb5-r10-c40_104188_r0.yaml` | `scripts/prepare_push_box_various_env3x40_bwm_dataset.py` then `scripts/prepare_push_box_5bg30fric_shared_friction_bwm_dataset.py` | `f7ffe73`, `70bce65` |
| real_door | 115191 -> 117981 -> 118301 | `scripts/run_real97_pair.sh`, `scripts/run_real97_dual_modelonly_resume_2gpu.sh`, `scripts/run_real97_dual_joint_resume_2gpu.sh` | committed configs (byte-identical to `submitted_config.yaml`) | `scripts/prepare_real97_target_training.py` then `scripts/prepare_real97_dual_latent.py` | `ecde895` |
| real_ball | 115192 -> 117982 -> 118302 | same as real_door | same | same | `ecde895` |
| real_stick | 117977 | `scripts/run_real916_stick_2gpu.sh` | committed config | built by the launcher (`scripts/prepare_real916_stick.py`) | `ecde895` |
| real_soft | 115612 (prepare) -> 115613 | `scripts/run_real97_soft_static_balanced9_dual_2gpu.sh` | committed config | built by the launcher (`scripts/prepare_real97_soft_static_balanced9_dual.py`) | `ecde895` |
| rebuttal_friction_main120 | 20261108 run, step 12000 | `jobs/run_train_friction80_fixed_actions_mainview_2gpu_high.sbatch` | `configs/train/train_friction80_fixed_actions_mainview_c32_2gpu_6env8action_active35.yaml` | launcher `prepare` mode; snapshot in `rebuttal_friction_main120/` | exact script copy in `rebuttal_friction_main120/` |
| rebuttal_mass_friction_canonical | 144073, step 9700 | `rebuttal_mass_friction_canonical_144073/train.sbatch` | `rebuttal_mass_friction_canonical_144073/train_mainview.yaml` | `rebuttal_mass_friction_canonical_144073/prepare_data.py`; snapshot in `dataset/` | HEAD trainer (`train_cached.py` imports it) |

Real-robot datasets on ModelScope are the converted LeRobot copies used for
training; the pre-conversion raw recordings are on a separate workstation.

## T2-z paper (arXiv 2610.22364v2) experiment index

Where each experiment in the paper lives. `R` stands for
`results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1`.
All `results/` content is also archived on ModelScope `huagailuowen/T2-z-ckpt/results/`.
Simulation datasets and their collectors are listed in the TTT4dynamics README
("Released Simulation Datasets").

| Paper item | Results in this repo | Training / evaluation configs |
| --- | --- | --- |
| Table 1, sim main results (7 tasks) | `results/sim_all_methods_main_table_v1/`; per-task roots in `docs/FORMAL_PAPER_DATA_SOURCES.md` section 4.2 | Ours: the table above. Baselines: `configs/train/*standard_pooled_wm*`, `configs/evaluation/` (listed per task in `docs/FORMAL_PAPER_DATA_SOURCES.md`) |
| Table 2, real main results (4 tasks) | `results/real97_all_methods_main_table_v1/` | `configs/evaluation/real97_{door,ball,stick,soft}_ours_simlr_mean_20260918_v1.json` and the baseline configs in `docs/FORMAL_PAPER_DATA_SOURCES.md` section 2 |
| Table 3, latent and training ablations (Friction) | `R/metrics/formal_ablation_without_c4_v1/` and `R/methods/{joint_model_latent_training_curriculum700, ours_direct_environment_token, latent_c32_jitter005_89030, iterative_c32_100_100, iterative_c32_400_400}` | `configs/train/train_push_box_event80_joint_model_c_curriculum700_c32_active35_2gpu_24h.yaml`, `..._iterative_direct_token3072_2gpu_24h.yaml`, `..._iterative_c32_100_100_2gpu_24h.yaml`, `..._iterative_c32_400_400_2gpu_24h.yaml`; random init: `reproduce/run_configs/curc32jit5twonew_89030.yaml` |
| Table 11 / Figure 5(c,d), number of test-time trajectories K | `results/support_number_analysis/` (README there lists every K variant) | inputs recorded in each variant's `config.json` / `input_manifest/` |
| Table 12, latent dimension (Friction) | `R/methods/ours_context_dim_{8,16,64,128}_common_actions/` (32 = `R/methods/ours/`) | `configs/train/train_push_box_event80_iterative_c{8,16,64,128}_common_actions_2gpu_24h.yaml`; launcher `jobs/run_train_event80_active35_representation_iterative_2gpu_high_24h.sh` (`docs/event80_latent_dimension_ablation_training.md`) |
| Figure 5(a,b), test-time LR schedule and step count | `R/metrics/inner_schedule_ablation_v1/event80_inner_schedule_ablation_table.csv` | `configs/evaluation/event80_inner_schedule_ablation.yaml`, `configs/evaluation/inference/event80/ours_step7272_inner_schedule_ablation.yaml` |
| Figures 1, 4 and 9, latent PCA | `results/sim_all_methods_main_table_v1/ours_formal_train_test_latents_pca*`, `results/real97_all_methods_main_table_v1/latest_third_latent_pca_20260919_v1/` | `results/real97_all_methods_main_table_v1/plot_latest_third_latent_pca_20260919.py` |
| Figures 10 and 11, training and inference efficiency | `results/efficiency_analysis/` | `results/efficiency_analysis/README.md` |
| Figures 6 and 12-22, qualitative | `results/sim_qualititive/`, `results/real_qualititive/` | `build_sim_qualitative.py`, `build_real_qualitative.py` in those folders |

Ablation checkpoints (Table 3 and Table 12) and baseline checkpoints are not
released; only the 13 T2-z checkpoints above are on ModelScope.
