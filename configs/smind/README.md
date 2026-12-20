# S-Mind adaptation on COMFORT# Grouped3

Run `notebooks/COMFORTSharp_SMind_A100_Colab.ipynb`. Start with 4B, smoke, and E1. This is an adaptation of the released S-Mind model, not an end-to-end reproduction of its original multi-view training.

## Experiment interpretation

| Experiment | Starting checkpoint | Supervision |
|---|---|---|
| E1_bev | fusion | CE + geometry + latent view transformation; BEV wording |
| E2_ego | fusion | Same losses and transformation as E1; first-person wording |
| E3_no_lview | fusion | CE + geometry; view loss disabled |
| B2_text_only | fusion | CE only; spatial tokens excluded |
| E4_continual_sft | released SFT | Same loss types as E1, but a different initial checkpoint and schedule |

S-Mind's view target is a coordinate transformation of the detached predicted initial 3D belief. It is not a rendered image or an independently supervised BEV/egocentric layout. E1 versus E2 measures narration style, not two different geometric supervision methods. For actual BEV or first-person image supervision, a new target and loss are needed.

Exact/coarse8 priors use oracle reference positions/headings; they cannot be compared as RGB-only scores. Always report the no-prior evaluation independently; for transfer, use no prior or priors predicted from images, not benchmark GT. The 3DSRBench-style train templates are synthetic and use only COMFORT# scenes. The optional transfer evaluation uses the pinned circular TSV for orientation_on_the_left (698 rows), orientation_in_front_of (688), and multi_object_facing (692); report circular accuracy as well as row accuracy.

## Run order

1. Mount Drive; point to the Grouped3 release and the exact normalized asset archive used for rendering. The notebook validates mesh hashes and dataset provenance. The meshes are not checked into GitHub.
2. Use 4B smoke (24 train rows, 12 val scenes, 12 test scenes). Check token grid, finite geometry/view/CE losses, checkpoint restore, and answer extraction on the resulting GPU run.
3. Run a 2k pilot, then full24k only after verifying stability, memory and held-out performance. At 64 examples per effective batch and two epochs, full24k is 750 optimizer updates. Actual wall time and A100 capacity, especially for 9B, are unmeasured.
4. Compare E1, E3, and B2 using matched data/priors; add E2 for a wording control and E4 as a separate regime. Enable the released-SFT baseline for a stronger comparison. Run no-prior transfer and separately report any inferred-prior variant.

The raycaster uses the scene's recorded camera, mesh transforms, and idealized floor to approximate the S-Mind token-point geometry; it is not the original Blender depth buffer. Validate projected points/depth against renders before making strong geometry claims. Local tests cover label and flip parity, pack/export, one-view readout, upstream loss/gradient parity, circular decoding/scoring, and filesystem checkpoint discovery/backup. They do not establish successful GPU training, model accuracy, or exact rendering parity.

The notebook pins upstream S-Mind revision `fc33f5bc78096c7ac6cddbc8c7d4817b73acaf6f`. Test locally with `python -m unittest discover -s tests -p test_smind_pipeline.py -v`; set `SMIND_REPO` to a local clone of the pinned upstream source for the upstream-specific tests. Keep distinct run directories for configuration changes. Drive checkpoint backups save adapter + optimizer/scheduler state rather than a full merged model; re-merge after a runtime reset. Only two complete rolling checkpoint steps are retained, plus the best/final adapters. Do not run two sessions concurrently against the same directory.

Sources: [S-Mind](https://arxiv.org/abs/2611.28649), [3DSRBench](https://huggingface.co/datasets/ccvl/3DSRBench).
