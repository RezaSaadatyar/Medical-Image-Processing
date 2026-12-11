# Final source audit for projects 02–12

Use the 19-point refactoring prompt as the acceptance standard. This index links the active notebook entry points and records where epoch continuation applies. Figures, metrics and checkpoint behavior require the author’s validation.

## Shared controls

- [Training configuration](python_modules/core/training_config.py) defines checkpoint locations, Validation monitors, preview selection and optimizer options.
- [EpochSession](python_modules/core/epoch_session.py) and [Trainer](python_modules/core/trainer.py) handle latest checkpoints and independent validation-selected weights. A compatible older session can resume at the next epoch. When the older payload lacks optimizer step history, logs identify steps tracked since the older checkpoint.
- [History plots](python_modules/core/history.py) accept epoch records. Keep validation selection and final evaluation in the notebook’s declared split.
- `checkpoint_dir` is a write directory. `resume_from` is an explicit trusted checkpoint file and requires `resume_training=True`. Leave them unset for the existing per-experiment locations. Use the engine’s native recovery flow for YOLO and nnU-Net.
- A checkpoint can become incompatible when an adapter changes its scientific settings or fingerprints its source. Use the checkpoint with its original code revision or begin a fresh run for the revised experiment.
- The historical TensorFlow/Keras notebooks are maintained in [their archive](medical_image_segmentation/tensorflow_keras/README.md).

## Notebook index

### MIP02 · Medical Image Classification

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 classification foundations and classical ml](medical_image_classification/code/notebooks/01_classification_foundations_and_classical_ml.ipynb) | Not applicable |
| [02 convolutional neural networks](medical_image_classification/code/notebooks/02_convolutional_neural_networks.ipynb) | CNN and weighted CNN |
| [03 advanced cnn and transfer learning](medical_image_classification/code/notebooks/03_advanced_cnn_and_transfer_learning.ipynb) | transfer CNNs |
| [04 vision transformers and hybrid classification](medical_image_classification/code/notebooks/04_vision_transformers_and_hybrid_classification.ipynb) | ViT heads and CNN hybrid |
| [05 advanced classification and comparative evaluation](medical_image_classification/code/notebooks/05_advanced_classification_and_comparative_evaluation.ipynb) | Not applicable |

### MIP03 · Medical Image Segmentation

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 segmentation foundations and classical methods](medical_image_segmentation/pytorch/code/notebooks/01_segmentation_foundations_and_classical_methods.ipynb) | Not applicable |
| [02 encoder decoder and unet foundations](medical_image_segmentation/pytorch/code/notebooks/02_encoder_decoder_and_unet_foundations.ipynb) | 2D U-Net |
| [03 advanced cnn residual and attention segmentation](medical_image_segmentation/pytorch/code/notebooks/03_advanced_cnn_residual_and_attention_segmentation.ipynb) | residual and attention segmentation |
| [04 two dimensional 25d and 3d segmentation](medical_image_segmentation/pytorch/code/notebooks/04_two_dimensional_25d_and_3d_segmentation.ipynb) | 2.5D, 3D, and optional nnU-Net |
| [05 transformer and hybrid segmentation](medical_image_segmentation/pytorch/code/notebooks/05_transformer_and_hybrid_segmentation.ipynb) | transformer and hybrid segmentation |
| [06 instance weakly supervised and label efficient segmentation](medical_image_segmentation/pytorch/code/notebooks/06_instance_weakly_supervised_and_label_efficient_segmentation.ipynb) | radial and weak supervision |
| [07 advanced losses reliability and comparative evaluation](medical_image_segmentation/pytorch/code/notebooks/07_advanced_losses_reliability_and_comparative_evaluation.ipynb) | split-scoped comparative and lung models |

### MIP04 · Medical Object Detection

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 detection foundations and classical localisation](medical_object_detection/code/notebooks/01_detection_foundations_and_classical_localisation.ipynb) | Not applicable |
| [02 two stage and region based detection](medical_object_detection/code/notebooks/02_two_stage_and_region_based_detection.ipynb) | two-stage detection |
| [03 one stage and transformer detection](medical_object_detection/code/notebooks/03_one_stage_and_transformer_detection.ipynb) | one-stage detection with native YOLO and DETR adapters |
| [04 landmarks keypoints and volumetric detection](medical_object_detection/code/notebooks/04_landmarks_keypoints_and_volumetric_detection.ipynb) | spatial landmarks |
| [05 small object robustness and comparative evaluation](medical_object_detection/code/notebooks/05_small_object_robustness_and_comparative_evaluation.ipynb) | controlled spatial comparisons |

### MIP05 · Medical Image Registration

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 three dimensional geometry spatial transforms and resampling](medical_image_registration/code/notebooks/01_three_dimensional_geometry_spatial_transforms_and_resampling.ipynb) | Not applicable |
| [02 rigid and affine medical image registration](medical_image_registration/code/notebooks/02_rigid_and_affine_medical_image_registration.ipynb) | Not applicable |
| [03 deformable multimodal and multiscale registration](medical_image_registration/code/notebooks/03_deformable_multimodal_and_multiscale_registration.ipynb) | Not applicable |
| [04 learning based registration and diffeomorphic models](medical_image_registration/code/notebooks/04_learning_based_registration_and_diffeomorphic_models.ipynb) | dense and diffeomorphic registration |
| [05 volumetric anatomy surface reconstruction and spatial atlases](medical_image_registration/code/notebooks/05_volumetric_anatomy_surface_reconstruction_and_spatial_atlases.ipynb) | Not applicable |
| [06 registration and volumetric analysis evaluation](medical_image_registration/code/notebooks/06_registration_and_volumetric_analysis_evaluation.ipynb) | Not applicable |

### MIP06 · Temporal And Longitudinal Medical Imaging

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 dynamic medical images temporal sampling and motion foundations](temporal_and_longitudinal_medical_imaging/code/notebooks/01_dynamic_medical_images_temporal_sampling_and_motion_foundations.ipynb) | Not applicable |
| [02 optical flow motion estimation and temporal tracking](temporal_and_longitudinal_medical_imaging/code/notebooks/02_optical_flow_motion_estimation_and_temporal_tracking.ipynb) | learned motion comparison |
| [03 recurrent and transformer based medical video models](temporal_and_longitudinal_medical_imaging/code/notebooks/03_recurrent_and_transformer_based_medical_video_models.ipynb) | sequence models |
| [04 cardiac cine mri dynamic ultrasound and four dimensional analysis](temporal_and_longitudinal_medical_imaging/code/notebooks/04_cardiac_cine_mri_dynamic_ultrasound_and_four_dimensional_analysis.ipynb) | optional cardiac EF regression |
| [05 functional neuroimaging and dynamic brain connectivity](temporal_and_longitudinal_medical_imaging/code/notebooks/05_functional_neuroimaging_and_dynamic_brain_connectivity.ipynb) | Not applicable |
| [06 longitudinal medical image analysis and change detection](temporal_and_longitudinal_medical_imaging/code/notebooks/06_longitudinal_medical_image_analysis_and_change_detection.ipynb) | longitudinal change |
| [07 gaze guided video understanding and temporal reliability](temporal_and_longitudinal_medical_imaging/code/notebooks/07_gaze_guided_video_understanding_and_temporal_reliability.ipynb) | phase, tools, and gaze |

### MIP07 · Computational Imaging Reconstruction

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 forward models inverse problems](computational_imaging_reconstruction/code/notebooks/01_forward_models_inverse_problems.ipynb) | Not applicable |
| [02 classical iterative mri reconstruction](computational_imaging_reconstruction/code/notebooks/02_classical_iterative_mri_reconstruction.ipynb) | Not applicable |
| [03 ct spectral ct pet reconstruction](computational_imaging_reconstruction/code/notebooks/03_ct_spectral_ct_pet_reconstruction.ipynb) | Not applicable |
| [04 image restoration super resolution](computational_imaging_reconstruction/code/notebooks/04_image_restoration_super_resolution.ipynb) | restoration |
| [05 learned unrolled deq reconstruction](computational_imaging_reconstruction/code/notebooks/05_learned_unrolled_deq_reconstruction.ipynb) | learned reconstruction and equilibrium |
| [06 vae gan diffusion flow matching](computational_imaging_reconstruction/code/notebooks/06_vae_gan_diffusion_flow_matching.ipynb) | generative imaging including GAN |
| [07 3d 4d generative reconstruction](computational_imaging_reconstruction/code/notebooks/07_3d_4d_generative_reconstruction.ipynb) | volume completion |
| [08 adaptive acquisition reconstruction reliability](computational_imaging_reconstruction/code/notebooks/08_adaptive_acquisition_reconstruction_reliability.ipynb) | Not applicable |

### MIP08 · Quantitative Medical Imaging

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 quantitative features radiomics](quantitative_medical_imaging/code/notebooks/01_quantitative_features_radiomics.ipynb) | Not applicable |
| [02 quantitative mri fingerprinting](quantitative_medical_imaging/code/notebooks/02_quantitative_mri_fingerprinting.ipynb) | learned qMRI inverse |
| [03 diffusion mri tractography connectomics](quantitative_medical_imaging/code/notebooks/03_diffusion_mri_tractography_connectomics.ipynb) | Not applicable |
| [04 pet kinetics multitracer](quantitative_medical_imaging/code/notebooks/04_pet_kinetics_multitracer.ipynb) | Not applicable |
| [05 perfusion haemodynamics reactivity](quantitative_medical_imaging/code/notebooks/05_perfusion_haemodynamics_reactivity.ipynb) | Not applicable |
| [06 retinal microvascular spectral quantification](quantitative_medical_imaging/code/notebooks/06_retinal_microvascular_spectral_quantification.ipynb) | Not applicable |
| [07 normative anatomy biomarker reliability](quantitative_medical_imaging/code/notebooks/07_normative_anatomy_biomarker_reliability.ipynb) | Not applicable |

### MIP09 · Biophysical Scientific Modelling

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 mathematical modelling differential equations](biophysical_scientific_modelling/code/notebooks/01_mathematical_modelling_differential_equations.ipynb) | Not applicable |
| [02 statistical shape models meshes](biophysical_scientific_modelling/code/notebooks/02_statistical_shape_models_meshes.ipynb) | Not applicable |
| [03 finite element biomechanics](biophysical_scientific_modelling/code/notebooks/03_finite_element_biomechanics.ipynb) | Not applicable |
| [04 computational fluid dynamics](biophysical_scientific_modelling/code/notebooks/04_computational_fluid_dynamics.ipynb) | Not applicable |
| [05 pinn neural operators surrogates](biophysical_scientific_modelling/code/notebooks/05_pinn_neural_operators_surrogates.ipynb) | neural operator and PINN surrogates |
| [06 radiotherapy inverse calibration validation](biophysical_scientific_modelling/code/notebooks/06_radiotherapy_inverse_calibration_validation.ipynb) | Not applicable |

### MIP10 · Computational Pathology

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 microscopy histopathology wsi foundations](computational_pathology/code/notebooks/01_microscopy_histopathology_wsi_foundations.ipynb) | Not applicable |
| [02 tissue tiling stain normalisation qc](computational_pathology/code/notebooks/02_tissue_tiling_stain_normalisation_qc.ipynb) | Not applicable |
| [03 cell nucleus detection segmentation phenotyping](computational_pathology/code/notebooks/03_cell_nucleus_detection_segmentation_phenotyping.ipynb) | instance segmentation |
| [04 patch classification multiple instance learning](computational_pathology/code/notebooks/04_patch_classification_multiple_instance_learning.ipynb) | patch and MIL models |
| [05 spatial cell graphs tissue niches multiscale tokenisation](computational_pathology/code/notebooks/05_spatial_cell_graphs_tissue_niches_multiscale_tokenisation.ipynb) | graph learning |
| [06 spectral chemical volumetric bioimaging](computational_pathology/code/notebooks/06_spectral_chemical_volumetric_bioimaging.ipynb) | Not applicable |
| [07 tissue foundation representations generalisation feature export](computational_pathology/code/notebooks/07_tissue_foundation_representations_generalisation_feature_export.ipynb) | foundation representation and MIL models |

### MIP11 · Medical Vision Foundation Models

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 visual representation learning self supervised foundations](medical_vision_foundation_models/code/notebooks/01_visual_representation_learning_self_supervised_foundations.ipynb) | representation learning |
| [02 vision transformers masked image modelling](medical_vision_foundation_models/code/notebooks/02_vision_transformers_masked_image_modelling.ipynb) | masked image modelling |
| [03 contrastive distillation visual representation learning](medical_vision_foundation_models/code/notebooks/03_contrastive_distillation_visual_representation_learning.ipynb) | contrastive learning |
| [04 medical foundation models parameter efficient adaptation](medical_vision_foundation_models/code/notebooks/04_medical_foundation_models_parameter_efficient_adaptation.ipynb) | efficient adaptation |
| [05 promptable segmentation 2d 3d foundation models](medical_vision_foundation_models/code/notebooks/05_promptable_segmentation_2d_3d_foundation_models.ipynb) | promptable segmentation |
| [06 few shot transferability foundation model benchmarking](medical_vision_foundation_models/code/notebooks/06_few_shot_transferability_foundation_model_benchmarking.ipynb) | Not applicable |

### MIP12 · Trustworthy Medical Imaging Ai

| Notebook | Epoch-based training in this notebook |
|---|---|
| [01 scientific evaluation and medical imaging metrics](trustworthy_medical_imaging_ai/code/notebooks/01_scientific_evaluation_and_medical_imaging_metrics.ipynb) | Not applicable |
| [02 model calibration and selective prediction](trustworthy_medical_imaging_ai/code/notebooks/02_model_calibration_and_selective_prediction.ipynb) | Not applicable |
| [03 bayesian uncertainty ensembles and conformal prediction](trustworthy_medical_imaging_ai/code/notebooks/03_bayesian_uncertainty_ensembles_and_conformal_prediction.ipynb) | ensembles |
| [04 domain generalisation shift and silent failure detection](trustworthy_medical_imaging_ai/code/notebooks/04_domain_generalisation_shift_and_silent_failure_detection.ipynb) | ERM, DRO, and IRM |
| [05 explainability counterfactuals and causal image understanding](trustworthy_medical_imaging_ai/code/notebooks/05_explainability_counterfactuals_and_causal_image_understanding.ipynb) | trained prediction and shuffled-label control |
| [06 imaging fidelity robustness and integrated evaluation](trustworthy_medical_imaging_ai/code/notebooks/06_imaging_fidelity_robustness_and_integrated_evaluation.ipynb) | Not applicable |

