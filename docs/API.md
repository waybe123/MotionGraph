# MotionGraph Python API Reference

## High-Level Inference & Localization

### `ActionRecognizer`
- `ActionRecognizer.from_checkpoint(checkpoint_path, device="auto")`: Load a `.safetensors` checkpoint and its JSON config sidecar.
- `ActionRecognizer.from_pretrained(backbone="r3d_18", device="auto")`: Load an optional Torchvision Kinetics-400 pretrained model (`r3d_18`, `mc3_18`, `r2plus1d_18`).
- `predict(video_path, start_time=0.0, end_time=None) -> ActionPrediction`
- `predict_batch(video_paths, batch_size=8) -> list[ActionPrediction]`

### `TemporalLocalizer`
- `TemporalLocalizer(recognizer, clip_duration=2.0, overlap=0.5, confidence_threshold=0.45, min_duration=0.5, merge_gap=0.35, smoothing_window=3, nms_iou_threshold=0.45)`
- `predict(video_path) -> list[TemporalSegment]`
- `localize(video_path) -> LocalizationResult`

## Video Processing Engine

- `VideoReader(max_frames_in_memory=512, prefer_backend="av")`: `inspect()`, `iter_frames()`, `read_range()`, `iter_streaming_windows()`
- `ClipSampler(clip_length=16, image_size=112, sampling_mode="uniform", pad_mode="repeat_last")`

## Spatiotemporal Features

- `extract_heuristic_motion_bundle(frames, timestamps, include_optical_flow=True) -> FeatureBundle`
- `SpatiotemporalFeatureExtractor(feature_dim=128, use_pretrained_backbone=None, device="cpu")`
- `FeatureCache(cache_dir=".motiongraph_cache/features")`

## Models, Training & Evaluation

- `build_model(arch, num_classes, ...)`: `frame_only`, `cnn_lstm`, `cnn_3d`, `temporal_transformer`, `pretrained_video`
- `Trainer(TrainingConfig(...)).fit(train_records, val_records, output_dir)`
- `compute_recognition_metrics(y_true, prob_matrix, class_names) -> RecognitionEvalMetrics`
- `compute_localization_metrics(predictions_by_video, ground_truths_by_video) -> LocalizationEvalMetrics`
- `benchmark_model_inference(model, device="cpu")` & `benchmark_streaming_localization(recognizer, video_path)`
