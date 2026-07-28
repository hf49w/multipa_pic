cd /DATA_2/guest/MultiPA_pic
CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore::FutureWarning /DATA_4/guest/envs/custom-whisper-mm/bin/python scripts/eval_ablation_report.py \
  --experiment-root "/DATA_2/guest/MultiPA_pic/experiments/v2_full_flickr8k_xfyun_20260715_093929/ablations" \
  --val-manifest "/DATA_2/guest/MultiPA_pic/experiments/v2_full_flickr8k_xfyun_20260715_093929/manifests/val_manifest.jsonl" \
  --test-manifest "/DATA_2/guest/MultiPA_pic/experiments/v2_full_flickr8k_xfyun_20260715_093929/manifests/test_manifest.jsonl" \
  --datadir /DATA_2/guest/custom-whisper/data/flickr8k/audio \
  --feature-root "/DATA_2/guest/MultiPA_pic/experiments/v2_full_flickr8k_xfyun_20260715_093929/feature_base" \
  --semantic-feature-dir "/DATA_2/guest/MultiPA_pic/experiments/v2_full_flickr8k_xfyun_20260715_093929/feature_base/multimodal_semantic" \
  --competitor-feature-dir "/DATA_2/guest/MultiPA_pic/experiments/v2_full_flickr8k_xfyun_20260715_093929/feature_base/competitors" \
  --fairseq-base-model /DATA_2/guest/MultiPA_pic/fairseq_hubert/hubert_base_ls960.pt \
  --output-dir "/DATA_2/guest/MultiPA_pic/experiments/v2_full_flickr8k_xfyun_20260715_093929/eval_reports/unified_after_a4_continue_20260728_042650" \
  --device cuda \
  --batch-size 2 \
  --num-workers 2 \
  --splits val,test \
  --variants matched,shuffled,no_image
