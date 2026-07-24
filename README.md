# Visual-Semantic-Constrained Open-ended Pronunciation Diagnosis

This repo is the implementation of the paper accepted by *INTERSPEECH 2024*:  
MultiPA: A Multi-task Speech Pronunciation Assessment Model for Open
Response Scenarios 

This fork reformulates the multimodal extension as **visual-semantic-constrained
open-ended pronunciation diagnosis**, rather than "MultiPA + an image feature".
The model separates intended lexical content from recognized acoustic content
and jointly models image-target, audio-target, and audio-visual consistency. An
uncertainty-aware evidence gate dynamically combines acoustic, visual, ASR, and
phonetic-alignment evidence, suppressing unreliable visual context and producing
word- and phoneme-level diagnostic feedback.

中文核心贡献：

1. 提出视觉语义约束的开放式发音诊断任务。
2. 在统一 CLIP 语义空间显式建模 image-target、audio-target、audio-visual 三元一致性。
3. 基于四路置信度动态融合声学、视觉、ASR 和音素对齐证据。
4. 将 intended target 与 acoustic competitor 分离，通过语义候选对比定位具体混淆词。
5. 输出词级 MDD、音素级错误和不确定性，而不只是增加图片特征的评分模型。

[PaperLink](https://www.isca-archive.org/interspeech_2024/chen24c_interspeech.pdf)

 <img src="https://github.com/yuwchen/MultiPA/blob/main/plot/multiPA.png" alt="main"  width=100% height=100% />


 - [Requirement](#Requirement)
 - [Train and evalaute on speechocean762 dataset](#Train-and-evalaute-on-speechocean762-dataset)
 - [Test on your data](#Test-on-your-data)
 - [References](#References)
 - [MultiPA data](#MultiPA-data)
 - [Citation](#Citation)


## Requirement

```
conda create -n MultiPA python=3.9
conda activate MultiPA
pip install fairseq
pip install soundfile
pip install -U openai-whisper
pip install transformers
pip install num2words
pip install pyctcdecode
pip install https://github.com/kpu/kenlm/archive/master.zip
pip install spacy==2.3.0
pip install levenshtein
pip install nltk
pip install praatio
pip install g2pM
pip install librosa
pip install g2p-en
pip install pandas
```
Note: spacy needs to be 2.x version


#### Download pre-trained model
(1) Download [HuBERT Base (~95M params)](https://github.com/facebookresearch/fairseq/blob/main/examples/hubert/README.md), and put the hubert_base_ls960.pt in fairseq_hubert dir.   
(2) Download [roberta.base model](https://github.com/facebookresearch/fairseq/blob/main/examples/roberta/README.md), and put the model.pt and dict.txt in fairseq_roberta dir.

## Train and evalaute on speechocean762 dataset

### Step 1. Data Preparation 
(1) Download the speechocean762 dataset: [Link](https://www.openslr.org/101).   
(2) Put the resource, test, train, and WAVE in the speechocean762 dir.    
  -   i.e., merge the speechocean762 dir in this repo and the download speechocean762 dir. 
    
(3) Convert .WAV file to .wav file using:
```
cd speechocean762
python convert_wavfile.py
```
(4) Generate the training and testing list using:
```
cd speechocean762
python create_training_and_testing_list.py
```
(5) Obtain the whisper ASR result. 
```
python whisper_asr_all.py
```
(6) Generate training features
```
python get_training_features.py
```

### Step 2. Model training
```
python model_assessment.py --outdir model_assessment
```
Note: usually, the validation loss will stop decreasing after 2 epochs.

### Step 3. Inference
Get the assessment results in a closed response scenario (using ground-truth transcript)
```
python test_closed.py --ckptdir model_assessment
```
The results will be saved in the "model_assessment_speechocean762_test_gtb.txt" with the format:  
{wavname}; A:{uttr-accuracy}; F:{uttr-fluency}; P:{uttr-prosodic}; T:{uttr-total}; Valid:{whether_output_is_valid}; ASR_s:{groud-truth-sentence}; ASR_w:{asr-results}; w_a:{word-accuracy}; w_s:{word-stress}; w_t:{w-total}; alignment:{forced-alignment-result}


Get the assessment results in an open response scenario (using the result of ASRt as a ground-truth transcript)
```
python test_open.py --ckptdir model_assessment
```
The results will be saved in the "model_assessment_speechocean762_test_mb.txt" 


### Step 4. Evaluation
-----
### Closed response scenario

Use "evaluation_speechocean_closed.py". Change the input path of the "get_prediction" function to the path of generated txt file in the Step 3.

Note:  
- Since the whisper might give different recognition results for the same utterance, the performance scores will be slightly different for different runs.
- For utterances that the MultiPA fails to process, the lowest scores in the training data are used. (i.e., accuracy = 1, fluency = 0, prosodic = 0, total = 0, completeness = 0, word_accuracy = 0, word_stress= 5, and word_total = 1.)
- The scores higher than 10 will be clipped to 10. 
- The scores in the paper are the average of five models training with different random seeds.   

Closed response performance (PCC):
| sen-accuracy  | sen-fluency  | sen-prosody   | sen-total   | word-accuracy | word-stress | word-total |
|---------------|--------------|---------------|-------------|---------------|-------------|------------|
| ~0.73         | ~0.79        | ~0.78         | ~0.76       |~0.52           |~0.19       | ~0.53    | 

### Completeness assessment metric
According to results of the previous studies, the completeness score is difficult to learn using a neural network. Therefore, we propose a forced-alignment-based method to assess completeness instead of training the completeness score with the main structure. The completeness score is defined as whether an L2 learner completes all words in the target sentence without any omissions. The idea is that if the L2 learner misses a word during pronunciation, the forced-alignment model will encounter difficulty in aligning that word to the speech signal, resulting in a shorter duration for the missed word compared to the properly pronounced words. Then, a predefined duration threshold selected based on empirical experiments can classify words into complete and incomplete words. Finally, the completeness score is calculated by identifying the ratio of complete words to the total number of words in the transcript. 

We analyze the word duration distribution from the forced alignment model. In this experiment, complete words are drawn from the speechocean762 dataset with full completeness scores, whereas incomplete words are simulated by randomly inserting an extra word into the original sentence. Complete words follow a nearly normal distribution, averaging around 0.38 seconds. In contrast, incomplete words exhibit a right-skewed pattern, with mean approximately at 0.075 seconds. Next, we assess various duration thresholds' effectiveness in distinguishing complete from incomplete words. Our findings reveal a threshold of roughly 0.07 seconds yielding the highest F1 score, approximately 85\%, indicating that the forced-alignment model can effectively detect missing words in a target sentence. 


-----
### Open response scenario

Use "evaluation_speechocean_open.py".   
(1) Calculate and save the alignment information of the ground-truth transcript using get_gt_alignment.py. Change the path to dir in line 163.   
(2) Change the input path of the "get_prediction" function to the path of the generated txt file in Step 3.   
Note:  
- The evaluation of the word-level assessment result is different from the closed response scenario because there is a potential mismatch between the ground-truth label and the predicted scores. (the ground-truth labels are aligned with the ground-truth words, whereas the predicted word-level scores are aligned with the ASR-recognized words.)
- Since the whisper might give different recognition results for the same utterance, the performance scores will be slightly different for different runs.

| sen-accuracy  | sen-fluency  | sen-prosody   | sen-total   | word-accuracy | word-stress | word-total |
|---------------|--------------|---------------|-------------|---------------|-------------|------------|
| ~0.70         | ~0.77         | ~0.76        | ~0.73       |~0.42          |~0.24        | ~0.44      |


  
## Test on your data

```
python api.py --inputdir /path/to/your/wav/dir --ckptdir model_assessment
```
Note: 
- This api works on open response. Please replace "sen_asr_s" with the target sentence if you want to test on closed response. 
- One limitation of MultiPA is its ability to assess long utterances. First, MultiPA might fail to process a long utterance due to the GPU out-off-memory issue. In addition, its  generalization capabilities might be limited because it was trained on utterances shorter than 20 seconds. Therefore, an additional audio segmentation step is recommended when using MultiPA on long utterances. In the api.py, we implement a simple segmentation method based on whisper's results. Specifically, if a wave file is longer than 15 seconds, the model will work on whisper segments and merge (average) the results instead of processing the entire wave file at once.   

### Visual-Semantic V2 Diagnosis

V2 keeps the original MultiPA 2550-dim fusion backbone and old checkpoint
compatibility. New evidence is added through a zero-initialized residual adapter:

```text
HuBERT word audio -> CLIP semantic audio projection
CLIP image/text -> image-target, audio-target, audio-visual consistency
acoustic / visual / ASR / alignment evidence -> confidence-aware gate
gated evidence -> residual delta -> original MultiPA fusion
```

The V2 modules are:

- `multimodal_consistency.py`: tri-modal consistency encoder, tri-modal InfoNCE,
  semantic candidate contrastive loss.
- `evidence_confidence.py`: acoustic uncertainty, visual pair confidence, ASR
  confidence, alignment confidence losses.
- `dynamic_evidence_gate.py`: uncertainty-aware four-way evidence gate.
- `target_provider.py`: replaceable intended transcript providers.
- `prepare_multimodal_semantic_features.py`: versioned CLIP semantic feature
  precomputation.

Precompute V2 semantic features:

```bash
python prepare_multimodal_semantic_features.py \
  --manifest /path/to/flickr8k_xfyun_manifest.jsonl \
  --clip-model /mnt/d/model_cache/clip-vit-base-patch32 \
  --output-dir ./feature_base/multimodal_semantic \
  --competitor-dir ./feature_base/competitors \
  --device cpu
```

Then train with V2 losses:

```bash
python model_assessment.py \
  --train-manifest /path/to/flickr8k_xfyun_manifest.jsonl \
  --semantic-feature-dir ./feature_base/multimodal_semantic \
  --contrastive-scoring semantic_cosine \
  --mdd-loss-weight 0.3 \
  --contrast-loss-weight 0.1 \
  --tri-loss-weight 0.1 \
  --confidence-loss-weight 0.1 \
  --gate-regularization-weight 0.01
```

Speechocean762 has no image, so visual mask is 0 and V2 visual confidence /
tri-modal losses are skipped. Flickr8k + iFlytek labels can supervise the full
four-evidence path when semantic features, ASR word probabilities, and alignment
targets are present. Old scalar-only `.pt` visual scores are still accepted as
`feature_version=1`; embeddings are not fabricated, and tri-modal/gate paths run
in compatibility mode.

### Target-aware multimodal smoke inference

`run_multimodal_multipa.py` uses a replaceable `IntendedTranscriptProvider`.
The default intended transcript provider is the A1 beam20 val-tuned post-rescore
pipeline: A1 generates 20 candidates, A1/A5 and CLIP rescore them, and reranking
uses fixed weights
`0.5*asr_mean_logprob + 0.01*clip_zscore + 1.0*mbr_score + 0.5*A1_logprob + 0.05*A5_logprob`.
A0/A2 and length score have zero weight and are not loaded as scoring models.
Audio-only Whisper remains the acoustic competitor. This ASR component is not a
permanent assessment-model dependency.

```bash
python run_multimodal_multipa.py \
  --audio-path /path/to/audio.wav \
  --image-path /path/to/image.jpg \
  --a1-pipeline-repo /disk5/cvlab/from252/custom-whisper-dev \
  --a1-pipeline-python /disk5/cvlab/from252/envs/custom-whisper-mm/bin/python \
  --a1-cuda-visible-devices 5 \
  --device cpu \
  --output-json Results/multimodal_result.json
```

Use `--target-provider multimodal_whisper` only to reproduce the older
temporary medium.en multimodal Whisper target generator. Use
`--target-provider text --target-text "..."` for CPU-only structural smoke tests
that should not invoke the external A1/A5 pipeline.

The original MultiPA checkpoint does not contain the new V2 semantic,
confidence, gate, MDD, or phone heads. It can be loaded with `strict=False` for
compatibility testing, but V2 outputs are marked untrained until an
`architecture_version=2` checkpoint is trained.

The public score output is limited to:

- utterance: `accuracy`, `completeness`, `fluency`, `prosodic`, `total`
- word: `word_total`
- phone: `phone_accuracy`
- extensions: `visual_word_score`, `word_mdd_prob`, `word_diagnostics`,
  `tri_consistency_scores`, `modality_confidences`, `gate_weights`,
  `target_acoustic_match`

`word_accuracy` remains an internal training signal for MDD and contrastive
loss, but is not returned as a public score. `word_stress` is no longer
returned. Completeness follows the original MultiPA forced-alignment duration
rule and is emitted on a 0-10 scale.

### Flickr8k iFlytek labels

Build a JSONL manifest directly from the raw iFlytek XML:

```bash
python prepare_flickr8k_xfyun.py \
  --score-root "D:\研究生\数据集\flickr_audio\_xfyun_ise_flickr8k" \
  --audio-root "D:\研究生\数据集\flickr_audio\flickr_audio\wavs" \
  --image-root "D:\研究生\数据集\Images"
```

Utterance scores and `word_total` use `score * 2`. Phone accuracy uses
`clip(2 + gwpp / 5, 0, 2)`. iFlytek and Charsiu phones are aligned by time
overlap, so compound symbols such as `DR` do not require a fragile symbol map.

Before V2 training, audit the fixed train/val/test split and any precomputed
features:

```bash
cd /DATA_2/guest/MultiPA_pic

TRAIN=/DATA_4/guest/custom-whisper/data/flickr8k/prepared/with_xfyun_ise/splits/by_image_id_seed42_val10_test10/train_manifest.jsonl
VAL=/DATA_4/guest/custom-whisper/data/flickr8k/prepared/with_xfyun_ise/splits/by_image_id_seed42_val10_test10/val_manifest.jsonl
TEST=/DATA_4/guest/custom-whisper/data/flickr8k/prepared/with_xfyun_ise/splits/by_image_id_seed42_val10_test10/test_manifest.jsonl

PYTHONNOUSERSITE=1 /DATA_4/guest/envs/custom-whisper-mm/bin/python \
  audit_flickr8k_v2_dataset.py \
  --manifest train=$TRAIN \
  --manifest val=$VAL \
  --manifest test=$TEST \
  --feature-root ./feature_base \
  --semantic-feature-dir ./feature_base/multimodal_semantic \
  --competitor-feature-dir ./feature_base/competitors \
  --output-json Results/flickr8k_xfyun_v2_audit.json
```

The audit checks sample counts, missing audio/images, score availability, word
and phone counts, word-accuracy distribution, MDD positive ratio, image-id
leakage across splits, per-image sample counts, feature coverage, semantic
feature version, CLIP embedding dimensions, ASR confidence masks, alignment
confidence masks, and ASR-competitor coverage. If ASR word probabilities are
not present, the report keeps that branch masked instead of fabricating labels.

After extracting normal MultiPA features, precompute CLIP scores for both
target and competitor words:

```bash
python prepare_visual_word_scores.py \
  --manifest /path/to/multipa_manifest.jsonl \
  --clip-model /mnt/d/model_cache/clip-vit-base-patch32 \
  --device cpu
```

For a machine whose GPU is occupied, run the multimodal entry point with local
caches only:

```bash
python run_multimodal_multipa.py ... --device cpu --offline
```

MDD training uses weak labels defined by `word_accuracy < threshold`. The V1
defaults and contrastive feature generation are:

```bash
python get_training_features.py \
  --max-competitors-per-word 3 \
  --num-dictionary-neighbors 2 \
  --max-phoneme-distance 2

python model_assessment.py \
  --mdd-threshold 8.0 \
  --mdd-loss-weight 0.3 \
  --contrast-good-threshold 8.0 \
  --contrast-bad-threshold 6.0 \
  --contrast-margin 0.1 \
  --contrastive-scoring semantic_cosine \
  --contrast-margin 1.0 \
  --contrast-loss-weight 0.1 \
  --competitor-feature-dir ./feature_base/competitors
```

The V1 hard-negative order is one aligned ASR word followed by up to two
CMUdict phonetic neighbors. For words with accuracy at least 8, the target is
trained to exceed every competitor by a margin of 1. For words with accuracy
at most 6, reverse contrast is applied only to a different ASR-aligned word.
Intermediate or ambiguous words receive no contrastive loss. Corrupted-target
training is disabled in V1.

Inference keeps the multimodal/image-supported word as the target. Competitors
are ranked only for diagnosis; they never replace the target, and the
contrastive sentence score is the mean of target-word scores only.

Pretrained model:   
Download pre-trained model: [Google Drive](https://drive.google.com/file/d/1Kpm3BeEh6Rh7JZ5tatyHMUMipuo0RYds/view?usp=sharing)  

## References
The Charsiu.py, models.py, processors.py, utils.py in this repo are revised from [Charsiu](https://github.com/lingjzhu/charsiu/tree/main). 
The major change includes:  
(1) return the output embedding (return the probability of all possible phones)    
(2) prevent merging the duration of multiple identical words.     
    (e.g., transcript: very very -> return (s1, e1, very), (s2, e2, very) instead of (s1, e2, very))   
    -> However, in some cases, the model will still return only one alignment result, leading to the mismatch between words in the input sentence and the alignedd words.  

## MultiPA data

Pilot dataset for real-world open response scenario speech assessment.  
[Download](https://drive.google.com/drive/folders/1T1_xTcwPF94WtUU4XVId7bGYPvAvwCSZ?usp=sharing)
Please submit a request to access. I will add your email to share list

### Acknowledge 
This data is collected by using [Label Studio](https://labelstud.io/) Academic Program. We thank Label studio to provide platform that allows researchers to collect data easily.

## Citation
Please cite our paper if you find this repository useful, Thanks!

@inproceedings{chen2024multipa,  
title = {{MultiPA}: A Multi-task Speech Pronunciation Assessment Model for Open Response Scenarios},  
author = {Chen, Yu-Wen and Yu, Zhou and Hirschberg, Julia},  
booktitle = {Proc. INTERSPEECH 2024}  
}
