import os
import argparse
import json
import fairseq
import random
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Any, Dict, NamedTuple, Optional, Union
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataloader import MyDataset, load_training_manifest


random.seed(1984)


class AssessmentOutputs(NamedTuple):
    utterance_accuracy: torch.Tensor
    utterance_fluency: torch.Tensor
    utterance_prosodic: torch.Tensor
    utterance_total: torch.Tensor
    word_total: torch.Tensor
    phone_accuracy: torch.Tensor
    word_accuracy_aux: torch.Tensor
    word_mdd_logit: torch.Tensor


def split_train_valid(items, valid_ratio: float = 0.1):
    if not items or not isinstance(items[0], dict):
        split_index = int(len(items) * (1.0 - valid_ratio))
        return items[:split_index], items[split_index:]

    groups: Dict[str, list] = {}
    for item in items:
        group_key = str(item.get("image_id") or item.get("key"))
        groups.setdefault(group_key, []).append(item)
    group_keys = list(groups)
    random.shuffle(group_keys)
    target_valid = max(1, round(len(items) * valid_ratio))
    train_items = []
    valid_items = []
    for group_key in group_keys:
        destination = valid_items if len(valid_items) < target_valid else train_items
        destination.extend(groups[group_key])
    return train_items, valid_items


def build_mdd_targets(word_accuracy: torch.Tensor, threshold: float) -> torch.Tensor:
    return (word_accuracy < threshold).to(dtype=word_accuracy.dtype)


def masked_mdd_loss(
    logits: torch.Tensor,
    word_accuracy: torch.Tensor,
    word_counts,
    threshold: float,
    pos_weight: Optional[float] = None,
) -> torch.Tensor:
    targets = build_mdd_targets(word_accuracy, threshold)
    max_words = logits.shape[1]
    counts = torch.as_tensor(word_counts, device=logits.device, dtype=torch.long)
    mask = torch.arange(max_words, device=logits.device).unsqueeze(0) < counts.unsqueeze(1)
    positive_weight = None
    if pos_weight is not None:
        positive_weight = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    losses = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=positive_weight,
    )
    return losses.masked_select(mask).mean()


def masked_regression_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    selected = mask.bool()
    if not selected.any():
        return predictions.sum() * 0.0
    return F.mse_loss(predictions.masked_select(selected), targets.masked_select(selected))


def contrastive_margin_loss(
    target_scores: torch.Tensor,
    competitor_scores: torch.Tensor,
    word_accuracy: torch.Tensor,
    owners: torch.Tensor,
    target_indices: torch.Tensor,
    is_asr: torch.Tensor,
    margin: float = 1.0,
    t_good: float = 8.0,
    t_bad: float = 6.0,
) -> torch.Tensor:
    if competitor_scores.numel() == 0:
        return target_scores.sum() * 0.0

    owner_scores = target_scores[owners, target_indices]
    labels = word_accuracy[owners, target_indices]
    good_mask = labels >= t_good
    reverse_mask = (labels <= t_bad) & is_asr.bool()

    losses = []
    if good_mask.any():
        losses.append(
            F.relu(
                margin
                - owner_scores[good_mask]
                + competitor_scores[good_mask]
            )
        )
    if reverse_mask.any():
        losses.append(
            F.relu(
                margin
                - competitor_scores[reverse_mask]
                + owner_scores[reverse_mask]
            )
        )
    if not losses:
        return target_scores.sum() * 0.0
    return torch.cat(losses).mean()


def load_assessment_checkpoint(
    model: nn.Module,
    checkpoint: Union[str, Dict[str, torch.Tensor]],
    map_location: Any = "cpu",
) -> Dict[str, Any]:
    checkpoint_path = checkpoint if isinstance(checkpoint, str) else None
    state_dict = torch.load(checkpoint, map_location=map_location) if isinstance(checkpoint, str) else checkpoint
    training_config = {}
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        training_config = state_dict.get("training_config", {})
        state_dict = state_dict["model_state_dict"]
    elif checkpoint_path:
        metadata_path = checkpoint_path + '.meta.json'
        if os.path.isfile(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as metadata_file:
                training_config = json.load(metadata_file)
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing_keys = list(incompatible.missing_keys)
    return {
        "missing_keys": missing_keys,
        "unexpected_keys": list(incompatible.unexpected_keys),
        "visual_branch_trained": not any(
            key.startswith("visual_word_projection.") for key in missing_keys
        ),
        "mdd_head_trained": not any(key.startswith("word_mdd.") for key in missing_keys),
        "phone_head_trained": not any(
            key.startswith("phone_accuracy.") for key in missing_keys
        ),
        "contrastive_trained": bool(training_config.get("use_contrastive", False)),
        "transformer_batch_first_trained": bool(
            training_config.get("transformer_batch_first", False)
        ),
        "training_config": training_config,
    }


class PronunciationPredictor(nn.Module):
    
    def __init__(self, ssl_model, ssl_out_dim, text_out_dim):
        super(PronunciationPredictor, self).__init__()
        self.ssl_model = ssl_model
        self.ssl_features = ssl_out_dim  # size of HuBERT embedding
        self.text_out_dim = text_out_dim # size of roberta embedding
        self.w_features_size = 10
        self.p_align_size = 9
        self.p_pred_size = 42
        self.phone_vector = 71*2

        hidden_word = self.ssl_features+self.text_out_dim*2+self.phone_vector+self.w_features_size+self.p_align_size+self.p_pred_size*2+1
        hidden_sen = 768+hidden_word

        self.output_accuracy = nn.Linear(hidden_sen, 1) 
        self.output_fluency = nn.Linear(hidden_sen, 1) 
        self.output_prosodic = nn.Linear(hidden_sen, 1) 
        self.output_total = nn.Linear(hidden_sen, 1)

        self.fusion_layer = nn.TransformerEncoderLayer(
            d_model=hidden_word,
            nhead=30,
            batch_first=True,
        )
        
        self.fusion_layer_word = nn.TransformerEncoderLayer(
            d_model=hidden_word,
            nhead=30,
            batch_first=True,
        )
        self.w_feature_layer = nn.TransformerEncoderLayer(
            d_model=self.w_features_size,
            nhead=5,
            batch_first=True,
        )
        self.p_feature_layer_align = nn.TransformerEncoderLayer(
            d_model=self.p_align_size,
            nhead=3,
            batch_first=True,
        )
        self.p_feature_layer_pred_gt = nn.TransformerEncoderLayer(
            d_model=self.p_pred_size,
            nhead=7,
            batch_first=True,
        )
        self.p_feature_layer_pred_asr = nn.TransformerEncoderLayer(
            d_model=self.p_pred_size,
            nhead=7,
            batch_first=True,
        )
        self.p_feature_layer_1 = nn.TransformerEncoderLayer(
            d_model=self.p_align_size+self.p_pred_size*2,
            nhead=3,
            batch_first=True,
        )
        self.p_feature_layer_2 = nn.TransformerEncoderLayer(
            d_model=self.p_align_size+self.p_pred_size*2,
            nhead=3,
            batch_first=True,
        )
        self.phonevector_layer = nn.TransformerEncoderLayer(
            d_model=self.phone_vector,
            nhead=2,
            batch_first=True,
        )
        self.visual_word_projection = nn.Linear(1, self.w_features_size, bias=False)

        self.word_acc = nn.Conv1d(hidden_word, 1, kernel_size=1)
        # Kept only so legacy checkpoints load without losing unrelated weights.
        self.word_stress = nn.Conv1d(hidden_word, 1, kernel_size=1)
        self.word_total = nn.Conv1d(hidden_word, 1, kernel_size=1)
        self.word_mdd = nn.Conv1d(hidden_word, 1, kernel_size=1)
        self.phone_accuracy = nn.Conv1d(
            self.p_align_size + self.p_pred_size * 2,
            1,
            kernel_size=1,
        )

        nn.init.zeros_(self.visual_word_projection.weight)
        nn.init.zeros_(self.word_mdd.weight)
        nn.init.zeros_(self.word_mdd.bias)
        nn.init.zeros_(self.phone_accuracy.weight)
        nn.init.constant_(self.phone_accuracy.bias, 1.0)

    def encode_audio(self, wav):
        return self.ssl_model(wav, mask=False, features_only=True)['x']

    def forward_from_audio(
        self,
        wav_embedding_raw,
        asr_word_embed,
        gt_word_embed,
        features_p,
        features_w,
        phonevector,
        word_phone_map,
        timesplit,
        visual_word_score=None,
    ):
        ### align word-level features to the wavform
        batch_size  = gt_word_embed.shape[0]
        wav_aligned = gt_word_embed.new_zeros(
            (gt_word_embed.shape[0], gt_word_embed.shape[1], self.ssl_features)
        )
        for b_idx in range(batch_size):
            for w_idx in range(len(timesplit[b_idx])):
                start_point = timesplit[b_idx][w_idx][0] // 320
                end_point = timesplit[b_idx][w_idx][1] // 320
                if (end_point - start_point)==0:  # avoid predict nan because of no aligned wav segment                 
                    the_word = wav_embedding_raw[b_idx, start_point:start_point+1, :]
                else:
                    the_word = wav_embedding_raw[b_idx, start_point:end_point, :]
                aligned_wav_embed = the_word.mean(dim=0)
                wav_aligned[b_idx, w_idx, :] = aligned_wav_embed


        features_w = self.w_feature_layer(features_w)
        if visual_word_score is not None:
            if visual_word_score.dim() == 2:
                visual_word_score = visual_word_score.unsqueeze(2)
            if visual_word_score.shape[:2] != features_w.shape[:2]:
                raise ValueError(
                    "visual_word_score must align with the target-word dimension: "
                    f"score={tuple(visual_word_score.shape)}, features_w={tuple(features_w.shape)}"
                )
            features_w = features_w + self.visual_word_projection(
                visual_word_score.to(dtype=features_w.dtype, device=features_w.device)
            )
        features_p = self.p_feature_layer_1(features_p)
        features_p[:,:,:self.p_align_size] = self.p_feature_layer_align(features_p[:,:,:self.p_align_size])
        features_p[:,:,self.p_align_size:self.p_align_size+self.p_pred_size] = self.p_feature_layer_pred_gt(features_p[:,:,self.p_align_size:self.p_align_size+self.p_pred_size])
        features_p[:,:,self.p_align_size+self.p_pred_size:] = self.p_feature_layer_pred_asr(features_p[:,:,self.p_align_size+self.p_pred_size:])
        output_phone_accuracy = self.phone_accuracy(
            features_p.transpose(1, 2)
        ).transpose(1, 2).squeeze(2)

        # align phone-level features to word-level features
        features_p_aligned = gt_word_embed.new_zeros(
            (
                gt_word_embed.shape[0],
                gt_word_embed.shape[1],
                self.p_align_size + self.p_pred_size * 2,
            )
        )
        for b_idx in range(batch_size):
            for w_idx, p_list in enumerate(word_phone_map[b_idx]):
                features_p_aligned[b_idx, w_idx, :] = features_p[b_idx,p_list,:].mean(dim=0)

        features_p_aligned = self.p_feature_layer_2(features_p_aligned)
        phonevector = self.phonevector_layer(phonevector)
        fusion = torch.cat([wav_aligned, gt_word_embed, asr_word_embed, features_w, features_p_aligned, phonevector], dim=2)  
        fusion = F.pad(fusion, (0, 1), mode='constant') # expand one dimension because original feature size is a prime number

        fusion_word = self.fusion_layer_word(fusion)
        fusion_word = fusion_word.transpose(1, 2) 
        output_w_acc = self.word_acc(fusion_word)
        output_w_total = self.word_total(fusion_word)
        output_w_mdd = self.word_mdd(fusion_word)
        output_w_acc = output_w_acc.transpose(1,2).squeeze(2) 
        output_w_total = output_w_total.transpose(1,2).squeeze(2)
        output_w_mdd = output_w_mdd.transpose(1,2).squeeze(2)
        

        fusion = self.fusion_layer(fusion) 
        uttr_word = torch.mean(fusion, 1)
        wav_embedding = torch.mean(wav_embedding_raw, 1)
        uttr = torch.cat([wav_embedding, uttr_word], dim=1)
        output_A = self.output_accuracy(uttr)
        output_F = self.output_fluency(uttr)
        output_P = self.output_prosodic(uttr)
        output_T = self.output_total(uttr)
        

        return AssessmentOutputs(
            utterance_accuracy=output_A.squeeze(1),
            utterance_fluency=output_F.squeeze(1),
            utterance_prosodic=output_P.squeeze(1),
            utterance_total=output_T.squeeze(1),
            word_total=output_w_total,
            phone_accuracy=output_phone_accuracy,
            word_accuracy_aux=output_w_acc,
            word_mdd_logit=output_w_mdd,
        )

    def forward(
        self,
        wav,
        asr_word_embed,
        gt_word_embed,
        features_p,
        features_w,
        phonevector,
        word_phone_map,
        timesplit,
        visual_word_score=None,
    ):
        wav_embedding_raw = self.encode_audio(wav)
        return self.forward_from_audio(
            wav_embedding_raw,
            asr_word_embed,
            gt_word_embed,
            features_p,
            features_w,
            phonevector,
            word_phone_map,
            timesplit,
            visual_word_score=visual_word_score,
        )

    def score_competitors(
        self,
        wav_embedding_raw,
        asr_word_embed,
        gt_word_embed,
        features_p,
        features_w,
        phonevector,
        word_phone_map,
        timesplit,
        visual_word_score,
        competitor_batch,
        chunk_size=16,
    ):
        owners = competitor_batch['owners']
        target_indices = competitor_batch['target_indices']
        scores = []
        for chunk_start in range(0, owners.shape[0], chunk_size):
            chunk_end = min(chunk_start + chunk_size, owners.shape[0])
            chunk_owners = owners[chunk_start:chunk_end]
            chunk_target_indices = target_indices[chunk_start:chunk_end]
            chunk_rows = torch.arange(
                chunk_end - chunk_start,
                device=owners.device,
            )
            candidate_gt_embed = gt_word_embed.index_select(0, chunk_owners).clone()
            candidate_features_w = features_w.index_select(0, chunk_owners).clone()
            candidate_phonevector = phonevector.index_select(0, chunk_owners).clone()
            candidate_visual_score = visual_word_score.index_select(0, chunk_owners).clone()

            candidate_gt_embed[chunk_rows, chunk_target_indices] = competitor_batch[
                'word_embed'
            ][chunk_start:chunk_end]
            candidate_features_w[chunk_rows, chunk_target_indices] = competitor_batch[
                'features_w'
            ][chunk_start:chunk_end]
            candidate_phonevector[chunk_rows, chunk_target_indices] = competitor_batch[
                'phonevector'
            ][chunk_start:chunk_end]
            candidate_visual_score[chunk_rows, chunk_target_indices] = competitor_batch[
                'visual_word_score'
            ][chunk_start:chunk_end]

            owner_list = chunk_owners.detach().cpu().tolist()
            candidate_outputs = self.forward_from_audio(
                wav_embedding_raw.index_select(0, chunk_owners),
                asr_word_embed.index_select(0, chunk_owners),
                candidate_gt_embed,
                features_p.index_select(0, chunk_owners).clone(),
                candidate_features_w,
                candidate_phonevector,
                [word_phone_map[owner] for owner in owner_list],
                [timesplit[owner] for owner in owner_list],
                visual_word_score=candidate_visual_score,
            )
            scores.append(
                candidate_outputs.word_accuracy_aux[chunk_rows, chunk_target_indices]
            )

        if not scores:
            return gt_word_embed.new_empty((0,))
        return torch.cat(scores)
    


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', default='./speechocean762/wav',  type=str, help='Path to root data directory')
    parser.add_argument('--txtfiledir', default='./speechocean762',  type=str, help='Path to training txt directory')
    parser.add_argument(
        '--train-manifest',
        default='',
        help='Optional JSONL training manifest produced by prepare_flickr8k_xfyun.py.',
    )
    parser.add_argument('--feature-root', default='./feature_base')
    parser.add_argument('--fairseq_base_model', default='./fairseq_hubert/hubert_base_ls960.pt', type=str, help='Path to pretrained fairseq base model')
    parser.add_argument('--finetune_from_checkpoint', type=str, required=False, help='Path to the checkpoint to finetune from')
    parser.add_argument('--outdir', type=str, required=False, default='model_assessment', help='Output directory for trained checkpoints')
    parser.add_argument(
        '--visual-word-score-dir',
        default='',
        help='Optional directory of per-word CLIP cosine score .pt files.',
    )
    parser.add_argument(
        '--mdd-threshold',
        type=float,
        default=8.0,
        help='Weak-label threshold: word_mdd=1 when word accuracy is below this value.',
    )
    parser.add_argument(
        '--mdd-loss-weight',
        type=float,
        default=0.3,
        help='Weight applied to the weak-label MDD BCE loss.',
    )
    parser.add_argument(
        '--mdd-pos-weight',
        type=float,
        default=None,
        help='Optional BCE positive-class weight.',
    )
    parser.add_argument(
        '--competitor-feature-dir',
        default='./feature_base/competitors',
        help='Directory containing compact ASR/dictionary competitor feature files.',
    )
    parser.add_argument('--disable-contrastive', action='store_true')
    parser.add_argument('--contrast-margin', type=float, default=1.0)
    parser.add_argument('--contrast-loss-weight', type=float, default=0.1)
    parser.add_argument('--contrast-good-threshold', type=float, default=8.0)
    parser.add_argument('--contrast-bad-threshold', type=float, default=6.0)

    args = parser.parse_args()
    if not args.visual_word_score_dir:
        print(
            "WARNING: --visual-word-score-dir was not provided; "
            "the visual branch will receive zeros and cannot learn image support."
        )
    use_contrastive = not args.disable_contrastive
    if use_contrastive and not os.path.isdir(args.competitor_feature_dir):
        raise FileNotFoundError(
            "Contrastive training is enabled but competitor features are missing: "
            f"{args.competitor_feature_dir}. Run get_training_features.py first."
        )

    cp_path = args.fairseq_base_model
    datadir = args.datadir
    ckptdir = args.outdir
    txtfiledir = args.txtfiledir
    my_checkpoint_dir = args.finetune_from_checkpoint

    if not os.path.exists(ckptdir):
        os.makedirs(os.path.join(ckptdir,'PRO'))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('DEVICE: ' + str(device))

    wavdir = os.path.join(datadir, '')
    training_source = (
        args.train_manifest
        if args.train_manifest
        else os.path.join(txtfiledir, 'speechocean762_train.txt')
    )
    input_list = load_training_manifest(training_source)
    random.shuffle(input_list)

    trainlist, validlist = split_train_valid(input_list)

    SSL_OUT_DIM = 768
    TEXT_OUT_DIM = 768

    model, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([cp_path])
    ssl_model = model[0]
    trainset = MyDataset(
        wavdir,
        trainlist,
        visual_word_score_dir=args.visual_word_score_dir or None,
        competitor_feature_dir=args.competitor_feature_dir if use_contrastive else None,
        feature_root=args.feature_root,
    )
    trainloader = DataLoader(trainset, batch_size=2, shuffle=True, num_workers=2, collate_fn=trainset.collate_fn)
    validset = MyDataset(
        wavdir,
        validlist,
        visual_word_score_dir=args.visual_word_score_dir or None,
        competitor_feature_dir=args.competitor_feature_dir if use_contrastive else None,
        feature_root=args.feature_root,
    )
    validloader = DataLoader(validset, batch_size=2, shuffle=True, num_workers=2, collate_fn=validset.collate_fn)

    net = PronunciationPredictor(ssl_model, SSL_OUT_DIM, TEXT_OUT_DIM)
    net = net.to(device)

    if my_checkpoint_dir != None:  
        load_report = load_assessment_checkpoint(
            net,
            os.path.join(my_checkpoint_dir, 'PRO', 'best'),
            map_location=device,
        )
        print('CHECKPOINT LOAD REPORT:', load_report)

    criterion = nn.MSELoss() 
    optimizer = optim.SGD(net.parameters(), lr=0.00005, momentum=0.7)
    if args.mdd_pos_weight is None:
        all_word_scores = [
            score
            for values in trainset.w_acc_lookup.values()
            for score in values
        ]
        num_mdd = sum(score < args.mdd_threshold for score in all_word_scores)
        num_non_mdd = len(all_word_scores) - num_mdd
        mdd_pos_weight = num_non_mdd / max(1, num_mdd)
    else:
        mdd_pos_weight = args.mdd_pos_weight
    print('MDD POS WEIGHT:', mdd_pos_weight)

    PREV_VAL_LOSS=9999999999
    orig_patience=2
    patience=orig_patience
    
    for epoch in range(1,10):
        STEPS=0
        net.train()
        running_loss = 0.0

        for i, data in enumerate(tqdm(trainloader), 0):

            wav, s_A, _, s_F, s_P, s_T, w_s_acc, w_s_total, p_s_accuracy, p_s_mask, timesplit, asr_word_embed, gt_word_embed, features_w, features_p, phonevector, word_phone_map, num_w, _, wavname, visual_word_score, competitor_batch = data
            wav = wav.to(device)
            s_A = s_A.to(device)
            s_F = s_F.to(device)
            s_P = s_P.to(device)
            s_T = s_T.to(device)
            w_s_acc = w_s_acc.to(device)
            w_s_total = w_s_total.to(device)
            p_s_accuracy = p_s_accuracy.to(device)
            p_s_mask = p_s_mask.to(device)
            asr_word_embed = asr_word_embed.to(device)
            gt_word_embed = gt_word_embed.to(device)
            features_w =  features_w.to(device)
            features_p =  features_p.to(device)
            phonevector = phonevector.to(device)
            visual_word_score = visual_word_score.to(device)
            competitor_batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in competitor_batch.items()
            }

            wav_input = wav.squeeze(1)  
            optimizer.zero_grad()
            wav_embedding_raw = net.encode_audio(wav_input)
            outputs = net.forward_from_audio(
                wav_embedding_raw,
                asr_word_embed,
                gt_word_embed,
                features_p,
                features_w,
                phonevector,
                word_phone_map,
                timesplit,
                visual_word_score=visual_word_score,
            )
            if outputs.word_accuracy_aux.shape[1]!=w_s_acc.shape[1]:
                continue
            word_counts = torch.as_tensor(num_w, device=device, dtype=torch.long)
            word_mask = (
                torch.arange(outputs.word_total.shape[1], device=device).unsqueeze(0)
                < word_counts.unsqueeze(1)
            )
            loss_A = criterion(outputs.utterance_accuracy, s_A)
            loss_F = criterion(outputs.utterance_fluency, s_F)
            loss_P = criterion(outputs.utterance_prosodic, s_P)
            loss_T = criterion(outputs.utterance_total, s_T)
            loss_wa = masked_regression_loss(
                outputs.word_accuracy_aux,
                w_s_acc,
                word_mask,
            )
            loss_wt = masked_regression_loss(outputs.word_total, w_s_total, word_mask)
            loss_phone = masked_regression_loss(
                outputs.phone_accuracy,
                p_s_accuracy,
                p_s_mask,
            )
            loss_mdd = masked_mdd_loss(
                outputs.word_mdd_logit,
                w_s_acc,
                num_w,
                threshold=args.mdd_threshold,
                pos_weight=mdd_pos_weight,
            )
            if use_contrastive:
                competitor_scores = net.score_competitors(
                    wav_embedding_raw,
                    asr_word_embed,
                    gt_word_embed,
                    features_p,
                    features_w,
                    phonevector,
                    word_phone_map,
                    timesplit,
                    visual_word_score,
                    competitor_batch,
                )
                loss_contrast = contrastive_margin_loss(
                    outputs.word_accuracy_aux,
                    competitor_scores,
                    w_s_acc,
                    competitor_batch['owners'],
                    competitor_batch['target_indices'],
                    competitor_batch['is_asr'],
                    margin=args.contrast_margin,
                    t_good=args.contrast_good_threshold,
                    t_bad=args.contrast_bad_threshold,
                )
            else:
                loss_contrast = outputs.word_accuracy_aux.sum() * 0.0
            loss = (
                loss_A
                + loss_F
                + loss_P
                + loss_T
                + loss_wa
                + loss_wt
                + loss_phone
                + args.mdd_loss_weight * loss_mdd
                + args.contrast_loss_weight * loss_contrast
            )

            loss.backward()
            optimizer.step()
            STEPS += 1
            running_loss += loss.item()

        print('EPOCH: ' + str(epoch))
        print('AVG EPOCH TRAIN LOSS: ' + str(running_loss / STEPS))


        ## validation
        VALSTEPS=0
        epoch_val_loss = 0.0
        net.eval()
        ## clear memory to avoid OOM
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.memory_allocated()
            torch.cuda.synchronize() 

        for i, data in enumerate(validloader, 0):
            VALSTEPS+=1

            wav, s_A, _, s_F, s_P, s_T, w_s_acc, w_s_total, p_s_accuracy, p_s_mask, timesplit, asr_word_embed, gt_word_embed, features_w, features_p, phonevector, word_phone_map, num_w, _, _, visual_word_score, competitor_batch = data
            wav = wav.to(device)
            s_A = s_A.to(device)
            s_F = s_F.to(device)
            s_P = s_P.to(device)
            s_T = s_T.to(device)
            w_s_acc = w_s_acc.to(device)
            w_s_total = w_s_total.to(device)
            p_s_accuracy = p_s_accuracy.to(device)
            p_s_mask = p_s_mask.to(device)
            asr_word_embed = asr_word_embed.to(device)
            gt_word_embed = gt_word_embed.to(device)
            features_w =  features_w.to(device)
            features_p =  features_p.to(device)
            phonevector = phonevector.to(device)
            visual_word_score = visual_word_score.to(device)
            competitor_batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in competitor_batch.items()
            }

            wav_input = wav.squeeze(1)  

            with torch.no_grad(): 
                wav_embedding_raw = net.encode_audio(wav_input)
                outputs = net.forward_from_audio(
                    wav_embedding_raw,
                    asr_word_embed,
                    gt_word_embed,
                    features_p,
                    features_w,
                    phonevector,
                    word_phone_map,
                    timesplit,
                    visual_word_score=visual_word_score,
                )
                if outputs.word_accuracy_aux.shape[1]!=w_s_acc.shape[1]:
                    continue                
                word_counts = torch.as_tensor(num_w, device=device, dtype=torch.long)
                word_mask = (
                    torch.arange(outputs.word_total.shape[1], device=device).unsqueeze(0)
                    < word_counts.unsqueeze(1)
                )
                loss_A = criterion(outputs.utterance_accuracy, s_A)
                loss_F = criterion(outputs.utterance_fluency, s_F)
                loss_P = criterion(outputs.utterance_prosodic, s_P)
                loss_T = criterion(outputs.utterance_total, s_T)
                loss_wa = masked_regression_loss(
                    outputs.word_accuracy_aux,
                    w_s_acc,
                    word_mask,
                )
                loss_wt = masked_regression_loss(
                    outputs.word_total,
                    w_s_total,
                    word_mask,
                )
                loss_phone = masked_regression_loss(
                    outputs.phone_accuracy,
                    p_s_accuracy,
                    p_s_mask,
                )
                loss_mdd = masked_mdd_loss(
                    outputs.word_mdd_logit,
                    w_s_acc,
                    num_w,
                    threshold=args.mdd_threshold,
                    pos_weight=mdd_pos_weight,
                )
                if use_contrastive:
                    competitor_scores = net.score_competitors(
                        wav_embedding_raw,
                        asr_word_embed,
                        gt_word_embed,
                        features_p,
                        features_w,
                        phonevector,
                        word_phone_map,
                        timesplit,
                        visual_word_score,
                        competitor_batch,
                    )
                    loss_contrast = contrastive_margin_loss(
                        outputs.word_accuracy_aux,
                        competitor_scores,
                        w_s_acc,
                        competitor_batch['owners'],
                        competitor_batch['target_indices'],
                        competitor_batch['is_asr'],
                        margin=args.contrast_margin,
                        t_good=args.contrast_good_threshold,
                        t_bad=args.contrast_bad_threshold,
                    )
                else:
                    loss_contrast = outputs.word_accuracy_aux.sum() * 0.0
                loss = (
                    loss_A
                    + loss_F
                    + loss_P
                    + loss_T
                    + loss_wa
                    + loss_wt
                    + loss_phone
                    + args.mdd_loss_weight * loss_mdd
                    + args.contrast_loss_weight * loss_contrast
                )

                epoch_val_loss += loss.item()

        avg_val_loss=epoch_val_loss/VALSTEPS    
        print('EPOCH VAL LOSS: ' + str(avg_val_loss))
        if avg_val_loss < PREV_VAL_LOSS:
            print('Loss has decreased')
            PREV_VAL_LOSS=avg_val_loss
            checkpoint_path = os.path.join(ckptdir, 'PRO', 'best')
            training_config = {
                'mdd_threshold': args.mdd_threshold,
                'mdd_loss_weight': args.mdd_loss_weight,
                'mdd_pos_weight': mdd_pos_weight,
                'use_contrastive': use_contrastive,
                'contrast_margin': args.contrast_margin,
                'contrast_loss_weight': args.contrast_loss_weight,
                'contrast_good_threshold': args.contrast_good_threshold,
                'contrast_bad_threshold': args.contrast_bad_threshold,
                'use_corrupted_target': False,
                'transformer_batch_first': True,
                'output_schema': 'utterance_acfpt_word_total_phone_accuracy_v2',
                'phone_label_mapping': 'xfyun_gwpp_time_overlap',
                'completeness_method': 'forced_alignment_duration_gt_0.07',
            }
            torch.save(net.state_dict(), checkpoint_path)
            with open(checkpoint_path + '.meta.json', 'w', encoding='utf-8') as metadata_file:
                json.dump(training_config, metadata_file, indent=2)
            patience = orig_patience
        else:
            patience-=1
            if patience == 0:
                print('loss has not decreased for ' + str(orig_patience) + ' epochs; early stopping at epoch ' + str(epoch))
                break
        
    print('Finished Training of Pronunciation Assessment Model')

if __name__ == '__main__':
    main()
