import os
import json
import torch
import whisper
import numpy as np
import pandas as pd
import argparse
from pathlib import Path
from tqdm import tqdm
from utils_assessment import *
from Charsiu import charsiu_forced_aligner
from fairseq.models.roberta import RobertaModel
from manifest_scores import attach_manifest_path, speechocean_like_from_manifest_row
from contrastive_utils import (
      PhoneticNeighborIndex,
      build_competitor_feature_rows,
      build_competitor_specs,
)


def get_transcript(df):
      asr_results = {}
      for index, row in df.iterrows():
            the_wavname = row['wavname'].replace('.wav','')
            the_transcript = row['transcript']
            asr_results[the_wavname] = the_transcript
      return asr_results 

def create_dir(outputdir):
      if not os.path.exists(outputdir):
            os.makedirs(outputdir)

def outputs_exist(wavname, output_dirs):
      return all(
            os.path.isfile(os.path.join(output_dir, wavname + '.pt'))
            for output_dir in output_dirs
      )

def main():
      parser = argparse.ArgumentParser()
      parser.add_argument('--scores-json', default='./speechocean762/resource/scores.json')
      parser.add_argument('--train-list', default='./speechocean762/speechocean762_train.txt')
      parser.add_argument('--whisper-csv', default='./whisper_results/speechocean_whisper_all_base_eng.csv')
      parser.add_argument('--whisper-model', default='base.en')
      parser.add_argument('--wav-dir', default='./speechocean762/wav')
      parser.add_argument('--feature-root', default='./feature_base')
      parser.add_argument('--max-competitors-per-word', type=int, default=3)
      parser.add_argument('--num-dictionary-neighbors', type=int, default=2)
      parser.add_argument('--max-phoneme-distance', type=int, default=2)
      parser.add_argument('--semantic-feature-dir', default='')
      parser.add_argument('--skip-existing', action='store_true')
      parser.add_argument('--error-list', default='')
      parser.add_argument('--num-shards', type=int, default=1)
      parser.add_argument('--shard-index', type=int, default=0)
      args = parser.parse_args()
      if args.num_shards < 1:
            raise ValueError('--num-shards must be >= 1')
      if args.shard_index < 0 or args.shard_index >= args.num_shards:
            raise ValueError('--shard-index must satisfy 0 <= shard-index < num-shards')


      if args.train_list.lower().endswith('.jsonl'):
            with open(args.train_list, 'r', encoding='utf-8-sig') as handle:
                  manifest_rows = [
                        attach_manifest_path(json.loads(line), args.train_list)
                        for line in handle
                        if line.strip()
                  ]
            data = {row['key']: row for row in manifest_rows}
            train_list = sorted(data)
      else:
            with open(args.scores_json, 'r', encoding='utf-8') as handle:
                  data = json.load(handle)
            train_file = open(args.train_list,'r').read().splitlines()
            train_list = []
            for line in train_file:
                  wavname = line.split(';')[0].split('.')[0]
                  train_list.append(wavname)
            train_list = sorted(set(train_list))
      if args.num_shards > 1:
            original_count = len(train_list)
            train_list = [
                  wavname
                  for index, wavname in enumerate(train_list)
                  if index % args.num_shards == args.shard_index
            ]
            print(
                  f'SHARD {args.shard_index}/{args.num_shards}: '
                  f'{len(train_list)} of {original_count} items',
                  flush=True,
            )

      if Path(args.whisper_csv).is_file():
            df = pd.read_csv(args.whisper_csv)
            whisper_results = get_transcript(df)
            whisper_model = None
      else:
            whisper_results = {}
            whisper_model = whisper.load_model(args.whisper_model)
      semantic_feature_dir = Path(args.semantic_feature_dir).expanduser().resolve() if args.semantic_feature_dir else None
      if semantic_feature_dir:
            semantic_feature_dir.mkdir(parents=True, exist_ok=True)
      #df_m = pd.read_csv('./whisper_results/speechocean_whisper_all_medium_eng.csv')
      #df_s = pd.read_csv('./whisper_results/speechocean_whisper_all_small_eng.csv')
      #df_t = pd.read_csv('./whisper_results/speechocean_whisper_all_tiny_eng.csv')

      wav_dir = args.wav_dir

      outputdir_pred_words_gt = os.path.join(args.feature_root, 'pred_words_gt')
      outputdir_pred_phones_gt = os.path.join(args.feature_root, 'pred_phones_gt')
      outputdir_features_p = os.path.join(args.feature_root, 'features_p')
      outputdir_features_w = os.path.join(args.feature_root, 'features_w')
      outputdir_phone_vector = os.path.join(args.feature_root, 'phone_vector')
      outputdir_gt_word_embed = os.path.join(args.feature_root, 'gt_word_embed')
      outputdir_asr_word_embed  = os.path.join(args.feature_root, 'asr_word_embed')
      outputdir_word_phone_map  = os.path.join(args.feature_root, 'word_phone_map')
      outputdir_competitors = os.path.join(args.feature_root, 'competitors')

      create_dir(outputdir_pred_words_gt)
      create_dir(outputdir_pred_phones_gt)
      create_dir(outputdir_features_p)
      create_dir(outputdir_features_w)
      create_dir(outputdir_phone_vector)
      create_dir(outputdir_gt_word_embed)
      create_dir(outputdir_asr_word_embed)
      create_dir(outputdir_word_phone_map)
      create_dir(outputdir_competitors)

      required_output_dirs = [
            outputdir_pred_words_gt,
            outputdir_pred_phones_gt,
            outputdir_features_p,
            outputdir_features_w,
            outputdir_phone_vector,
            outputdir_gt_word_embed,
            outputdir_asr_word_embed,
            outputdir_word_phone_map,
            outputdir_competitors,
      ]

      charsiu_aligner_path = os.environ.get("CHARSIU_ALIGNER", "charsiu/en_w2v2_fc_10ms")
      charsiu = charsiu_forced_aligner(aligner=charsiu_aligner_path)
      roberta = RobertaModel.from_pretrained('./fairseq_roberta', checkpoint_file='model.pt')
      roberta.eval()
      neighbor_index = PhoneticNeighborIndex()
      
      error_list_path = args.error_list or os.path.join(args.feature_root, 'error_list.txt')
      error_list = open(error_list_path,'w')
      for wavname in tqdm(train_list):
            if args.skip_existing and outputs_exist(wavname, required_output_dirs):
                  continue
            try:      
                  wavpath = str(data[wavname].get('wav_path') or os.path.join(wav_dir , wavname+'.wav'))
                  gt_sen_list = []
                  score_row = speechocean_like_from_manifest_row(data[wavname])
                  for word in score_row['words']:
                        gt_sen_list.append(word['text'].lower())
                  
                  gt_sen = ' '.join(gt_sen_list)

                  if wavname in whisper_results:
                        asr_sen = whisper_results[wavname].lower()
                  else:
                        asr_sen = whisper_model.transcribe(wavpath, fp16=False)['text'].lower()
                  asr_sen = remove_pun_except_apostrophe(asr_sen)
                  asr_sen = convert_num_to_word(asr_sen)

                  pred_words_gt, features_p, features_w, phone_vector, gt_word_embed, asr_word_embed, word_phone_map, feature_details = feature_extraction(
                        wavpath,
                        gt_sen,
                        asr_sen,
                        alignment_model=charsiu,
                        word_model=roberta,
                        return_details=True,
                  )
                  competitor_specs = build_competitor_specs(
                        feature_details['target_words'],
                        feature_details['aligned_asr_words'],
                        neighbor_index,
                        max_competitors_per_word=args.max_competitors_per_word,
                        num_dictionary_neighbors=args.num_dictionary_neighbors,
                        max_phoneme_distance=args.max_phoneme_distance,
                  )
                  competitor_features = build_competitor_feature_rows(
                        competitor_specs,
                        feature_details['aligned_asr_words'],
                        features_w,
                        roberta,
                  )

                  torch.save(pred_words_gt, os.path.join(outputdir_pred_words_gt, wavname+'.pt'))
                  torch.save(
                        feature_details['target_phone_alignment'],
                        os.path.join(outputdir_pred_phones_gt, wavname+'.pt'),
                  )
                  torch.save(features_p, os.path.join(outputdir_features_p, wavname+'.pt'))
                  torch.save(features_w, os.path.join(outputdir_features_w, wavname+'.pt'))
                  torch.save(phone_vector, os.path.join(outputdir_phone_vector, wavname+'.pt'))
                  torch.save(gt_word_embed, os.path.join(outputdir_gt_word_embed, wavname+'.pt'))
                  torch.save(asr_word_embed, os.path.join(outputdir_asr_word_embed, wavname+'.pt'))
                  torch.save(word_phone_map, os.path.join(outputdir_word_phone_map, wavname+'.pt'))
                  torch.save(
                        competitor_features,
                        os.path.join(outputdir_competitors, wavname+'.pt'),
                  )
                  if semantic_feature_dir:
                        semantic_path = semantic_feature_dir / f'{wavname}.pt'
                        if semantic_path.is_file():
                              semantic_payload = torch.load(semantic_path, map_location='cpu')
                        else:
                              semantic_payload = {
                                    'version': 1,
                                    'image_id': '',
                                    'target_words': feature_details['target_words'],
                                    'visual_available': False,
                                    'has_clip_embeddings': False,
                              }
                        semantic_payload['alignment_confidence_targets'] = torch.tensor(
                              feature_details['alignment_confidence_targets'],
                              dtype=torch.float32,
                        )
                        semantic_payload['alignment_confidence_mask'] = torch.tensor(
                              feature_details['alignment_confidence_mask'],
                              dtype=torch.bool,
                        )
                        semantic_payload.setdefault('asr_word_probabilities', torch.zeros(len(feature_details['target_words'])))
                        semantic_payload.setdefault('asr_confidence_mask', torch.zeros(len(feature_details['target_words']), dtype=torch.bool))
                        semantic_payload['target_words'] = feature_details['target_words']
                        torch.save(semantic_payload, semantic_path)
                  
                  if len(pred_words_gt) != len(gt_sen_list):
                        error_list.write(wavname+'#'+str(pred_words_gt)+'#'+str(gt_sen_list)+'\n')

            except Exception as e:
                 print(e)
                 error_list.write(wavname+'\n')

if __name__ == '__main__':
    main()
