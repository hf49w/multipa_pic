import os
import json
import torch
import torchaudio
from torch.utils.data.dataset import Dataset
from torch.nn.utils.rnn import pad_sequence
from xfyun_scores import align_phone_scores_by_time, flatten_phone_rows


# For MyDatasetW5
ASR_WORD_EMBED_DIR = 'feature_base/asr_word_embed'
GT_WORD_EMBED_DIR = 'feature_base/gt_word_embed'
GT_ALIGNMENT_DIR = 'feature_base/pred_words_gt'
WORD_FEATURE_DIR = 'feature_base/features_w'
PHONE_FEATURE_DIR = 'feature_base/features_p'
PHONEVECTOR_DIR = 'feature_base/phone_vector'
WORD_PHONE_MAP_DIR = 'feature_base/word_phone_map'
COMPETITOR_FEATURE_DIR = 'feature_base/competitors'
PRED_PHONE_DIR = 'feature_base/pred_phones_gt'

SAMPLE_RATE=16000


def load_training_manifest(path):
    if str(path).lower().endswith('.jsonl'):
        with open(path, 'r', encoding='utf-8-sig') as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with open(path, 'r', encoding='utf-8-sig') as handle:
        return handle.read().splitlines()

class MyDataset(Dataset):

    def __init__(
        self,
        rootdir,
        data_list,
        visual_word_score_dir=None,
        competitor_feature_dir=COMPETITOR_FEATURE_DIR,
        feature_root='feature_base',
    ):

        self.A_lookup = {}
        self.C_lookup = {}
        self.F_lookup = {}
        self.P_lookup = {}
        self.T_lookup = {}
        self.w_acc_lookup = {}
        self.w_total_lookup = {}
        self.phone_rows_lookup = {}
        self.num_w = {}
        self.image_path_lookup = {}

        wavfiles = []
        for line in data_list:
            if isinstance(line, dict):
                wavfile = str(line.get('wavfile') or os.path.basename(line['wav_path']))
                utterance = line['utterance']
                words = list(line.get('words', []))
                A = float(utterance['accuracy'])
                C = float(utterance['completeness'])
                F = float(utterance['fluency'])
                P = float(utterance['prosodic'])
                T = float(utterance['total'])
                w_acc = [float(word['accuracy_internal']) for word in words]
                w_total = [float(word['total']) for word in words]
                phone_rows = flatten_phone_rows(words)
                num_of_word = len(words)
                self.image_path_lookup[wavfile] = str(line.get('image_path', ''))
            else:
                parts = line.split(';')
                wavfile = parts[0]
                A = float(parts[1])
                C = 0.0
                F = float(parts[2])
                P = float(parts[3])
                T = float(parts[4])
                w_acc = [float(x) for x in parts[5].split(',')]
                w_total = [float(x) for x in parts[7].split(',')]
                phone_rows = []
                num_of_word = int(float(parts[8]))

            self.A_lookup[wavfile] = A
            self.C_lookup[wavfile] = C
            self.F_lookup[wavfile] = F
            self.P_lookup[wavfile] = P
            self.T_lookup[wavfile] = T
            self.w_acc_lookup[wavfile] = w_acc
            self.w_total_lookup[wavfile] = w_total
            self.phone_rows_lookup[wavfile] = phone_rows
            self.num_w[wavfile] = num_of_word

            wavfiles.append(wavfile)

        self.rootdir = rootdir
        self.feature_root = feature_root
        self.visual_word_score_dir = visual_word_score_dir
        self.competitor_feature_dir = competitor_feature_dir
        self.wavfiles = sorted(wavfiles)

    def _feature_path(self, subdir, wavfile):
        return os.path.join(
            self.feature_root,
            subdir,
            wavfile.replace('.wav', '.pt'),
        )
        
    def __getitem__(self, idx):
        wavfile = self.wavfiles[idx]
        wavpath = os.path.join(self.rootdir, wavfile)
        wav = torchaudio.load(wavpath)[0]

        try:
            asr_word_embed = torch.as_tensor(torch.load(self._feature_path('asr_word_embed', wavfile))).float()
            gt_word_embed = torch.as_tensor(torch.load(self._feature_path('gt_word_embed', wavfile))).float()
            gt_alignment = torch.load(self._feature_path('pred_words_gt', wavfile))
            features_w = torch.as_tensor(torch.load(self._feature_path('features_w', wavfile))).float()
            features_p = torch.as_tensor(torch.load(self._feature_path('features_p', wavfile))).float()
            phonevector = torch.as_tensor(torch.load(self._feature_path('phone_vector', wavfile))).float()
            word_phone_map = torch.load(self._feature_path('word_phone_map', wavfile))

        except Exception as e:
            print(e, wavfile)
            return None

        num_w = int(len(gt_alignment))
        if self.visual_word_score_dir:
            visual_path = os.path.join(
                self.visual_word_score_dir,
                wavfile.replace('.wav', '.pt'),
            )
            visual_word_score = torch.as_tensor(torch.load(visual_path)).float().reshape(-1)
            if visual_word_score.shape[0] != num_w:
                raise ValueError(
                    f"Visual score length mismatch for {wavfile}: "
                    f"{visual_word_score.shape[0]} != {num_w}"
                )
        else:
            visual_word_score = torch.zeros(num_w, dtype=torch.float32)
        competitor_features = None
        if self.competitor_feature_dir:
            competitor_path = os.path.join(
                self.competitor_feature_dir,
                wavfile.replace('.wav', '.pt'),
            )
            if not os.path.isfile(competitor_path):
                raise FileNotFoundError(
                    f"Competitor features not found for {wavfile}: {competitor_path}"
                )
            competitor_features = torch.load(competitor_path)

        timesplit = [(int(float(word[0])*SAMPLE_RATE), int(float(word[1])*SAMPLE_RATE)) for word in gt_alignment]
        
        s_A = self.A_lookup[wavfile]
        s_C = self.C_lookup[wavfile]
        s_F = self.F_lookup[wavfile]
        s_P = self.P_lookup[wavfile]
        s_T = self.T_lookup[wavfile]

        w_s_acc = torch.tensor(self.w_acc_lookup[wavfile])
        w_s_total = torch.tensor(self.w_total_lookup[wavfile])
        target_phone_path = self._feature_path('pred_phones_gt', wavfile)
        if self.phone_rows_lookup[wavfile] and os.path.isfile(target_phone_path):
            target_phones = torch.load(target_phone_path)
            phone_scores, phone_mask = align_phone_scores_by_time(
                target_phones,
                self.phone_rows_lookup[wavfile],
            )
            p_s_accuracy = torch.tensor(phone_scores, dtype=torch.float32)
            p_s_mask = torch.tensor(phone_mask, dtype=torch.bool)
        else:
            p_s_accuracy = torch.zeros(features_p.shape[0], dtype=torch.float32)
            p_s_mask = torch.zeros(features_p.shape[0], dtype=torch.bool)
        num_p = int(features_p.shape[0])

        return wav, s_A, s_C, s_F, s_P, s_T, w_s_acc, w_s_total, p_s_accuracy, p_s_mask, timesplit, asr_word_embed, gt_word_embed, features_w, features_p, phonevector, word_phone_map, num_w, num_p, wavfile, visual_word_score, competitor_features


    def __len__(self):
        return len(self.wavfiles)


    def collate_fn(self, batch):  ## zero padding
        
        batch = list(filter(lambda x: x is not None, batch))

        wav, s_A, s_C, s_F, s_P, s_T, w_s_acc, w_s_total, p_s_accuracy, p_s_mask, timesplit, asr_word_embed, gt_word_embed, features_w, features_p, phonevector, word_phone_map, num_w, num_p, wavfile, visual_word_score, competitor_features = zip(*batch)
        
        wavs = list(wav)
        max_len = max(wavs, key = lambda x : x.shape[1]).shape[1]
        output_wavs = []
        for wav in wavs:
            amount_to_pad = max_len - wav.shape[1]
            padded_wav = torch.nn.functional.pad(wav, (0, amount_to_pad), 'constant', 0)
            output_wavs.append(padded_wav)
        output_wavs = torch.stack(output_wavs, dim=0)

        phonevector = pad_sequence(phonevector, batch_first=True)
        asr_word_embed = pad_sequence(asr_word_embed, batch_first=True)
        gt_word_embed = pad_sequence(gt_word_embed, batch_first=True)
        features_w = pad_sequence(features_w, batch_first=True)
        features_p = pad_sequence(features_p, batch_first=True)
        visual_word_score = pad_sequence(visual_word_score, batch_first=True)

        w_s_acc = pad_sequence(w_s_acc, batch_first=True)
        w_s_total = pad_sequence(w_s_total, batch_first=True)
        p_s_accuracy = pad_sequence(p_s_accuracy, batch_first=True)
        p_s_mask = pad_sequence(p_s_mask, batch_first=True)
        s_A  = torch.stack([torch.tensor(x) for x in list(s_A)], dim=0)
        s_C  = torch.stack([torch.tensor(x) for x in list(s_C)], dim=0)
        s_F  = torch.stack([torch.tensor(x) for x in list(s_F)], dim=0)
        s_P  = torch.stack([torch.tensor(x) for x in list(s_P)], dim=0)
        s_T  = torch.stack([torch.tensor(x) for x in list(s_T)], dim=0)
        timesplit = list(timesplit)
        word_phone_map = list(word_phone_map)
        competitor_batch = self._collate_competitors(competitor_features)

        return output_wavs, s_A, s_C, s_F, s_P, s_T, w_s_acc, w_s_total, p_s_accuracy, p_s_mask, timesplit, asr_word_embed, gt_word_embed, features_w, features_p, phonevector, word_phone_map, num_w, num_p, wavfile, visual_word_score, competitor_batch

    @staticmethod
    def _collate_competitors(samples):
        owners = []
        target_indices = []
        word_embed = []
        features_w = []
        phonevector = []
        is_asr = []
        visual_word_score = []
        words = []
        sources = []
        for owner, sample in enumerate(samples):
            if not sample:
                continue
            count = int(sample['target_indices'].shape[0])
            if count == 0:
                continue
            owners.append(torch.full((count,), owner, dtype=torch.long))
            target_indices.append(torch.as_tensor(sample['target_indices']).long())
            word_embed.append(torch.as_tensor(sample['word_embed']).float())
            features_w.append(torch.as_tensor(sample['features_w']).float())
            phonevector.append(torch.as_tensor(sample['phonevector']).float())
            is_asr.append(torch.as_tensor(sample['is_asr']).bool())
            visual_word_score.append(
                torch.as_tensor(sample.get('visual_word_score', torch.zeros(count))).float()
            )
            words.extend(sample.get('words', [''] * count))
            sources.extend(sample.get('sources', [''] * count))

        if not owners:
            return {
                'owners': torch.empty(0, dtype=torch.long),
                'target_indices': torch.empty(0, dtype=torch.long),
                'word_embed': torch.empty((0, 768), dtype=torch.float32),
                'features_w': torch.empty((0, 10), dtype=torch.float32),
                'phonevector': torch.empty((0, 142), dtype=torch.float32),
                'is_asr': torch.empty(0, dtype=torch.bool),
                'visual_word_score': torch.empty(0, dtype=torch.float32),
                'words': [],
                'sources': [],
            }
        return {
            'owners': torch.cat(owners),
            'target_indices': torch.cat(target_indices),
            'word_embed': torch.cat(word_embed),
            'features_w': torch.cat(features_w),
            'phonevector': torch.cat(phonevector),
            'is_asr': torch.cat(is_asr),
            'visual_word_score': torch.cat(visual_word_score),
            'words': words,
            'sources': sources,
        }
    
