import json
import os.path
import pickle
from collections import Counter

import jieba
import nltk
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from tqdm import *


def iter_count(file_name):
    from itertools import (takewhile, repeat)
    buffer = 1024 * 1024
    with open(file_name, encoding='utf-8') as f:
        buf_gen = takewhile(lambda x: x, (f.read(buffer) for _ in repeat(None)))
        return sum(buf.count('\n') for buf in buf_gen)


class Timer:
    def __init__(self, tag=''):
        self.tag = tag

    def __enter__(self):
        import time
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        self.end = time.time()
        print(f"{self.tag}耗时: {self.end - self.start:.2f}秒")
        return False


def _format_oneline(line):
    try:
        item = json.loads(line.strip())
        if 'english' in item and 'chinese' in item:
            return item['english'], item['chinese']
    except json.JSONDecodeError:
        return None


def padding_tokens(tokens, length, se=True):
    """填充或截断token序列"""
    if not se:  # 英文不需要特殊标记
        return tokens[:length] + [0] * max(0, length - len(tokens))

    # 中文处理：添加<sos>和<eos>
    if len(tokens) > length - 2:
        tokens = tokens[:length - 2]
    padded = [1] + tokens + [2]  # 添加<sos>和<eos>
    padded += [0] * max(0, length - len(padded))  # 填充
    return padded


class CnEnDatasetConfig:
    def __init__(self, train_dataset_file, valid_dataset_file, tmp_file, coll='train', line_formater=_format_oneline):
        self.vocab_min_freq = 3
        self.padding_str = '<pad>'
        self.start_str = '<sos>'
        self.end_str = '<eos>'
        self.unknown_str = '<unk>'
        self.max_en_length = 150
        self.max_cn_length = 150
        self.train_dataset_file = train_dataset_file
        self.valid_dataset_file = valid_dataset_file
        self.tmp_file = tmp_file
        self.line_formater = line_formater
        self.coll = coll

    @classmethod
    def from_yaml(cls, yaml_file, line_formater=_format_oneline, coll='train'):
        with open(yaml_file, 'r', encoding='utf-8') as f:
            model_yaml = yaml.load(f.read(), Loader=yaml.FullLoader)
        config = cls.__new__(cls)
        config.vocab_min_freq = model_yaml['vocab_min_freq']
        config.padding_str = model_yaml['padding_str']
        config.start_str = model_yaml['start_str']
        config.end_str = model_yaml['end_str']
        config.unknown_str = model_yaml['unknown_str']
        config.max_en_length = model_yaml['max_en_length']
        config.max_cn_length = model_yaml['max_cn_length']
        config.train_dataset_file = model_yaml['train_dataset_file']
        config.valid_dataset_file = model_yaml['valid_dataset_file']
        config.tmp_file = model_yaml['tmp_file']
        config.line_formater = line_formater
        config.coll = coll
        print("加载数据集配置")
        print(model_yaml)
        return config


class CnEnDataset(Dataset):
    def __init__(self, config: CnEnDatasetConfig, device=None):
        """
        :param config: 配置
        :param device: 设备
        """
        self.config = config
        if os.path.exists(config.tmp_file):
            i = input("本地已存在缓存数据集，确定还要重新构建吗(build)")
            assert i.strip() == 'build'
        raw_data = []
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_total_lines = iter_count(config.train_dataset_file)
        self.valid_total_lines = iter_count(config.valid_dataset_file)
        with open(config.train_dataset_file, 'r', encoding='utf-8') as f:
            f.readline()
            for line in tqdm(f, total=self.train_total_lines, desc="从磁盘加载训练数据集"):
                en_str, cn_str = config.line_formater(line.strip())
                assert en_str is not None and cn_str is not None
                raw_data.append((en_str, cn_str))
        with open(config.valid_dataset_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=self.valid_total_lines, desc="从磁盘加载验证数据集"):
                en_str, cn_str = config.line_formater(line.strip())
                assert en_str is not None and cn_str is not None
                raw_data.append((en_str, cn_str))
        self._build_vocab(raw_data, config.vocab_min_freq)
        print(f"英文词表大小: {self.src_vocab_size}")
        print(f"中文词表大小: {self.tgt_vocab_size}")
        self.file = open(config.train_dataset_file if config.coll == 'train' else config.valid_dataset_file, 'r',
                         encoding='utf-8')
        with Timer("保存数据集缓存"):
            self.save(config.tmp_file)

    def _build_vocab(self, raw_data, min_freq):
        """构建词表，基于词频过滤低频词"""
        # 英文词频统计
        en_counter = Counter()
        # 中文词频统计
        cn_counter = Counter()

        for en, cn in tqdm(raw_data, total=len(raw_data), desc="统计词频"):
            en_counter.update(nltk.word_tokenize(en.lower()))
            cn_counter.update(jieba.cut(cn))

        # 构建英文词表
        self.en_itos = {
            0: self.config.padding_str,
            1: self.config.start_str,
            2: self.config.end_str,
            3: self.config.unknown_str
        }
        # 只保留出现频率≥min_freq的词
        valid_en_words = [w for w, cnt in en_counter.items() if cnt >= min_freq]
        self.en_itos.update(
            {i + 4: w for i, w in tqdm(enumerate(valid_en_words), total=len(valid_en_words), desc="构建英文词表")})
        self.en_stoi = {v: k for k, v in self.en_itos.items()}
        self.src_vocab_size = len(self.en_itos)

        # 构建中文词表
        self.cn_itos = {
            0: self.config.padding_str,
            1: self.config.start_str,
            2: self.config.end_str,
            3: self.config.unknown_str
        }
        valid_cn_words = [w for w, cnt in cn_counter.items() if cnt >= min_freq]
        self.cn_itos.update(
            {i + 4: w for i, w in tqdm(enumerate(valid_cn_words), total=len(valid_cn_words), desc="构建中文词表")})
        self.cn_stoi = {v: k for k, v in self.cn_itos.items()}
        self.tgt_vocab_size = len(self.cn_itos)

    def encode(self, sentence, lang):
        """将句子编码为token索引"""
        if lang == 'cn':
            tokens = jieba.cut(sentence)
            return [self.cn_stoi.get(t, self.cn_stoi[self.config.unknown_str]) for t in tokens]  # 3是<unk>
        else:
            tokens = nltk.word_tokenize(sentence.lower())
            return [self.en_stoi.get(t, self.en_stoi[self.config.unknown_str]) for t in tokens]

    def decode(self, tokens, lang):
        """将token索引解码为句子"""
        if lang == 'cn':
            return ''.join([self.cn_itos.get(t, self.config.unknown_str) for t in tokens])
        return ' '.join([self.en_itos.get(t, self.config.unknown_str) for t in tokens])

    def save(self, filepath):
        """保存预处理好的数据集"""
        save_data = {
            'en_itos': self.en_itos,
            'en_stoi': self.en_stoi,
            'cn_itos': self.cn_itos,
            'cn_stoi': self.cn_stoi,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)

    @classmethod
    def load(cls, config: CnEnDatasetConfig, device=None):
        """
        加载数据集
        :param config: 配置
        :param device: 设备
        :return:
        """
        with Timer("加载缓存的数据集"):
            """加载预处理好的数据集"""
            with open(config.tmp_file, 'rb') as f:
                save_data = pickle.load(f)
            dataset = cls.__new__(cls)
            dataset.config = config
            dataset.en_itos = save_data['en_itos']
            dataset.en_stoi = save_data['en_stoi']
            dataset.cn_itos = save_data['cn_itos']
            dataset.cn_stoi = save_data['cn_stoi']
            dataset.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            dataset.src_vocab_size = len(dataset.en_itos)
            dataset.tgt_vocab_size = len(dataset.cn_itos)
            dataset.file = open(config.train_dataset_file if config.coll == 'train' else config.valid_dataset_file, 'r',
                                encoding='utf-8')
            dataset.train_total_lines = iter_count(config.train_dataset_file)
            dataset.valid_total_lines = iter_count(config.valid_dataset_file)
            print(f"英文词表大小: {dataset.src_vocab_size}")
            print(f"中文词表大小: {dataset.tgt_vocab_size}")
        return dataset

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.file.close()

    def __len__(self):
        self.file.seek(0,0)
        return self.train_total_lines if self.config.coll == 'train' else self.valid_total_lines

    def __getitem__(self, idx):
        line = self.file.readline()
        en_str, cn_str = self.config.line_formater(line.strip())
        en_tensor = torch.tensor(padding_tokens(self.encode(en_str, 'en'), self.config.max_en_length, se=False),
                                 device=self.device)
        cn_tensor = torch.tensor(padding_tokens(self.encode(cn_str, 'cn'), self.config.max_cn_length, se=True),
                                 device=self.device)
        return en_tensor, cn_tensor


if __name__ == '__main__':
    def line_formater(line):
        strs = line.split('\t')
        return strs[0], strs[1]


    dataset_train = CnEnDataset(
        CnEnDatasetConfig.from_yaml('Dataset_Large/config.yaml', coll='train'))
    dataloader = DataLoader(dataset_train, 1)
    # cnt = 0
    # for en, cn in tqdm(dataloader):
    #     # print(cn.tolist()[0])
    #     # print(dataset_train.decode(cn.tolist()[0],'cn').replace('<pad>',''))
    #     cnt += 1
    # for en, cn in tqdm(dataloader):
    #     # print(cn.tolist()[0])
    #     # print(dataset_train.decode(cn.tolist()[0],'cn').replace('<pad>',''))
    #     cnt += 1
