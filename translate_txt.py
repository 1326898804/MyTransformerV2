import nltk
import torch

from CnEnDataset import CnEnDataset, CnEnDatasetConfig
from MyTransformerModel import Transformer

train_dataset = CnEnDataset.load(CnEnDatasetConfig.from_yaml('Dataset_Large/config.yaml', coll='train'))


def token_cb(token):
    print(train_dataset.decode([token], 'cn'), end='')


if __name__ == "__main__":
    device = torch.device('cuda')
    transformer = Transformer(train_dataset.src_vocab_size, train_dataset.tgt_vocab_size, 256, 8, 4, 1024, 149, 0.2)
    transformer.load_state_dict(torch.load('model.pt'))
    transformer.to(device)
    with open('input.txt', 'r', encoding='utf-8') as f:
        for line in f:
            sent = nltk.sent_tokenize(line)
            tokens = [train_dataset.encode(c, 'en') for c in sent]
            for i,t in enumerate(tokens):
                if len(t) < 149:
                    tokens[i] += [0] * (149 - len(t))
            for chunk in tokens:
                transformer.generate(chunk, 149, 1.0, 5, token_cb)
            print('')