import argparse
import os.path


import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from MyTransformerModel import Transformer
from CnEnDataset import CnEnDataset, CnEnDatasetConfig
from torch.utils.tensorboard import SummaryWriter

EPOCHS = 50
BATCHSIZE = 32


def line_formater(line):
    strs = line.split('\t')
    return strs[0], strs[1]
parser = argparse.ArgumentParser(description='parser example')
parser.add_argument('--model',default='model.pt',type=str)
args = parser.parse_args()
if __name__ == "__main__":
    device = torch.device('cuda')
    train_dataset = CnEnDataset.load(CnEnDatasetConfig.from_yaml('Dataset_Large/config.yaml',coll='train'))
    valid_dataset = CnEnDataset.load(CnEnDatasetConfig.from_yaml('Dataset_Large/config.yaml',coll='valid'))
    train_dataloader = DataLoader(train_dataset, BATCHSIZE)
    valid_dataloader = DataLoader(valid_dataset, BATCHSIZE)
    transformer = Transformer(train_dataset.src_vocab_size, train_dataset.tgt_vocab_size, 256, 8, 4, 1024, 149, 0.2)
    transformer.to(device)
    transformer.train()
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略填充部分的损失
    optimizer = transformer.configure_optimizers()
    writer = SummaryWriter("log")
    best_loss = 1e9
    i = input("是否训练?(ineedtrain!!!)\n").strip()
    if i == 'ineedtrain!!!':
        if os.path.exists(args.model):
            transformer.load_state_dict(torch.load(args.model))
            print(f'加载预训练模型成功{args.model}')
        for e in range(EPOCHS):
            it = tqdm(enumerate(train_dataloader),total=len(train_dataloader),desc=f"EPOCH:{e+1}/{EPOCHS}")
            train_loss_sum = 0
            train_loss_cnt = 0
            for batch_idx, (batch_data, batch_tar) in it:
                optimizer.zero_grad()  # 清空梯度，防止累积
                output = transformer(batch_data[:, :-1], batch_tar[:, :-1])
                loss = criterion(output.contiguous().view(-1, train_dataset.tgt_vocab_size),
                                 batch_tar[:, 1:].contiguous().view(-1))
                loss.backward()  # 反向传播
                torch.nn.utils.clip_grad_norm_(transformer.parameters(), max_norm=1.0)
                optimizer.step()  # 更新参数
                it.set_postfix({
                    'loss':loss.item()
                })
                train_loss_sum+=loss.item()
                train_loss_cnt+=1
                if batch_idx % 100 == 0:
                    torch.save(transformer.state_dict(), "model.pt")
            print('av_loss:',train_loss_sum/train_loss_cnt)
            writer.add_scalar(f"loss/train", train_loss_sum/train_loss_cnt, global_step=e)
            it = tqdm(enumerate(valid_dataloader),total=len(valid_dataloader), desc=f"Valid:")
            transformer.eval()
            valid_loss_sum = 0
            valid_loss_cnt = 0
            for batch_idx, (batch_data, batch_tar) in it:
                output = transformer(batch_data[:, :-1], batch_tar[:, :-1])
                loss = criterion(output.contiguous().view(-1, train_dataset.tgt_vocab_size),
                                 batch_tar[:, 1:].contiguous().view(-1))
                it.set_postfix({
                    'loss':loss.item()
                })
                valid_loss_sum += loss.item()
                valid_loss_cnt+=1
            print('valid_av_loss',valid_loss_sum/valid_loss_cnt)
            writer.add_scalar(f"loss/valid", valid_loss_sum/valid_loss_cnt, global_step=e)
            transformer.train()
            if best_loss>valid_loss_sum/valid_loss_cnt:
                torch.save(transformer.state_dict(), "best.pt")
                best_loss=valid_loss_sum/valid_loss_cnt
            torch.save(transformer.state_dict(), "model.pt")
    else:
        transformer.load_state_dict(torch.load(args.model))
        print(f"加载模型成功{args.model}")
    inp = ''
    while True:
        inp = input("You:\n").strip()
        if inp == 'q':
            break
        logits = transformer.generate(train_dataset.encode(inp, 'en'), 149,1.0,3)
        print(train_dataset.decode(logits, 'cn').replace('<sos>','').replace('<eos>',''))
