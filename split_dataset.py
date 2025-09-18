from tqdm import tqdm

file = 'Dataset_Small/cmn.txt'


def generate_split_filenames(original_file):
    # 分割文件名和扩展名
    base, ext = original_file.rsplit('.', 1)
    train_file = f"{base}_train.{ext}"
    valid_file = f"{base}_valid.{ext}"

    return train_file, valid_file
def iter_count(file_name):
    from itertools import (takewhile, repeat)
    buffer = 1024 * 1024
    with open(file_name,encoding='utf-8') as f:
        buf_gen = takewhile(lambda x: x, (f.read(buffer) for _ in repeat(None)))
        return sum(buf.count('\n') for buf in buf_gen)
lines = iter_count(file)
train_file,valid_file = generate_split_filenames(file)
with open(file,'r',encoding='utf-8') as in_f:
    with open(train_file,'w',encoding='utf-8') as out_f:
        for i,l in tqdm(enumerate(in_f)):
            if i>lines*0.9:
                break
            out_f.write(l)
    with open(valid_file,"w",encoding='utf-8') as out_f:
        for i,l in tqdm(enumerate(in_f)):
            out_f.write(l)