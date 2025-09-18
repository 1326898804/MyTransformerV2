import nltk
import streamlit as st
import torch

from CnEnDataset import CnEnDataset, CnEnDatasetConfig
from MyTransformerModel import Transformer

# 初始化模型（只运行一次）
@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset = CnEnDataset.load(CnEnDatasetConfig.from_yaml('Dataset_Large/config.yaml', coll='train'))
    transformer = Transformer(
        train_dataset.src_vocab_size,
        train_dataset.tgt_vocab_size,
        256, 8, 4, 1024, 149, 0.2
    )
    transformer.load_state_dict(torch.load('model.pt'))
    transformer.to(device)
    return transformer, train_dataset


# 翻译函数
def translate(text, transformer, train_dataset):
    sentences = nltk.sent_tokenize(text)
    output = []

    for sent in sentences:
        # 编码输入
        tokens = train_dataset.encode(sent, 'en')  # 假设是英译中
        if len(tokens) < 149:
            tokens += [0] * (149 - len(tokens))

        # 推理
        translated = transformer.generate(tokens, 149, temperature=1.0, top_k=5)

        # 解码输出
        decoded = train_dataset.decode(translated, 'cn')  # 假设目标语言是中文
        output.append(decoded.replace('<sos>','').replace('<eos>',''))

    return " ".join(output)


# --- Streamlit 应用 ---
if __name__ == '__main__':
    st.title("超级无敌智能AI翻译官")

    # 加载模型（首次运行会缓存）
    transformer, train_dataset = load_model()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 显示历史消息
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 用户输入处理
    if user_input := st.chat_input("输入要翻译的英文..."):
        # 用户消息
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # AI 翻译
        with st.spinner("翻译中..."):
            ai_response = translate(user_input, transformer, train_dataset)

        # 显示结果
        st.session_state.messages.append({"role": "assistant", "content": ai_response})
        with st.chat_message("assistant"):
            st.markdown(ai_response)