import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer  # 用Hugging Face的分词器替代torchtext
from datasets import load_dataset  # 替代torchtext加载数据集

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)


# 2、数据准备与预处理（替换torchtext）
# 加载AG_NEWS数据集
dataset = load_dataset("ag_news")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")  # 通用英文分词器


def text_pipeline(text):
    return tokenizer(text, truncation=True, max_length=128)["input_ids"]  # 分词+数值化

def label_pipeline(label):
    return label  # AG_NEWS的标签已为0-3，无需调整


# 自定义Dataset类
class AGNewsDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]["text"]
        label = self.data[idx]["label"]
        return torch.tensor(text_pipeline(text), dtype=torch.int64), torch.tensor(label_pipeline(label), dtype=torch.int64)


# collate_fn：处理批量数据（对齐序列）
def collate_batch(batch):
    text_list, label_list = [], []
    for text, label in batch:
        text_list.append(text)
        label_list.append(label)
    # 对文本序列做padding
    padded_text = pad_sequence(text_list, batch_first=True, padding_value=tokenizer.pad_token_id)
    return padded_text, torch.tensor(label_list)


# 构建DataLoader
train_dataset = AGNewsDataset(dataset["train"])
train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_batch)


# 3、模型一：基于LSTM的文本分类
class RNNTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_class):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_class)

    def forward(self, text):
        embedded = self.embedding(text)
        _, (hidden, _) = self.rnn(embedded)
        return self.fc(hidden[-1])


# 4、模型二：基于CNN的文本分类
class CNNTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_class):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.conv = nn.Conv1d(embed_dim, 100, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(100, num_class)

    def forward(self, text):
        embedded = self.embedding(text).permute(0, 2, 1)  # [batch, embed_dim, seq_len]
        conv_out = torch.relu(self.conv(embedded))
        pooled = self.pool(conv_out).squeeze(2)
        return self.fc(pooled)


# 5、模型三：基于Transformer的文本分类
class TransformerTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_class, nhead=2, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        encoder_layers = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead)
        self.transformer = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, num_class)

    def forward(self, text):
        embedded = self.embedding(text).permute(1, 0, 2)  # [seq_len, batch, embed_dim]
        encoded = self.transformer(embedded)
        return self.fc(encoded.mean(dim=0))  # 对序列维度取平均


# 6、模型训练与评估
def train_epoch(model, dataloader, optimizer, criterion):
    model.train()
    total_loss, total_acc = 0, 0
    for texts, labels in dataloader:
        texts, labels = texts.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_acc += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(dataloader), total_acc / len(dataloader.dataset)


# 7、运行实验
vocab_size = tokenizer.vocab_size  # 分词器的词汇表大小
num_class = 4
embed_dim = 64

# 初始化模型
models = {
    "RNN": RNNTextClassifier(vocab_size, embed_dim, 128, num_class),
    "CNN": CNNTextClassifier(vocab_size, embed_dim, num_class),
    "Transformer": TransformerTextClassifier(vocab_size, embed_dim, num_class)
}

criterion = nn.CrossEntropyLoss()

for name, model in models.items():
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    print(f"\nTraining {name} model...")
    for epoch in range(3):
        train_loss, train_acc = train_epoch(model, train_dataloader, optimizer, criterion)
        print(f"Epoch {epoch+1}: Loss={train_loss:.4f}, Acc={train_acc:.4f}")