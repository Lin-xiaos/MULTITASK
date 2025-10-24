import transformers
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import re
from transformers import AutoModel, AutoTokenizer


def text_preprocessing(text):
    """
    - Remove entity mentions (eg. '@united')
    - Correct errors (eg. '&amp;' to '&')
    @param    text (str): a string to be processed.
    @return   text (Str): the processed string.
    """
    # Remove '@name'
    text = re.sub(r'(@.*?)[\s]', ' ', text)

    # Replace '&amp;' with '&'
    text = re.sub(r'&amp;', '&', text)

    # Remove trailing whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # removes links
    text = re.sub(r'(?P<url>https?://[^\s]+)', r'', text)

    # remove @usernames
    text = re.sub(r"\@(\w+)", "", text)

    # remove # from #tags
    text = text.replace('#', '')

    return text


class TextDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        text = self.df['text_corrected'][idx]
        unique_id = self.df['image_name'][idx].split(".")[0]

        encoded_sent = self.tokenizer(
            text=text_preprocessing(str(text)),
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            return_attention_mask=True,
            truncation=True
        )

        input_ids = encoded_sent["input_ids"]
        attention_mask = encoded_sent["attention_mask"]

        # Convert lists to tensors
        input_ids = torch.tensor(input_ids)
        attention_mask = torch.tensor(attention_mask)

        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'unique_id': unique_id}


def store_data(model, device, df, dataset, store_dir):
    lengths = []
    model.eval()

    for idx in tqdm(range(len(df))):
        sample = dataset.__getitem__(idx)

        input_ids = sample['input_ids'].unsqueeze(0).to(device)
        attention_mask = sample['attention_mask'].unsqueeze(0).to(device)

        unique_id = sample['unique_id']
        num_tokens = attention_mask.sum().detach().cpu().item()

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask)

        token_features = out.last_hidden_state[:, 1:num_tokens, :].unsqueeze(0).detach().cpu().squeeze(0).numpy()
        token_features = token_features.squeeze(0)

        filename = f'{root_dir}{store_dir}{unique_id}.npy'
        np.save(filename, token_features)

        lengths.append(num_tokens)

        out_cls = out.last_hidden_state[:, 0, :].unsqueeze(0).detach().cpu().squeeze(0).numpy()
        filename = f'{root_dir}{store_dir}{unique_id}_full_text.npy'
        np.save(filename, out_cls)

    return lengths


if __name__ == '__main__':
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    root_dir = "/home/zxl/MultiTask classification/"

    train_csv_name = "data/train2.csv"
    test_csv_name = "data/test2.csv"
    dev_csv_name = "data/dev2.csv"

    # Loading Llama-3 model and tokenizer from HuggingFace
    model_name = "/home/zxl/MultiTask classification/proposed/deepseek-llm-7b-chat/"
    # model_name = "/home/zxl/MultiTask classification/proposed/Qwen2.5-7B-Instruct/"
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.float16
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    store_dir = "proposed/test2/LargeModel/memotion/textfeature2/"

    # Create graph data for training set
    df_train = pd.read_csv(f'{root_dir}{train_csv_name}', encoding='latin')
    train_dataset = TextDataset(df_train, tokenizer)
    lengths = store_data(model, device, df_train, train_dataset, store_dir)

    # Create graph data for testing set
    df_test = pd.read_csv(f'{root_dir}{test_csv_name}', encoding='latin')
    test_dataset = TextDataset(df_test, tokenizer)
    lengths = store_data(model, device, df_test, test_dataset, store_dir)

    # Create graph data for valid set
    df_dev = pd.read_csv(f'{root_dir}{dev_csv_name}', encoding='latin')
    dev_dataset = TextDataset(df_dev, tokenizer)
    lengths = store_data(model, device, df_dev, dev_dataset, store_dir)