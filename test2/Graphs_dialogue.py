## importing libraries
import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import torch.nn as nn
from PIL import Image
from tqdm.auto import tqdm
import pickle
import csv
import math
import os
from transformers import ViTImageProcessor, ViTModel
import matplotlib.pyplot as plt
import random
from PIL import Image, ImageDraw
from transformers import BertTokenizer, BertModel
from scipy.interpolate import interp1d
import re
import transformers


class SentenceLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(SentenceLSTM, self).__init__()
        # LSTM layer
        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True)

    def forward(self, sentence_features):

        # Pass the sentence features through the LSTM
        lstm_out, _ = self.lstm(sentence_features)  # lstm_out shape: (batch_size, seq_len, hidden_size)

        return lstm_out


lstm_model = SentenceLSTM(768, 768, 2)


def readcsv(fileName):
    '''
    将所有对话的目标语句、上下文语句、讽刺标签、情感标签、情绪标签都集合到uttDict中
    目标语句和上下文语句都在utterance list中，以对话的时间顺序展开，最后是目标语句
    现在返回的utterance是所有的utt，最多的语句是12句，最少的语句是2句
    '''
    with open(fileName, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        uttNameList = []
        # context = np.array()
        for i in reader:
            if i[0] != '':
                uttNameList.append(i[0])
        uttNameList = list(set(uttNameList))
        uttNameList.remove("KEY")
        uttDict = {}
        for name in uttNameList:
            uttDict[name] = {}
            uttDict[name]['utterance'] = []
            uttDict[name]['sarcasm-label'] = []
            uttDict[name]['sentiment-label'] = []
            uttDict[name]['emotion-label'] = []
            uttDict[name]['utt-number'] = ''

    with open(fileName, 'r', encoding='utf-8') as f1:
        reader = csv.reader(f1)
        for item in reader:
            if item[0] == 'KEY' or item[0] == '':
                continue
            uttDict[item[0]]['sarcasm-label'] = (item[4])
            uttDict[item[0]]['sentiment-label'].append(item[5])
            uttDict[item[0]]['emotion-label'].append(item[7])
            uttDict[item[0]]['utterance'].append(item[2])
            uttDict[item[0]]['utt-number'] = item[0]
    return uttDict, uttNameList


def processUttDict(uttDict):
    '''
    将生成的dict中的utterance的范围缩小到3 即两条上下文和一条目标语句
    如果对话语句不够的话在最前面补充一个空字符串
    如果对话语句多于3条的话，将多余的按照距离目标语句更远的上下文语句越先删除的顺序进行删除
    '''
    for key in uttDict.keys():
        lenUtt = len(uttDict[key]['utterance'])
        if lenUtt == 2:
            uttDict[key]['utterance'].insert(0, '')
            uttDict[key]['utterance'].insert(0, '')
        elif lenUtt > 4:
            uttDict[key]['utterance'] = uttDict[key]['utterance'][-4:]
        elif lenUtt == 3:
            uttDict[key]['utterance'].insert(0, '')
        else:
            continue
    # minLenUtt = min(len(uttDict[key]['utterance']) for key in uttDict.keys())
    # print('processUttDict-minLenUtt:', minLenUtt)
    return uttDict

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

def extract_dialogue_features(text, tokenizer, model, device):
    # 计算每个文本的 token 数量
    lengths = [len(tokenizer.encode(data, truncation=False)) for data in text]


    inputs = tokenizer(str(text), max_length=128,
            truncation=True,
            return_tensors='pt',
            padding='max_length')

    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    num_tokens = attention_mask.sum().cpu().item()

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask)

    out_tokens = out.last_hidden_state[:, 1:num_tokens, :].cpu().detach().numpy()  # token vectors
    # print(out_tokens.shape)
    # output = lstm_model(torch.tensor(out_tokens).float()).cpu().detach().numpy()

    # Save semantic/whole text representation
    out_cls = out.last_hidden_state[:, 0, :].cpu().detach().numpy()  # cls vector
    # print(out_cls.shape)
    return out_cls


def extract_text_features(text, tokenizer, model, device):
    # 计算每个文本的 token 数量
    lengths = [len(tokenizer.encode(data, truncation=False)) for data in text]

    inputs = tokenizer(text_preprocessing(str(text)), max_length=34,
            truncation=True,
            return_tensors='pt',
            padding='max_length')

    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    num_tokens = attention_mask.sum().cpu().item()

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask)

    out_tokens = out.last_hidden_state[:, 1:num_tokens, :].cpu().detach().numpy()  # token vectors

    # Save semantic/whole text representation
    out_cls = out.last_hidden_state[:, 0, :].cpu().detach().numpy()  # cls vector
    # print(out_cls.shape)

    return out_tokens, out_cls


def save_text_features(uttDict, datatye):
    tokenizer = BertTokenizer.from_pretrained("/home/zxl/MultiTask classification/MultiTask-Classfication/bert-base-uncased/")
    model = BertModel.from_pretrained("/home/zxl/MultiTask classification/MultiTask-Classfication/bert-base-uncased/").to(device)
    model.eval()

    for uttName, uttData in uttDict.items():
        text_list = uttData['utterance']
        features = extract_dialogue_features(text_list, tokenizer, model, device)

        rootPath = f"/home/zxl/MultiTask classification/proposed/test2/textFeature/{datatye}/{uttName}"
        os.makedirs(rootPath, exist_ok=True)
        savePath_feature = f"{rootPath}/full_text_feature.npy"
        np.save(savePath_feature, features)
        # savePath_token = f"{rootPath}/full_token_feature.npy"
        # np.save(savePath_token, token)

        for i, text in enumerate(text_list):
            tokens, feature = extract_text_features(text, tokenizer, model, device)
            savePath_feature = f"{rootPath}/feature_{i}.npy"
            savePath_token = f"{rootPath}/token_{i}.npy"

            np.save(savePath_feature, feature)
            np.save(savePath_token, tokens)

def store_features(od_model, processor, feature_model, datatye):
    if datatye == 'train':
        datafile = '/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-train.csv'  # 600
        length = 500
    elif datatye == 'dev':
        datafile = '/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-dev.csv'  # 40
        length = 90
    elif datatye == 'test':
        datafile = '/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-test.csv'  # 50
        length = 100
    uttDict, uttNameList = readcsv(datafile)
    # uttDict = processUttDict(uttDict)
    save_text_features(uttDict, datatye)
    uttList = list(uttDict.values())
    frameNumbers = 4
    avgPool = nn.AvgPool3d((270, 2, 2), stride=(43, 1, 1))
    avgPoolFlatten = nn.Flatten(start_dim=-2)

    image_transform = transforms.Compose(
        [
            transforms.Resize(size=(224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
    )

    for index in range(length):
        uttName = uttList[index]['utt-number']
        text = list(uttList[index]['utterance'])
        print('uttName:', uttName)

        '''
        process the image feature
        '''
        video_path = "/home/zxl/MultiTask classification/MultiTask-Classfication/context_final/" + uttName + ".mp4"
        frame_output_dir1 = "/home/zxl/MultiTask classification/MultiTask-Classfication/context/" + uttName
        frame_output_dir2 = "/home/zxl/MultiTask classification/MultiTask-Classfication/utterances/" + uttName
        frameFile1 = os.listdir(frame_output_dir1)
        frameFile2 = os.listdir(frame_output_dir2)
        numFrames1 = len(frameFile1)
        numFrames2 = len(frameFile2)
        sampleSeq1 = np.linspace(1, numFrames1, num=len(text)-1)
        sampleSeq2 = np.linspace(1, numFrames2, num=1)
        sampleSeq1 = [math.floor(seq) for seq in sampleSeq1]
        sampleSeq2 = [math.floor(seq) for seq in sampleSeq2]

        def generateFrameName(sampleSeq):
            result = []
            for seq in sampleSeq:
                name = f"{seq:05d}.jpg"
                result.append(name)
            return result

        frameNames1 = generateFrameName(sampleSeq1)
        frameNames2 = generateFrameName(sampleSeq2)
        featureList = []
        for j, frame in enumerate(frameNames1):
            img_path = os.path.join(frame_output_dir1, frame)
            img = Image.open(img_path).convert('RGB')

            # Process the whole image using BEiT
            inputs = processor(images=img, return_tensors="pt").to(device)

            with torch.no_grad():
                feature = feature_model(**inputs)

            ## Find features for the whole image
            feature = feature.last_hidden_state[:, 0].cpu().numpy()

            filename = "/home/zxl/MultiTask classification/proposed/test2/imageFeature/" + datatye + "/" + uttName
            os.makedirs(filename, exist_ok=True)

            savePath = f"{filename}/{j}_full.npy"
            np.save(savePath, feature)

            featureList.append(feature)

            image_t = image_transform(img).to(device)
            image_t = image_t.unsqueeze(0)  # add a batch dimension
            image_t = image_t[:, :3, :, :]

            with torch.no_grad():
                outputs = od_model(image_t)

            image_features = []

            for i in range(len(outputs[0]['boxes'])):
                box = outputs[0]['boxes'][i]

                ## create a cropped image
                x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                cropped_image = img.convert("RGB").crop((x1, y1, x2, y2))

                ## Transform the cropped image
                transformed_image = image_transform(cropped_image).unsqueeze(0)
                transformed_image = transformed_image.to(device)
                transformed_image = transformed_image[:, :3, :, :]

                ## Find feature for each object
                # with torch.no_grad():
                #     feature = feature_model(transformed_image)
                # Process the cropped image using BEiT
                inputs = processor(images=cropped_image, return_tensors="pt").to(device)

                with torch.no_grad():
                    feature = feature_model(**inputs)
                feature = feature.last_hidden_state[:, 0]

                image_features.append(feature.detach().cpu().numpy())


            ### Store object level representations
            try:
                image_features = np.concatenate(image_features, axis=0)
            except:
                print("Image name:", img_path)
                continue

            savePath_box = f"{filename}/{j}.npy"
            np.save(savePath_box, image_features)

        for frame in frameNames2:
            img_path = os.path.join(frame_output_dir2, frame)
            img = Image.open(img_path).convert('RGB')

            # Process the whole image using BEiT
            inputs = processor(images=img, return_tensors="pt").to(device)

            with torch.no_grad():
                feature = feature_model(**inputs)

            ## Find features for the whole image
            feature = feature.last_hidden_state[:, 0].detach().cpu().numpy()

            filename = "/home/zxl/MultiTask classification/proposed/test2/imageFeature/" + datatye + "/" + uttName
            os.makedirs(filename, exist_ok=True)

            savePath = f"{filename}/3_full.npy"
            np.save(savePath, feature)

            featureList.append(feature)

            image_t = image_transform(img).to(device)
            image_t = image_t.unsqueeze(0)  # add a batch dimension
            image_t = image_t[:, :3, :, :]

            with torch.no_grad():
                outputs = od_model(image_t)

            image_features = []

            for i in range(len(outputs[0]['boxes'])):
                box = outputs[0]['boxes'][i]

                ## create a cropped image
                x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                cropped_image = img.convert("RGB").crop((x1, y1, x2, y2))

                ## Transform the cropped image
                transformed_image = image_transform(cropped_image).unsqueeze(0)
                transformed_image = transformed_image.to(device)
                transformed_image = transformed_image[:, :3, :, :]

                ## Find feature for each object
                # with torch.no_grad():
                #     feature = feature_model(transformed_image)
                # Process the cropped image using BEiT
                inputs = processor(images=cropped_image, return_tensors="pt").to(device)

                with torch.no_grad():
                    feature = feature_model(**inputs)
                feature = feature.last_hidden_state[:, 0]

                image_features.append(feature.detach().cpu().numpy())

            ### Store object level representations
            try:
                image_features = np.concatenate(image_features, axis=0)
            except:
                print("Image name:", img_path)
                continue

            savePath_box = f"{filename}/3.npy"
            np.save(savePath_box, image_features)


        '''
        process the audio feature
        '''
        WavPath = "/home/zxl/MultiTask classification/data/audio_features.p"

        # 加载音频特征的 .p 文件
        with open(WavPath, "rb") as f:
            combinedWav = pickle.load(f, encoding='latin')

        # 找到所有特征的最大长度
        max_length = max(features.shape[1] for features in combinedWav.values())

        # 处理音频特征
        for uttName, features in combinedWav.items():
            # 将最后一列提取为目标音频特征，其余列作为上下文音频特征
            contextWav = features

            # 填充较短的特征到最大长度
            if contextWav.shape[1] < max_length:
                padding = np.zeros((contextWav.shape[0], max_length - contextWav.shape[1]))
                contextWav = np.hstack((contextWav, padding))

            # 将 NumPy 数组转换为 PyTorch Tensor
            # targetWav = torch.tensor(targetWav)  # 将 targetWav 移动到正确的设备上
            contextWav = torch.tensor(contextWav)  # 将 contextWav 移动到正确的设备上

            # # 处理目标音频特征
            # with torch.no_grad():
            #     tAudioFeature = torch.unsqueeze(torch.mean(targetWav, dim=0), dim=0)
            #     tAudioFeature = tAudioFeature.cpu().detach().numpy()  # 将 Tensor 转换为 NumPy 数组
            #     # 确保保存的特征是 1D 或 2D 数组
            #     if tAudioFeature.ndim == 0:
            #         tAudioFeature = np.array([tAudioFeature])
            #         tAudioFeature = np.expand_dims(tAudioFeature, axis=1)
            #
            # 处理上下文音频特征
            with torch.no_grad():
                midShape = contextWav.shape[0]
                more = midShape % 4
                midShape -= more
                contextWav, _ = torch.split(contextWav, [midShape, more], dim=0)
                chunkList = torch.chunk(contextWav, chunks=4, dim=0)
                chunkList = [torch.unsqueeze(torch.mean(tmp, dim=0), dim=0) for tmp in chunkList]
                cAudioFeature = torch.cat(chunkList, dim=0)
                cAudioFeature = cAudioFeature.cpu().detach().numpy()  # 将 Tensor 转换为 NumPy 数组

            # 将 cAudioFeature 的每个切片映射到期望的维度 [4, 128]
            target_dim = 768
            cAudioFeature_resized = np.zeros((cAudioFeature.shape[0], target_dim))

            for i in range(cAudioFeature.shape[0]):
                x = np.linspace(0, 1, cAudioFeature.shape[1])
                f = interp1d(x, cAudioFeature[i, :], kind='linear')
                x_new = np.linspace(0, 1, target_dim)
                cAudioFeature_resized[i, :] = f(x_new)

            # print(cAudioFeature_resized.shape)
            context_dir = "/home/zxl/MultiTask classification/proposed/test2/AudioFeature/" + datatye + "/" + uttName
            # target_dir = f"/home/zxl/MultiTask classification/MultiTask-Classfication/audioFeature/{datatye}/target/{uttName}"

            os.makedirs(os.path.dirname(context_dir), exist_ok=True)
            # os.makedirs(os.path.dirname(target_dir), exist_ok=True)

            np.savetxt(context_dir, cAudioFeature_resized, fmt="%f", delimiter=",")
        # np.savetxt(target_dir, tAudioFeature, fmt="%f", delimiter=",")
    return


# def testLoad(imageName, taudioName, caudioName):
#     image = np.load(imageName)
#     print(image)
#     taudio = np.load(taudioName)
#     print(taudio)
#     caudio = np.load(caudioName)
#     print(caudio)
#     return


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ## Base directory for the data
    # root_dir = "/home/zxl/MultiTask classification/"

    ## File locations
    # train_csv_name = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-train.csv"
    # test_csv_name = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-test.csv"
    # dev_csv_name = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-dev.csv"
    ## Load object detection model
    fatser_rcnn = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)

    ## Set the transforms for the images
    image_transform = transforms.Compose(
        [
            transforms.Resize(size=(224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
    )
    fatser_rcnn.eval().to(device)

    processor = ViTImageProcessor.from_pretrained("/home/zxl/MultiTask classification/proposed/vit-base-patch16-224/")
    model = ViTModel.from_pretrained("/home/zxl/MultiTask classification/proposed/vit-base-patch16-224/")
    model.eval().to(device)
    #
    # ## Directory to store the node embeddings for each post
    # store_dir = "proposed/test2/large-model/mustard/textfeature/"


    store_features(fatser_rcnn, processor, model, 'train')
    store_features(fatser_rcnn, processor, model, 'test')
    store_features(fatser_rcnn, processor, model, 'dev')
    #     # testLoad()



#
# if __name__ == '__main__':
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
#     ## Load object detection model
#     fatser_rcnn = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
#
#     ## Set the transforms for the images
#     image_transform = transforms.Compose(
#         [
#             transforms.Resize(size=(224, 224)),
#             transforms.ToTensor(),
#             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
#         ]
#     )
#     fatser_rcnn.eval().to(device)
#
#     ## Load the model for feature representations
#     processor = ViTImageProcessor.from_pretrained("/home/zxl/MultiTask classification/proposed/vit-base-patch16-224/")
#     model = ViTModel.from_pretrained("/home/zxl/MultiTask classification/proposed/vit-base-patch16-224/")
#     model.eval().to(device)
#
#     ## Base directory for the data
#     root_dir = "/home/zxl/MultiTask classification/"
#
#     ## Directory location for train and test images
#     # images_train = "data/memotion_dataset_7k/images/"
#     image = "MultiTask-Classfication/context/"
#     # images_test = ""
#
#     ## Create a list of names for the images
#     images_list = os.listdir(f'{root_dir}{image}')
#     # images_list_test = os.listdir(f'{root_dir}{images_test}')
#
#     ## Directory to store the node embeddings for each image
#     store_dir = "proposed/test2/large-model/mustard/imagefeature/"
#
#     ## File locations
#     train_csv_name = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-train.csv"
#     test_csv_name = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-test.csv"
#     dev_csv_name = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-dev.csv"
#
#     uttDict_train, uttNameList_train = readcsv(train_csv_name)
#     ## store graph data for training images
#     lengths = store_features(fatser_rcnn, processor, model, uttNameList_train, uttDict_train, root_dir, image, store_dir)
#     print(len(lengths))
#
#     uttDict_test, uttNameList_test = readcsv(test_csv_name)
#     lengths = store_features(fatser_rcnn, processor, model, uttNameList_test, uttDict_test, root_dir, image, store_dir)
#     print(len(lengths))
#
#     uttDict_dev, uttNameList_dev = readcsv(dev_csv_name)
#     lengths = store_features(fatser_rcnn, processor, model, uttNameList_dev, uttDict_dev, root_dir, image, store_dir)
#     print(len(lengths))
