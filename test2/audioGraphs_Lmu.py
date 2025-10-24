## importing libraries
import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
from tqdm.auto import tqdm
import csv
import pandas as pd
import os
from transformers import ViTImageProcessor, ViTModel
import matplotlib.pyplot as plt
import random
from PIL import Image, ImageDraw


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
            uttDict[item[0]]['sarcasm-label'].append(item[4])
            uttDict[item[0]]['sentiment-label'].append(item[5])
            uttDict[item[0]]['emotion-label'].append(item[7])
            uttDict[item[0]]['utterance'].append(item[2])
            uttDict[item[0]]['utt-number'] = item[0]
    return uttDict, uttNameList


def store_features(datatye, root_dir, store_dir, audio_vec_dir):
    datatye = datatye
    if datatye == 'train':
        datafile = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-train.csv"
    elif datatye == 'dev':
        datafile = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-dev.csv"
    elif datatye == 'test':
        datafile = "/home/zxl/MultiTask classification/M2Seq2Seq-master/mustard-dataset-test.csv"

    uttDict, uttNameList = readcsv(datafile)
    uttList = list(uttDict.values())
    for idx in range(len(uttNameList)):
        uttName = uttNameList[idx]
        text = list(uttDict[uttName]['utterance'])
        # print(text)
        # print('uttName:', uttName)
        # print(len(text))
        filename_audio = f'{root_dir}{audio_vec_dir}' + datatye + '/' + uttName
        audio_vec = np.loadtxt(
            filename_audio,
            dtype=float,
            delimiter=",")
        num_sentences = len(text)  # 对话中的句子数量
        audio_len = audio_vec.shape[0]  # 音频特征的总长度

        # 计算每个句子大致的音频特征长度
        audio_per_sentence = audio_len // num_sentences
        remaining = audio_len % num_sentences

        # 计算每个句子对应的音频特征的起始和结束位置
        audio_slices = []
        start = 0
        for i in range(num_sentences):
            length = audio_per_sentence + (1 if i < remaining else 0)
            end = start + length
            audio_slices.append((start, end))
            start = end

        # 根据每个句子的起始和结束位置进行切片
        sliced_audio_vecs = []
        for i, (start, end) in enumerate(audio_slices):
            sliced_audio_vec = audio_vec[start:end]
            sliced_audio_vecs.append(sliced_audio_vec)

        # 保存每个句子的音频特征到文件中
        for i, sliced_audio_vec in enumerate(sliced_audio_vecs):
            filename = f'{root_dir}{store_dir}{uttName}_{i}.npy'
            np.save(filename, sliced_audio_vec)  # 保存音频特征
            print(f"Saved sliced audio features for sentence {i} to {filename}")

        '''
        process the image feature
        '''
root_dir = "/home/zxl/MultiTask classification/"
store_dir = "proposed/test2/large-model/mustard/audiofeature/"
audio_vec_dir = "proposed/test2/AudioFeature/"
store_features('train', root_dir, store_dir, audio_vec_dir)
store_features('test', root_dir, store_dir, audio_vec_dir)
store_features('dev', root_dir, store_dir, audio_vec_dir)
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
