# import os
# import subprocess
# import librosa
# import librosa.display
# import numpy as np
# import matplotlib.pyplot as plt
#
#
# def extract_audio(video_path, audio_path):
#     """
#     从视频文件中提取音频并保存为 WAV 文件
#     """
#     try:
#         # 确保路径格式兼容
#         video_path = f'"{video_path}"'
#         audio_path = f'"{audio_path}"'
#
#         command = f'ffmpeg -i {video_path} -vn -acodec pcm_s16le -ar 44100 -ac 2 {audio_path} -y'
#         subprocess.run(command, shell=True, check=True)
#         print(f"✅ 音频提取成功：{audio_path}")
#     except subprocess.CalledProcessError as e:
#         print(f"❌ 提取音频失败: {e}")
#
#
# def plot_waveform(audio_path, output_image):
#     """
#     读取音频文件并绘制美观的波形图
#     """
#     try:
#         # 加载音频
#         y, sr = librosa.load(audio_path, sr=None)
#
#         # 创建画布
#         plt.figure(figsize=(12, 5), dpi=300)
#
#         # 颜色渐变波形
#         times = librosa.times_like(y, sr=sr)  # 计算时间轴
#         plt.fill_between(times, y, color='#E2A8A0', alpha=0.6)
#
#         # 添加细节优化
#         plt.xlabel('Time (s)', fontsize=12, fontweight='bold')
#         plt.ylabel('Amplitude', fontsize=12, fontweight='bold')
#         plt.title('Audio Waveform', fontsize=14, fontweight='bold')
#
#         # 去除网格线
#         plt.grid(False)
#
#         # 保存并显示
#         # plt.savefig(output_image, bbox_inches='tight')  # 保存图像
#         plt.show()
#         print(f"✅ 波形图已保存至 {output_image}")
#
#     except Exception as e:
#         print(f"❌ 生成波形图失败: {e}")
#
#
# if __name__ == "__main__":
#     video_file = "/home/zxl/MultiTask classification/MultiTask-Classfication/utterances_final/2_541.mp4"
#     audio_file = "output_audio.wav"
#     waveform_image = "waveform.png"
#
#     # 1. 提取音频
#     extract_audio(video_file, audio_file)
#
#     # 2. 生成美观波形图
#     plot_waveform(audio_file, waveform_image)


import spacy
from spacy import displacy
from pathlib import Path

# 加载英语模型
nlp = spacy.load("en_core_web_sm")

# 句子
sentence = "Go over to her. She's not with anyone."

# 解析文本
doc = nlp(sentence)

# 生成 SVG 并保存
svg = displacy.render(doc, style="dep")  # 这里去掉 format="svg"
output_path = Path("dependency_tree.svg")
output_path.write_text(svg, encoding="utf-8")

print("✅ 依存关系图已成功保存为 dependency_tree.svg")
