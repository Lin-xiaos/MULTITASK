import networkx as nx
import matplotlib.pyplot as plt
import torch

# 节点数量
num_text_nodes = 3  # 示例数量，实际替换为 text_vec.shape[0]
num_image_nodes = 3  # 示例数量，实际替换为 image_vec.shape[0]
num_audio_nodes = 3  # 示例数量，实际替换为 audio_vec.shape[0]

# 偏移量
image_offset = num_text_nodes
audio_offset = num_text_nodes + num_image_nodes

# 生成边的连接关系
text_edges = [(i, j) for i in range(num_text_nodes) for j in range(num_text_nodes)]
image_edges = [(i + image_offset, j + image_offset) for i in range(num_image_nodes) for j in range(num_image_nodes)]
audio_edges = [(i + audio_offset, j + audio_offset) for i in range(num_audio_nodes) for j in range(num_audio_nodes)]
text_to_image_edges = [(i, j + image_offset) for i in range(num_text_nodes) for j in range(num_image_nodes)]
text_to_audio_edges = [(i, j + audio_offset) for i in range(num_text_nodes) for j in range(num_audio_nodes)]
image_to_audio_edges = [(i + image_offset, j + audio_offset) for i in range(num_image_nodes) for j in range(num_audio_nodes)]

# 创建 networkx 图并添加节点和边
G = nx.Graph()
G.add_nodes_from(range(num_text_nodes + num_image_nodes + num_audio_nodes))

# 添加边
G.add_edges_from(text_edges + image_edges + audio_edges + text_to_image_edges + text_to_audio_edges + image_to_audio_edges)

# 设置权重
edge_weights = {}
for edge in G.edges:
    # 模拟权重：假设边的权重值随机或按需要分配
    edge_weights[edge] = torch.rand(1).item() if edge[0] != edge[1] else 1  # 权重为1的边不显示

# 创建图形
plt.figure(figsize=(8, 8))  # 增大图形尺寸
pos = nx.spring_layout(G, seed=40)  # 使用 spring layout 让图形布局更紧凑

# 设置节点大小和颜色
node_sizes = [800 if i < num_text_nodes else 1200 if i < audio_offset else 1000 for i in G.nodes]

node_colors = []
for i in G.nodes:
    if i < num_text_nodes:  # 文本节点
        node_colors.append("#9DC3E6" if i % 2 == 0 else "#DEEBF7")  # 局部和全局两种颜色
    elif i < audio_offset:  # 图像节点
        node_colors.append("#9FBA95" if (i - image_offset) % 2 == 0 else "#E4ECE1")
    else:  # 音频节点
        node_colors.append("#E7E8F0" if (i - audio_offset) % 2 == 0 else "#AFB0D0")

# 绘制节点和边
nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, edgecolors='black')
nx.draw_networkx_edges(G, pos, edge_color="black", width=1)

# 设置节点标签
# 设置简化的节点标签
labels = {i: 'T' for i in range(num_text_nodes)}  # 文本节点标记为 'T'
labels.update({i + image_offset: 'V' for i in range(num_image_nodes)})  # 图像节点标记为 'V'
labels.update({i + audio_offset: 'A' for i in range(num_audio_nodes)})  # 音频节点标记为 'A'

# 绘制简化的节点标签
nx.draw_networkx_labels(G, pos, labels, font_size=10)  # 字体大小可调整


# 绘制权重
edge_labels = {edge: f'{edge_weights[edge]:.2f}' for edge in G.edges if edge_weights[edge] != 1}  # 只显示权重大于1的
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8, font_color="#333")

# 移除坐标轴并保存图片
plt.axis("off")
plt.savefig("heterogeneous_graph_with_weights.png", format="png", dpi=300, transparent=True, bbox_inches='tight')  # 保存为白底图
plt.show()
