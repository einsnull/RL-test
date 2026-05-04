# ==========================================
# Actor-Critic DQN Docker 镜像
# 基于 PyTorch 官方镜像构建
# 用于运行强化学习 Actor-Critic 算法
# ==========================================

# 使用 PyTorch 官方镜像作为基础镜像
# 包含 CUDA 12.4 和 cuDNN 9，支持 GPU 加速
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

# ==========================================
# 环境变量配置
# ==========================================

# 禁用交互式提示，避免安装过程中的交互
ENV DEBIAN_FRONTEND=noninteractive

# 设置 Python 输出不缓冲，实时显示日志
ENV PYTHONUNBUFFERED=1

# 设置时区为上海（中国标准时间）
ENV TZ=Asia/Shanghai

# 设置工作目录
WORKDIR /workspace

# ==========================================
# 系统依赖安装
# ==========================================

# 更新 apt 并安装必要的系统工具
RUN apt-get update && apt-get install -y --no-install-recommends \
    # 基础工具
    wget \
    git \
    vim \
    curl \
    cmake \
    # OpenCV 所需的系统库
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxcb1 \
    libxcb-shm0 \
    # 图像格式库
    libpng16-16 \
    libjpeg-turbo8 \
    libjpeg8 \
    libtiff5 \
    # 构建工具
    build-essential \
    # 清理缓存以减小镜像体积
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# Python 环境配置
# ==========================================

# 配置 pip 使用清华镜像源，加速国内下载
RUN mkdir -p /root/.pip && \
    echo "[global]\n\
index-url = https://pypi.tuna.tsinghua.edu.cn/simple\n\
trusted-host = pypi.tuna.tsinghua.edu.cn" > /root/.pip/pip.conf

# 设置 CUDA 环境变量
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# ==========================================
# Python 包安装
# ==========================================

# 安装强化学习相关的 Python 包
RUN pip install --no-cache-dir \
    # OpenAI Gym：强化学习环境库
    gymnasium \
    # 经典 Gym 环境（如 CartPole）
    "gymnasium[classic-control]" \
    # NumPy：数值计算库
    numpy \
    # Matplotlib：绘图库，用于可视化训练结果
    matplotlib \
    # TensorBoard：训练日志可视化工具
    tensorboard \
    # Jupyter Lab：交互式开发环境
    jupyterlab \
    # Notebook：Jupyter 笔记本支持
    notebook \
    # OpenCV：图像处理库
    opencv-python-headless \
    # SciPy：科学计算库
    scipy \
    # Pandas：数据处理库
    pandas \
    # Seaborn：统计数据可视化
    seaborn \
    # TQDM：进度条显示
    tqdm \
    # Pillow：图像处理
    pillow

# ==========================================
# 环境验证
# ==========================================

# 验证 CUDA 和 PyTorch 环境
RUN nvcc --version && \
    echo "CUDA_HOME: ${CUDA_HOME}" && \
    python -c "import torch; print(f'PyTorch 版本: {torch.__version__}'); print(f'CUDA 可用: {torch.cuda.is_available()}'); print(f'CUDA 版本: {torch.version.cuda}')"

# ==========================================
# 工作目录设置
# ==========================================

# 设置默认工作目录为项目目录
WORKDIR /workspace/dqn

# 创建数据目录挂载点
RUN mkdir -p /workspace/data

# 暴露 Jupyter 和 TensorBoard 端口
EXPOSE 8888 6006

# 默认命令：启动 bash
CMD ["/bin/bash"]
