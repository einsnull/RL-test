#!/bin/bash
# ==========================================
# dev_start.sh - 启动 Actor-Critic DQN Docker 容器
# 
# 功能说明：
#   - 检查 Docker 和 NVIDIA Docker 环境
#   - 创建必要的数据目录
#   - 构建 Docker 镜像（如不存在）
#   - 创建并启动容器（后台模式）
#   - 不进入容器，仅创建
#
# 使用方法：
#   ./dev_start.sh
#
# 进入容器：
#   ./dev_into.sh
# ==========================================

set -e

# ==========================================
# 配置参数
# ==========================================

# Docker 镜像名称
IMAGE_NAME="dqn-pytorch:latest"

# Docker 容器名称
CONTAINER_NAME="dqn-container"

# 项目目录（脚本所在目录）
PROJECT_DIR="$(pwd)"

# 主机数据目录（用于持久化存储）
HOST_DATA_DIR="${PROJECT_DIR}/data"

# 强制使用当前目录（避免软链接问题）
PROJECT_DIR="/storage/RL"

# ==========================================
# 颜色输出定义
# ==========================================

RED='\033[0;31m'      # 红色 - 错误
GREEN='\033[0;32m'    # 绿色 - 成功
YELLOW='\033[1;33m'   # 黄色 - 警告
BLUE='\033[0;34m'     # 蓝色 - 信息
NC='\033[0m'          # 无颜色

# ==========================================
# 打印函数
# ==========================================

print_info() {
    echo -e "${BLUE}[信息]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[成功]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[警告]${NC} $1"
}

print_error() {
    echo -e "${RED}[错误]${NC} $1"
}

# ==========================================
# 环境检查函数
# ==========================================

# 检查 Docker 是否已安装
check_docker() {
    if ! command -v docker &> /dev/null; then
        print_error "Docker 未安装，请先安装 Docker"
        exit 1
    fi
    print_success "Docker 已安装"
}

# 检查 NVIDIA Docker 运行时（用于 GPU 支持）
check_nvidia_docker() {
    if ! docker info | grep -q "Runtimes:.*nvidia"; then
        print_warning "未检测到 NVIDIA Docker 运行时"
        print_warning "如需使用 GPU，请安装 nvidia-docker2"
        echo ""
        echo "安装方法："
        echo "  Ubuntu/Debian:"
        echo "    sudo apt-get install nvidia-docker2"
        echo "    sudo systemctl restart docker"
        echo ""
        USE_GPU="false"
    else
        USE_GPU="true"
        print_success "检测到 NVIDIA Docker 运行时，GPU 支持已启用"
    fi
}

# ==========================================
# 目录管理函数
# ==========================================

# 创建必要的目录结构
create_directories() {
    # 创建主机数据目录
    mkdir -p "$HOST_DATA_DIR"
    print_success "主机数据目录: $HOST_DATA_DIR"
    
    # 创建子目录用于存储模型、日志和结果
    mkdir -p "$HOST_DATA_DIR/models"      # 存储训练好的模型
    mkdir -p "$HOST_DATA_DIR/logs"        # 存储训练日志
    mkdir -p "$HOST_DATA_DIR/results"     # 存储训练结果和图表
    mkdir -p "$HOST_DATA_DIR/checkpoints" # 存储训练检查点
    print_success "创建子目录: models, logs, results, checkpoints"
}

# ==========================================
# 容器管理函数
# ==========================================

# 检查是否已存在同名容器
check_existing_container() {
    # 检查容器是否存在（运行中或已停止）
    if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        # 检查容器是否正在运行
        if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
            print_info "容器 '$CONTAINER_NAME' 已在运行中"
            print_info "使用 ./dev_into.sh 进入容器"
            exit 0
        else
            # 容器存在但已停止，启动它
            print_warning "容器 '$CONTAINER_NAME' 存在但已停止"
            print_info "正在启动容器..."
            docker start "$CONTAINER_NAME"
            print_success "容器已启动"
            print_info "使用 ./dev_into.sh 进入容器"
            exit 0
        fi
    fi
}

# 检查 Docker 镜像是否存在
check_image() {
    if ! docker image inspect "$IMAGE_NAME" &> /dev/null; then
        print_warning "镜像 '$IMAGE_NAME' 不存在"
        print_info "正在构建 Docker 镜像..."
        docker build -t "$IMAGE_NAME" .
        print_success "镜像构建完成"
    else
        print_success "镜像 '$IMAGE_NAME' 已存在"
    fi
}

# 启动新容器（后台模式）
start_container() {
    print_info "正在启动 Actor-Critic DQN Docker 容器（后台模式）..."

    # Docker run 基础命令（后台运行）
    DOCKER_RUN_CMD="docker run -itd"

    # 设置容器名称
    DOCKER_RUN_CMD="$DOCKER_RUN_CMD --name $CONTAINER_NAME"

    # GPU 支持
    if [ "$USE_GPU" = "true" ]; then
        DOCKER_RUN_CMD="$DOCKER_RUN_CMD --gpus all"
        print_info "GPU 支持已启用"
    fi

    # 共享内存大小（用于 PyTorch 多进程）
    DOCKER_RUN_CMD="$DOCKER_RUN_CMD --shm-size=16gb"

    # 目录挂载
    # - 项目代码挂载到 /workspace/dqn
    # - 数据目录挂载到 /workspace/data
    DOCKER_RUN_CMD="$DOCKER_RUN_CMD \
        -v $PROJECT_DIR:/workspace/dqn \
        -v ${HOST_DATA_DIR}:/workspace/data"

    # 端口映射
    # - 8888: Jupyter Lab
    # - 6006: TensorBoard
    DOCKER_RUN_CMD="$DOCKER_RUN_CMD -p 8888:8888 -p 6006:6006"

    # 环境变量
    DOCKER_RUN_CMD="$DOCKER_RUN_CMD \
        -e PYTHONUNBUFFERED=1 \
        -e CUDA_VISIBLE_DEVICES=0"

    # 添加镜像名称和默认命令
    DOCKER_RUN_CMD="$DOCKER_RUN_CMD $IMAGE_NAME /bin/bash"

    # 打印启动信息
    echo ""
    print_info "启动命令:"
    echo "$DOCKER_RUN_CMD"
    echo ""
    print_info "容器配置:"
    echo "  - 容器名称: $CONTAINER_NAME"
    echo "  - 镜像名称: $IMAGE_NAME"
    echo "  - GPU 支持: $USE_GPU"
    echo "  - 共享内存: 16GB"
    echo "  - 端口映射: 8888 (Jupyter), 6006 (TensorBoard)"
    echo ""
    print_info "目录挂载:"
    echo "  - 项目代码: $PROJECT_DIR -> /workspace/dqn"
    echo "  - 数据目录: ${HOST_DATA_DIR} -> /workspace/data"
    echo ""
    print_info "数据目录结构:"
    echo "  ${HOST_DATA_DIR}/"
    echo "  ├── models/      # 训练好的模型"
    echo "  ├── logs/        # 训练日志"
    echo "  ├── results/     # 训练结果和图表"
    echo "  └── checkpoints/ # 训练检查点"
    echo ""

    # 执行启动命令
    eval "$DOCKER_RUN_CMD"

    echo ""
    print_success "容器 '$CONTAINER_NAME' 已在后台启动"
    echo ""
    print_info "进入容器，请运行:"
    echo "  ./dev_into.sh"
    echo ""
    print_info "查看容器状态:"
    echo "  docker ps"
    echo ""
    print_info "查看容器日志:"
    echo "  docker logs $CONTAINER_NAME"
    echo ""
}

# ==========================================
# 主函数
# ==========================================

main() {
    echo "========================================="
    echo "   Actor-Critic DQN Docker 容器启动脚本"
    echo "   （仅创建容器，不进入）"
    echo "========================================="
    echo ""

    # 执行各项检查和启动步骤
    check_docker
    check_nvidia_docker
    create_directories
    check_image
    check_existing_container

    # 如果没有退出，则启动新容器
    start_container
}

# 运行主函数
main
