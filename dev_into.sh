#!/bin/bash
# ==========================================
# dev_into.sh - 进入 Actor-Critic DQN Docker 容器
#
# 功能说明：
#   - 检查容器是否存在
#   - 检查容器是否运行，如未运行则启动
#   - 进入容器的交互式 bash 环境
#
# 使用方法：
#   ./dev_into.sh
#
# 前置条件：
#   必须先运行 ./dev_start.sh 创建容器
# ==========================================

set -e

# ==========================================
# 配置参数
# ==========================================

# Docker 容器名称
CONTAINER_NAME="dqn-container"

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
# 容器检查函数
# ==========================================

# 检查容器是否存在
check_container_exists() {
    if ! docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        print_error "容器 '$CONTAINER_NAME' 不存在"
        print_info "请先创建容器: ./dev_start.sh"
        exit 1
    fi
}

# 检查容器是否正在运行
check_container_running() {
    if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        print_warning "容器 '$CONTAINER_NAME' 未在运行"
        read -p "是否启动容器? (y/n): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            docker start "$CONTAINER_NAME"
            print_success "容器已启动"
        else
            exit 0
        fi
    fi
}

# ==========================================
# 容器状态显示
# ==========================================

# 显示容器状态
show_container_status() {
    echo ""
    print_info "容器当前状态:"
    docker ps --filter "name=$CONTAINER_NAME" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
    echo ""
}

# ==========================================
# 进入容器
# ==========================================

enter_container() {
    print_info "正在进入容器 '$CONTAINER_NAME'..."
    echo ""
    
    # 显示可用的命令提示
    print_info "可用命令:"
    echo "  - 运行 Actor-Critic 训练: python actor_critic.py"
    echo "  - 运行 DQN 训练: python dqn.py"
    echo "  - 启动 Jupyter Lab: jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root"
    echo "  - 启动 TensorBoard: tensorboard --logdir=/workspace/data/logs --bind_all"
    echo "  - 查看数据: cd /workspace/data"
    echo "  - 退出容器: exit"
    echo ""
    
    print_info "数据目录（主机持久化）:"
    echo "  - 模型:    /workspace/data/models/"
    echo "  - 日志:    /workspace/data/logs/"
    echo "  - 结果:    /workspace/data/results/"
    echo "  - 检查点:  /workspace/data/checkpoints/"
    echo ""
    
    print_info "项目目录:"
    echo "  - 代码:    /workspace/dqn/"
    echo ""

    # 使用 docker exec 进入容器的交互式 bash
    docker exec -it \
        "$CONTAINER_NAME" \
        /bin/bash

    echo ""
    print_info "已退出容器 '$CONTAINER_NAME'"
    show_container_status
}

# ==========================================
# 主函数
# ==========================================

main() {
    echo "========================================="
    echo "   进入 Actor-Critic DQN Docker 容器"
    echo "========================================="
    echo ""

    # 执行检查和进入步骤
    check_container_exists
    check_container_running
    enter_container
}

# 运行主函数
main
