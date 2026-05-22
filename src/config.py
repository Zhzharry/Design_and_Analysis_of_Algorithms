"""集中管理路径与超参，避免散落在各脚本中。"""
from pathlib import Path

# 项目根目录（src 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------- 目录（职责分离）----------
DATA_DIR = PROJECT_ROOT / "data" / "mnist"           # 数据集自动下载位置
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
# 图表分门别类存放（按实验阶段）
FIGURE_BASELINE_DIR = FIGURE_DIR / "01_baseline"
FIGURE_PRUNING_DIR = FIGURE_DIR / "02_pruning_comparison"
FIGURE_DEPLOYMENT_DIR = FIGURE_DIR / "03_deployment_benefits"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"

BASELINE_CKPT = CHECKPOINT_DIR / "baseline_model.pth"
RESULTS_CSV = TABLE_DIR / "results_pruning.csv"
RESULTS_COMPARISON_CSV = TABLE_DIR / "results_pruning_comparison.csv"
MASK_AGREEMENT_CSV = TABLE_DIR / "mask_agreement_official_vs_custom.csv"
COMPARISON_REPORT_MD = TABLE_DIR / "pruning_comparison_report.md"
DEPLOYMENT_BENEFITS_CSV = TABLE_DIR / "deployment_benefits.csv"
DEPLOYMENT_CKPT_DIR = CHECKPOINT_DIR / "deployment"

# ---------- 训练超参（控制变量，全文统一）----------
SEED = 42
BATCH_SIZE = 64
NUM_WORKERS = 0  # Windows 建议 0

BASELINE_EPOCHS = 5
BASELINE_LR = 1e-3
FINETUNE_EPOCHS = 1
FINETUNE_LR = 1e-4

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# 剪枝比例：每 5% 一档（5% ~ 95%，共 19 组）
PRUNE_AMOUNTS = [round(i / 100, 2) for i in range(5, 100, 5)]

# 终端进度条（需安装 tqdm: pip install tqdm）
SHOW_PROGRESS = True
