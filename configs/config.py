class Config(object):
    """Base configuration shared by all datasets."""

    def __init__(self):
        self.TRAIN_LEN = 60          # 输入时间步长 n
        self.EMBEDDING_LEN = 19      # 延迟嵌入矩阵大小 S（预测 S-1 步）
        self.K = 90                  # 空间变量数 m
        self.Y_IDX = 0               # 目标变量 d_k 的索引
        self.MODEL_NAME = None
        self.LR = None
        self.WEIGHT_DECAY = None
        self.ACITVATION = 'relu'     # 注意：保持原拼写以兼容
        self.KERNEL_INITIALIZER = 'glorot_normal'
        self.FROM_EPOCH = 0
        self.EPOCHS = 100
        self.BATCH_SIZE = 4
        self.BN = False
        self.LR_DECAY = 1e-5
        self.VALIDATION_STEPS = 25
        self.BASE_ORDER = 3          # Chebyshev-KAN 基础多项式阶数