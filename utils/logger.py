# 日志工具模块
# 负责输出日志到文件+控制台，保证训练中所有关键事件都被记录
import logging

def setup_logger(log_file):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('[%(asctime)s][%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    # 文件日志
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(fmt)
    # 控制台日志
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.handlers.clear()
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

