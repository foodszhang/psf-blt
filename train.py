# 主训练脚本，含最佳模型保存、断点续训、warmup与高性能lr调度
# 本脚本适配医学/生物工程 DeepLearning 最佳实践
# 中文注释、结构清晰，严格工程规范

import argparse
import yaml
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging
from utils.logger import setup_logger
from data.dataset import CustomDataset
from model import Net
from eval.save_eval_result import save_eval_result

# 参数读取函数（支持yaml与命令行覆盖，包括resume/断点续训）
def parse_config():
    parser = argparse.ArgumentParser(description='深度学习训练主入口')
    parser.add_argument('--config', type=str, default='config/config.yaml', help='配置文件路径')
    parser.add_argument('--epochs', type=int, help='训练轮数, 命令行优先生效')
    parser.add_argument('--resume', type=str, default=None, help='恢复指定断点的路径')
    args, _ = parser.parse_known_args()
    # 读取yaml
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    if args.epochs is not None:
        config['epochs'] = args.epochs
    config['resume'] = args.resume
    return config


def main():
    # 1. 参数与日志初始化
    config = parse_config()
    os.makedirs('logs', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    logger = setup_logger('logs/train.log')
    logger.info(f"参数配置: {config}")

    # 2. 数据集与加载器
    train_ds = CustomDataset(mode='train', config=config)
    val_ds = CustomDataset(mode='val', config=config)
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False)

    # 3. 网络结构初始化
    model = Net(config)
    model = model.cuda() if torch.cuda.is_available() else model

    # 4. 优化器、调度器与损失函数（AdamW + CosineAnnealing + Warmup）
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    criterion = torch.nn.MSELoss()
    total_steps = config['epochs'] * len(train_loader)
    # warmup步数可自定义
    warmup_steps = config.get('warmup_steps', int(0.1 * total_steps))
    # 余弦退火结合warmup
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return 0.5 * (1. + torch.cos(
            torch.tensor((current_step - warmup_steps)/(total_steps - warmup_steps) * 3.1415926535)
        ).item())
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # -- 断点恢复 --
    start_epoch = 0
    best_val_loss = float('inf')
    if config['resume'] and os.path.isfile(config['resume']):
        checkpoint = torch.load(config['resume'], map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', best_val_loss)
        logger.info(f"断点已恢复: {config['resume']} 从第{start_epoch}轮")

    # 5. 主训练循环
    global_step = start_epoch * len(train_loader)
    for epoch in range(start_epoch, config['epochs']):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"训练 Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            inputs, targets = batch['inputs'], batch['targets']
            inputs = inputs.cuda() if torch.cuda.is_available() else inputs
            targets = targets.cuda() if torch.cuda.is_available() else targets
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()  # 每步学习率更新，包含warmup与cosine退火
            train_loss += loss.item()
            global_step += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{optimizer.param_groups[0]['lr']:.6f}'})
        logger.info(f"Epoch {epoch+1} | 训练损失: {train_loss / len(train_loader):.4f}")

        # 6. 评估流程: 每轮eval并保存独立结果
        model.eval()
        val_loss = 0.0
        eval_results = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='评估中'):
                inputs, targets = batch['inputs'], batch['targets']
                inputs = inputs.cuda() if torch.cuda.is_available() else inputs
                targets = targets.cuda() if torch.cuda.is_available() else targets
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                eval_results.append({'outputs': outputs.cpu().numpy(), 'targets': targets.cpu().numpy()})
        avg_val_loss = val_loss / len(val_loader)
        logger.info(f"Epoch {epoch+1} | 验证损失: {avg_val_loss:.4f}")
        save_eval_result(eval_results, epoch, result_dir='results')

        # -- 保存本轮模型断点 --
        checkpoint_dict = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'best_val_loss': best_val_loss
        }
        torch.save(checkpoint_dict, os.path.join('results', f'checkpoint_epoch{epoch+1}.pth'))

        # -- 若当前评估最佳，则另存以供部署或复现实验 --
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(checkpoint_dict, os.path.join('results', f'checkpoint_best.pth'))
            logger.info(f"当前模型已成为最佳，已保存: checkpoint_best.pth")

if __name__ == '__main__':
    main()
