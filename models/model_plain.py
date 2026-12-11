from collections import OrderedDict
from torchvision import models
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torch.optim import Adam
import lpips

from models.select_network import define_G
from models.model_base import ModelBase
from models.loss import CharbonnierLoss
from models.loss_ssim import SSIMLoss

from utils.utils_model import test_mode
from utils.utils_regularizers import regularizer_orth, regularizer_clip


class ResNet18ExpertWrapper(nn.Module):
    """
    显式 forward 到 layer3，并可选返回 logits。
    - return_logits=False: 只返回 layer3 feature
    - return_logits=True: 返回 (feat3, logits)
    """
    def __init__(self, resnet18: nn.Module):
        super().__init__()
        self.resnet = resnet18

    def forward(self, x, return_logits: bool = True):
        # 与 torchvision resnet18 forward 对齐：stem -> layer1-4 -> pool -> fc
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        feat3 = self.resnet.layer3(x)  #  你要的 layer3 feature

        if not return_logits:
            return feat3

        x = self.resnet.layer4(feat3)
        x = self.resnet.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.resnet.fc(x)
        return feat3, logits


class DomainSpecialistLoss(nn.Module):
    """领域特定约束：天体(通量)、医学(Sobel边缘)、红外(局部对比度)"""
    def __init__(self):
        super(DomainSpecialistLoss, self).__init__()

    def forward(self, sr, gt, domain_probs):
        # sr, gt: B,C,H,W ; domain_probs: B,3

        def l1_per_sample(a, b):
            return (a - b).abs().flatten(1).mean(1)  # [B]

        # 计算 8x8 局部通量图
        flux_sr = F.avg_pool2d(sr, kernel_size=8, stride=8)
        flux_gt = F.avg_pool2d(gt, kernel_size=8, stride=8)
        # 计算每个样本的通量误差
        L_astro = l1_per_sample(flux_sr, flux_gt) # [B]

        # medical (sobel)
        def sobel_edge(x):
            C = x.size(1)
            kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                            device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
            ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                            device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
            kx = kx.repeat(C, 1, 1, 1)
            ky = ky.repeat(C, 1, 1, 1)
            gx = F.conv2d(x, kx, padding=1, groups=C)
            gy = F.conv2d(x, ky, padding=1, groups=C)
            return torch.sqrt(gx * gx + gy * gy + 1e-6)

        L_med = l1_per_sample(sobel_edge(sr), sobel_edge(gt))  # [B]

        # infrared (local var)
        def local_var(x):
            mean = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
            mean_sq = F.avg_pool2d(x * x, kernel_size=3, stride=1, padding=1)
            return (mean_sq - mean * mean).clamp(min=1e-6)

        L_ir = l1_per_sample(local_var(sr), local_var(gt))  # [B]

        total = (domain_probs[:, 0] * L_astro
            + domain_probs[:, 1] * L_ir
            + domain_probs[:, 2] * L_med )

        return total.mean()


class ModelPlain(ModelBase):
    def _infer_domain_perm(self):
        """Infer expert prob order to fixed [astronomy, infrared, medical]."""
        class_to_idx = getattr(self, 'expert_class_to_idx', None)
        if not isinstance(class_to_idx, dict) or len(class_to_idx) == 0:
            return None

        norm = {str(k).lower(): int(v) for k, v in class_to_idx.items()}

        def _find(aliases):
            for a in aliases:
                if a in norm:
                    return norm[a]
            for k, v in norm.items():
                for a in aliases:
                    if a in k:
                        return v
            return None

        idx_astro = _find(['astronomy', 'astro'])
        idx_ir = _find(['infrared', 'ir'])
        idx_med = _find(['medical', 'med'])
        if idx_astro is None or idx_ir is None or idx_med is None:
            return None
        return torch.tensor([idx_astro, idx_ir, idx_med], dtype=torch.long)

    def _build_expert(self):
        num_classes = int(self.opt_train.get('expert_num_classes', 3))
        expert_path = self.opt_train.get('expert_model_path', None)

        # 建 ResNet18 + 修改 fc
        expert_backbone = models.resnet18(weights=None)  # 或 pretrained=False
        expert_backbone.fc = nn.Linear(expert_backbone.fc.in_features, num_classes)

        # load ckpt
        if expert_path is not None:
            ckpt = torch.load(expert_path, map_location='cpu')
            state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            expert_backbone.load_state_dict(state, strict=True)

            #  强烈建议：读出 class_to_idx，后续对齐 domain_probs 的索引
            if isinstance(ckpt, dict) and "class_to_idx" in ckpt:
                self.expert_class_to_idx = ckpt["class_to_idx"]
                self.expert_classes = ckpt.get("classes", None)
                self.expert_domain_perm = self._infer_domain_perm()

        expert_backbone = expert_backbone.to(self.device).eval()
        for p in expert_backbone.parameters():
            p.requires_grad_(False)

        # wrap：不再 hook
        self.expert = ResNet18ExpertWrapper(expert_backbone).to(self.device).eval()

    """Train with pixel loss"""
    def __init__(self, opt):
        super(ModelPlain, self).__init__(opt)
        # ------------------------------------
        # define network
        # ------------------------------------
        self.opt_train = self.opt['train']    # training option
        self.netG = define_G(opt)
        self.netG = self.model_to_device(self.netG)
        if self.opt_train['E_decay'] > 0:
            self.netE = define_G(opt).to(self.device).eval()
        # 开关：SAFA 特征对齐 / SDSL 领域约束
        self.enable_safa = bool(self.opt_train.get('enable_safa', True))
        self.enable_sdsl = bool(self.opt_train.get('enable_sdsl', True))
        self.expert_domain_perm = None
        self._warned_domain_perm = False
        # (gating removed)
        # DHSW: dynamic hard-sample weighting (optional)
        self.enable_dhsw = bool(self.opt_train.get('enable_dhsw', False))
        self.dhsw_momentum = float(self.opt_train.get('dhsw_momentum', 0.9))
        self.dhsw_eps = float(self.opt_train.get('dhsw_eps', 1e-6))
        clip_cfg = self.opt_train.get('dhsw_clip', None)
        # dhsw_clip 支持单值 c（对称裁剪为 [1/c, c]）或范围 [a, b]
        if isinstance(clip_cfg, (list, tuple)) and len(clip_cfg) == 2:
            self.dhsw_clip = (float(clip_cfg[0]), float(clip_cfg[1]))
        elif clip_cfg is not None:
            c = float(clip_cfg)
            self.dhsw_clip = (1.0 / c, c)
        else:
            self.dhsw_clip = None
        self.dhsw_prev = {}  # id -> smoothed per-sample loss
        # DHSW-Feat: 感知难度（可选）
        self.enable_dhsw_feat = bool(self.opt_train.get('enable_dhsw_feat', False))
        self.dhsw_feat_eta_auto = bool(self.opt_train.get('dhsw_feat_eta_auto', True))
        self.dhsw_feat_eta = float(self.opt_train.get('dhsw_feat_eta', 1.0))
        self.dhsw_feat_eta_min = float(self.opt_train.get('dhsw_feat_eta_min', 0.01))
        self.dhsw_feat_eta_max = float(self.opt_train.get('dhsw_feat_eta_max', 10.0))
        self.dhsw_feat_eta_ema = float(self.opt_train.get('dhsw_feat_eta_ema', 0.99))
        self.dhsw_feat_start_iter = int(self.opt_train.get('dhsw_feat_start_iter', 0))
        self.dhsw_feat_eps = float(self.opt_train.get('dhsw_feat_eps', 1e-6))
        self.mu_pix = 1.0  # EMA of pixel loss mean
        self.mu_feat = 1.0  # EMA of feature loss mean
        # 需要专家的情况：SAFA 或 SDSL 或 gating 对齐
        need_expert = self.enable_safa or self.enable_sdsl or self.enable_dhsw_feat
        if need_expert:
            self.expert_input_size = int(self.opt_train.get('expert_input_size', 224))

            # ImageNet normalize
            self.expert_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self.expert_std  = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

            # 构建 + 加载 + 冻结 + wrap（不再 hook）
            self._build_expert()

        # DHSW 感知难度：使用 LPIPS 作为唯一难度指标（可选）
        self.dhsw_use_perc_only = bool(self.opt_train.get('dhsw_use_perc_only', False))
        self.enable_perc_loss = bool(self.opt_train.get('enable_perc_loss', False))  # 感知损失加入总损
        self.perc_weight = float(self.opt_train.get('perc_weight', 0.0))
        if self.dhsw_use_perc_only:
            self.perc_net = lpips.LPIPS(net='vgg').to(self.device).eval()
            for p in self.perc_net.parameters():
                p.requires_grad_(False)
            self.perc_input_size = int(self.opt_train.get('perc_input_size', 224))
        elif self.enable_perc_loss:
            self.perc_net = lpips.LPIPS(net='vgg').to(self.device).eval()
            for p in self.perc_net.parameters():
                p.requires_grad_(False)
            self.perc_input_size = int(self.opt_train.get('perc_input_size', 224))
        # Gating 蒸馏（可选）
        # 将 gating 改为对齐损失：对齐 SR/GT 的 gating 输出
        # (gating removed)
        # 梯度损失权重（可选）
        self.grad_loss_weight = float(self.opt_train.get('grad_loss_weight', 0.0))
        # 领域特定损失
        self.domain_weight = float(self.opt_train.get('domain_weight', 0.0))
        if self.domain_weight > 0:
            self.domain_loss_fn = DomainSpecialistLoss().to(self.device)

    """
    # ----------------------------------------
    # Preparation before training with data
    # Save model during training
    # ----------------------------------------
    """

    # ----------------------------------------
    # initialize training
    # ----------------------------------------
    def init_train(self):
        self.load()                           # load model
        self.netG.train()                     # set training mode,for BN
        self.define_loss()                    # define loss
        self.define_optimizer()               # define optimizer
        self.load_optimizers()                # load optimizer
        self.define_scheduler()               # define scheduler
        self.log_dict = OrderedDict()         # log

    # ----------------------------------------
    # load pre-trained G model
    # ----------------------------------------
    def load(self):
        load_path_G = self.opt['path']['pretrained_netG']
        if load_path_G is not None:
            print('Loading model for G [{:s}] ...'.format(load_path_G))
            self.load_network(load_path_G, self.netG, strict=self.opt_train['G_param_strict'], param_key='params')
        load_path_E = self.opt['path']['pretrained_netE']
        if self.opt_train['E_decay'] > 0:
            if load_path_E is not None:
                print('Loading model for E [{:s}] ...'.format(load_path_E))
                self.load_network(load_path_E, self.netE, strict=self.opt_train['E_param_strict'], param_key='params_ema')
            else:
                print('Copying model for E ...')
                self.update_E(0)
            self.netE.eval()

    # ----------------------------------------
    # load optimizer
    # ----------------------------------------
    def load_optimizers(self):
        load_path_optimizerG = self.opt['path']['pretrained_optimizerG']
        if load_path_optimizerG is not None and self.opt_train['G_optimizer_reuse']:
            print('Loading optimizerG [{:s}] ...'.format(load_path_optimizerG))
            self.load_optimizer(load_path_optimizerG, self.G_optimizer)

    # ----------------------------------------
    # save model / optimizer(optional)
    # ----------------------------------------
    def save(self, iter_label):
        self.save_network(self.save_dir, self.netG, 'G', iter_label)
        if self.opt_train['E_decay'] > 0:
            self.save_network(self.save_dir, self.netE, 'E', iter_label)
        if self.opt_train['G_optimizer_reuse']:
            self.save_optimizer(self.save_dir, self.G_optimizer, 'optimizerG', iter_label)

    # ----------------------------------------
    # define loss
    # ----------------------------------------
    def define_loss(self):
        G_lossfn_type = self.opt_train['G_lossfn_type']
        if G_lossfn_type == 'l1':
            self.G_lossfn = nn.L1Loss().to(self.device)
        elif G_lossfn_type == 'l2':
            self.G_lossfn = nn.MSELoss().to(self.device)
        elif G_lossfn_type == 'l2sum':
            self.G_lossfn = nn.MSELoss(reduction='sum').to(self.device)
        elif G_lossfn_type == 'ssim':
            self.G_lossfn = SSIMLoss().to(self.device)
        elif G_lossfn_type == 'charbonnier':
            self.G_lossfn = CharbonnierLoss(self.opt_train['G_charbonnier_eps']).to(self.device)
        else:
            raise NotImplementedError('Loss type [{:s}] is not found.'.format(G_lossfn_type))
        self.G_lossfn_weight = self.opt_train['G_lossfn_weight']
        self.G_lossfn_type = G_lossfn_type

    # ----------------------------------------
    # define optimizer
    # ----------------------------------------
    def define_optimizer(self):
        alpha_params = []
        net_params = []
        for name, param in self.netG.named_parameters():
            if not param.requires_grad:
                print('Params [{:s}] will not optimize.'.format(name))
                continue
            if 'alpha_msa' in name or 'alpha_mlp' in name:
                alpha_params.append(param)
            else:
                net_params.append(param)
        if self.opt_train['G_optimizer_type'] == 'adam':
            lr = float(self.opt_train['G_optimizer_lr'])
            betas = self.opt_train['G_optimizer_betas']
            wd = float(self.opt_train['G_optimizer_wd'])
            # separate alpha lr / wd=0 for NAS stability
            alpha_lr = float(self.opt_train.get('nas_alpha_lr', lr * 0.2))
            param_groups = [{'params': net_params, 'lr': lr, 'betas': betas, 'weight_decay': wd}]
            if len(alpha_params) > 0:
                param_groups.append({'params': alpha_params, 'lr': alpha_lr, 'betas': betas, 'weight_decay': 0.0})
            self.G_optimizer = Adam(param_groups, lr=lr, betas=betas, weight_decay=wd)
        else:
            raise NotImplementedError

    # ----------------------------------------
    # define scheduler, only "MultiStepLR"
    # ----------------------------------------
    def define_scheduler(self):
        if self.opt_train['G_scheduler_type'] == 'MultiStepLR':
            self.schedulers.append(lr_scheduler.MultiStepLR(self.G_optimizer,
                                                            self.opt_train['G_scheduler_milestones'],
                                                            self.opt_train['G_scheduler_gamma']
                                                            ))
        elif self.opt_train['G_scheduler_type'] == 'CosineAnnealingWarmRestarts':
            self.schedulers.append(lr_scheduler.CosineAnnealingWarmRestarts(self.G_optimizer,
                                                            self.opt_train['G_scheduler_periods'],
                                                            self.opt_train['G_scheduler_restart_weights'],
                                                            self.opt_train['G_scheduler_eta_min']
                                                            ))
        else:
            raise NotImplementedError

    """
    # ----------------------------------------
    # Optimization during training with data
    # Testing/evaluation
    # ----------------------------------------
    """

    # ----------------------------------------
    # feed L/H data
    # ----------------------------------------
    def feed_data(self, data, need_H=True):
        self.L = data['L'].to(self.device)
        if need_H:
            self.H = data['H'].to(self.device)
        # optional sample id for DHSW
        self.sample_ids = data.get('idx', None)

    # ----------------------------------------
    # feed L to netG
    # ----------------------------------------
    def netG_forward(self):
        self.E = self.netG(self.L)


    def _extract_expert_feat(self, x, track_grad: bool = False):
        x = F.interpolate(x, size=self.expert_input_size, mode='bilinear', align_corners=False)
        x = (x - self.expert_mean) / self.expert_std

        if track_grad:
            feat3 = self.expert(x, return_logits=False)
        else:
            with torch.no_grad():
                feat3 = self.expert(x, return_logits=False)

        return feat3



    def _compute_lpips(self, sr, gt):
        """Compute LPIPS distance between SR/GT; expects inputs in [0,1]."""
        sr = F.interpolate(sr, size=self.perc_input_size, mode='bilinear', align_corners=False)
        gt = F.interpolate(gt, size=self.perc_input_size, mode='bilinear', align_corners=False)
        # LPIPS expects [-1, 1] range
        sr = sr * 2.0 - 1.0
        gt = gt * 2.0 - 1.0
        lp = self.perc_net(sr, gt)  # shape [B, 1, 1, 1]
        return lp.view(lp.size(0))

    # ----------------------------------------
    # update parameters and get loss
    # ----------------------------------------
    def optimize_parameters(self, current_step):
        # NAS temperature annealing (optional, iter-based)
        netG = self.get_bare_model(self.netG)
        if hasattr(netG, 'update_tau'):
            netG.update_tau(int(current_step))

        self.G_optimizer.zero_grad()
        self.netG_forward()

        # 初始化日志变量
        log_pix = 0.0
        log_feat = 0.0
        log_perc = 0.0
        log_domain = 0.0
        log_grad = 0.0

        # =========================================================
        # 1. 计算基础像素损失 (Pixel Loss)
        # =========================================================
        diff = self.E - self.H
        if self.G_lossfn_type == 'l1':
            per_sample_pix = torch.mean(torch.abs(diff).view(diff.size(0), -1), dim=1)
        elif self.G_lossfn_type == 'l2':
            per_sample_pix = torch.mean(torch.pow(diff, 2).view(diff.size(0), -1), dim=1)
        else:
            eps = self.opt_train.get('G_charbonnier_eps', 1e-3)
            per_sample_pix = torch.mean(torch.sqrt(torch.pow(diff, 2) + eps).view(diff.size(0), -1), dim=1)

        log_pix = per_sample_pix.mean().item()

        # =========================================================
        # 2. 计算 SAFA 特征损失 (Feature Loss) - 创新点三
        # =========================================================
        per_sample_feat = torch.zeros_like(per_sample_pix)

        # 延迟介入：前几轮先学像素，稳住底盘；后面再开特征对齐
        # NOTE: SAFA(特征损失) 与 DHSW-Feat(难度融合特征)解耦：SAFA 只由 enable_safa 控制
        feat_active = self.enable_safa and (current_step >= self.dhsw_feat_start_iter)

        if feat_active:
            # 【关键修改】track_grad=True，让梯度回传，实现真正的 SAFA 约束
            feat_sr = self._extract_expert_feat(self.E, track_grad=True)
            feat_gt = self._extract_expert_feat(self.H, track_grad=False)

            # 计算 MSE
            per_sample_feat = torch.mean(torch.pow(feat_sr - feat_gt, 2).view(feat_sr.size(0), -1), dim=1)
            log_feat = per_sample_feat.mean().item()

        # =========================================================
        # 3. DHSW 动态加权 (Dynamic Weighting) - 创新点一
        # =========================================================
        # 默认权重为 1.0
        weights = torch.ones_like(per_sample_pix)

        if self.enable_dhsw and self.sample_ids is not None:
            # 3.1 更新 EMA 均值 (用于归一化，解决尺度差异问题)
            # mu_pix/mu_feat 在 init 中初始化为 1.0
            if feat_active:
                self.mu_pix = 0.99 * self.mu_pix + 0.01 * log_pix
                self.mu_feat = 0.99 * self.mu_feat + 0.01 * log_feat
            else:
                self.mu_pix = 0.99 * self.mu_pix + 0.01 * log_pix
                # mu_feat 保持不变

            # 3.2 定义“难度” (归一化后的多源融合)
            norm_pix = per_sample_pix / (self.mu_pix + 1e-8)
            use_feat_for_dhsw = self.enable_dhsw_feat and feat_active
            norm_feat = per_sample_feat / (self.mu_feat + 1e-8) if use_feat_for_dhsw else torch.zeros_like(norm_pix)

            # 难度公式：您可以按需调整系数，建议 1.0 : 0.5
            difficulty = (norm_pix + 0.5 * norm_feat).detach()

            # 3.3 计算权重 (使用 EMA 平滑历史难度)
            ids = self.sample_ids.view(-1).long()
            current_weights_list = []

            for i, d in zip(ids, difficulty):
                key = int(i.item())
                # 读取历史难度
                old_diff = self.dhsw_prev.get(key, 1.0)
                # 更新历史难度 (EMA)
                new_diff = self.dhsw_momentum * old_diff + (1 - self.dhsw_momentum) * float(d.item())
                self.dhsw_prev[key] = new_diff
                current_weights_list.append(new_diff)

            # 转为 Tensor
            batch_difficulty_hist = torch.tensor(current_weights_list, device=self.device, dtype=per_sample_pix.dtype)

            # --- 核心映射策略：幂次映射 (Power Law) ---
            batch_rel_diff = batch_difficulty_hist / (batch_difficulty_hist.mean() + 1e-8)
            gamma = 1.0 # 建议 1.0~1.5
            weights = torch.pow(batch_rel_diff, gamma)

            # 3.4 归一化和安全截断
            if self.dhsw_clip is not None:
                lo, hi = self.dhsw_clip
                weights = weights.clamp(lo, hi)

            # 3.5 再次归一化
            weights = weights / (weights.mean() + 1e-8)

        # =========================================================
        # 4. 组装总损失 (Total Loss)
        # =========================================================
        # A. 加权的主重建损失 (Pixel + SAFA)
        eta = max(self.dhsw_feat_eta_min, min(self.dhsw_feat_eta_max, self.mu_pix / (self.mu_feat + 1e-8))) if feat_active and self.dhsw_feat_eta_auto else self.dhsw_feat_eta
        loss_main_per_sample = per_sample_pix + eta * per_sample_feat
        G_loss = self.G_lossfn_weight * (loss_main_per_sample * weights).mean()

        # B. 全局感知损失 (LPIPS) - 不加权
        if self.enable_perc_loss:
            perc_loss = self._compute_lpips(self.E, self.H)
            loss_perc = perc_loss.mean() * self.perc_weight
            G_loss += loss_perc
            log_perc = loss_perc.item()

        # C. 领域专家损失 (SDSL) - 不加权
        if self.enable_sdsl and self.domain_weight > 0:
            with torch.no_grad():
                H_norm = F.interpolate(self.H, size=self.expert_input_size, mode='bilinear', align_corners=False)
                H_norm = (H_norm - self.expert_mean) / self.expert_std
                _, logits_gt = self.expert(H_norm, return_logits=True)
                prob_gt = F.softmax(logits_gt, dim=1)
                if self.expert_domain_perm is not None:
                    prob_gt = prob_gt.index_select(1, self.expert_domain_perm.to(device=prob_gt.device))
                elif not self._warned_domain_perm:
                    # Fallback: assume expert output order already matches [astronomy, infrared, medical]
                    self._warned_domain_perm = True

            loss_domain = self.domain_loss_fn(self.E, self.H, prob_gt) * self.domain_weight
            G_loss += loss_domain
            log_domain = loss_domain.item()

        # D. 梯度损失 (Gradient)
        if self.grad_loss_weight > 0:
            def _grad(x):
                gx = x[:, :, :, 1:] - x[:, :, :, :-1]
                gy = x[:, :, 1:, :] - x[:, :, :-1, :]
                return gx, gy
            gx_e, gy_e = _grad(self.E)
            gx_h, gy_h = _grad(self.H)
            loss_grad = (F.l1_loss(gx_e, gx_h) + F.l1_loss(gy_e, gy_h)) / 2.0 * self.grad_loss_weight
            G_loss += loss_grad
            log_grad = loss_grad.item()

        # 反向传播
        G_loss.backward()

        # 梯度裁剪
        clip_val = self.opt_train.get('G_optimizer_clipgrad', 0)
        if clip_val:
            torch.nn.utils.clip_grad_norm_(self.parameters(), clip_val)

        self.G_optimizer.step()

        # 记录日志
        self.log_dict['G_loss'] = G_loss.item()
        self.log_dict['loss_pix'] = log_pix
        self.log_dict['loss_feat'] = log_feat
        self.log_dict['loss_perc'] = log_perc
        self.log_dict['loss_domain'] = log_domain
        self.log_dict['loss_grad'] = log_grad

        if self.enable_dhsw:
            self.log_dict['dhsw_weight_mean'] = weights.mean().item()
            self.log_dict['dhsw_weight_max'] = weights.max().item()

        if self.opt_train['E_decay'] > 0:
            self.update_E(self.opt_train['E_decay'])

    # ----------------------------------------
    # test / inference
    # ----------------------------------------
    def test(self):
        self.netG.eval()
        with torch.no_grad():
            self.netG_forward()
        self.netG.train()

    # ----------------------------------------
    # test / inference x8
    # ----------------------------------------
    def testx8(self):
        self.netG.eval()
        with torch.no_grad():
            self.E = test_mode(self.netG, self.L, mode=3, sf=self.opt['scale'], modulo=1)
        self.netG.train()

    # ----------------------------------------
    # get log_dict
    # ----------------------------------------
    def current_log(self):
        return self.log_dict

    # ----------------------------------------
    # get L, E, H image
    # ----------------------------------------
    def current_visuals(self, need_H=True):
        out_dict = OrderedDict()
        out_dict['L'] = self.L.detach()[0].float().cpu()
        out_dict['E'] = self.E.detach()[0].float().cpu()
        if need_H:
            out_dict['H'] = self.H.detach()[0].float().cpu()
        return out_dict

    # ----------------------------------------
    # get L, E, H batch images
    # ----------------------------------------
    def current_results(self, need_H=True):
        out_dict = OrderedDict()
        out_dict['L'] = self.L.detach().float().cpu()
        out_dict['E'] = self.E.detach().float().cpu()
        if need_H:
            out_dict['H'] = self.H.detach().float().cpu()
        return out_dict

    """
    # ----------------------------------------
    # Information of netG
    # ----------------------------------------
    """

    # ----------------------------------------
    # print network
    # ----------------------------------------
    def print_network(self):
        msg = self.describe_network(self.netG)
        print(msg)

    # ----------------------------------------
    # print params
    # ----------------------------------------
    def print_params(self):
        msg = self.describe_params(self.netG)
        print(msg)

    # ----------------------------------------
    # network information
    # ----------------------------------------
    def info_network(self):
        msg = self.describe_network(self.netG)
        return msg

    # ----------------------------------------
    # params information
    # ----------------------------------------
    def info_params(self):
        msg = self.describe_params(self.netG)
        return msg
