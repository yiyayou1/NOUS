import os.path
import math
import argparse
import random
import numpy as np
import logging
import csv
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
import torch

from utils import utils_logger
from utils import utils_image as util
from utils import utils_option as option
from utils.utils_dist import get_dist_info, init_dist

from data.select_dataset import define_Dataset
from models.select_model import define_Model


'''
# --------------------------------------------
# training code for MSRResNet
# --------------------------------------------
# Kai Zhang (cskaizhang@gmail.com)
# github: https://github.com/cszn/KAIR
# --------------------------------------------
# https://github.com/xinntao/BasicSR
# --------------------------------------------
'''


def main(json_path='configs/train_nous_x4_search.json'):

    '''
    # ----------------------------------------
    # Step--1 (prepare opt)
    # ----------------------------------------
    '''

    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default=json_path, help='Path to option JSON file.')
    parser.add_argument('--launcher', default='pytorch', help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--dist', default=False)
    parser.add_argument('--models_dir', type=str, default=None, help='Optional override for checkpoint dir (models).')

    args = parser.parse_args()
    opt = option.parse(args.opt, is_train=True)
    opt['dist'] = args.dist

    # ----------------------------------------
    # distributed settings
    # ----------------------------------------
    if opt['dist']:
        init_dist('pytorch')
    opt['rank'], opt['world_size'] = get_dist_info()

    if opt['rank'] == 0:
        util.mkdirs((path for key, path in opt['path'].items() if 'pretrained' not in key))

    # Optional: override model checkpoint dir (user request)
    if args.models_dir:
        opt['path']['models'] = os.path.expanduser(args.models_dir)
        os.makedirs(opt['path']['models'], exist_ok=True)

    # ----------------------------------------
    # update opt
    # ----------------------------------------
    # -->-->-->-->-->-->-->-->-->-->-->-->-->-
    init_iter_G, init_path_G = option.find_last_checkpoint(opt['path']['models'], net_type='G')
    init_iter_E, init_path_E = option.find_last_checkpoint(opt['path']['models'], net_type='E')
    opt['path']['pretrained_netG'] = init_path_G
    opt['path']['pretrained_netE'] = init_path_E
    init_iter_optimizerG, init_path_optimizerG = option.find_last_checkpoint(opt['path']['models'], net_type='optimizerG')
    opt['path']['pretrained_optimizerG'] = init_path_optimizerG
    current_step = max(init_iter_G, init_iter_E, init_iter_optimizerG)

    border = opt['scale']
    # --<--<--<--<--<--<--<--<--<--<--<--<--<-

    # ----------------------------------------
    # save opt to  a '../option.json' file
    # ----------------------------------------
    if opt['rank'] == 0:
        option.save(opt)

    # ----------------------------------------
    # return None for missing key
    # ----------------------------------------
    opt = option.dict_to_nonedict(opt)

    # ----------------------------------------
    # configure logger
    # ----------------------------------------
    if opt['rank'] == 0:
        logger_name = 'train'
        utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
        logger = logging.getLogger(logger_name)
        logger.info(option.dict2str(opt))
        tb_dir = os.path.join(opt['path']['log'], 'tb')
        os.makedirs(tb_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=tb_dir)
    else:
        writer = None

    # ----------------------------------------
    # seed
    # ----------------------------------------
    seed = opt['train']['manual_seed']
    if seed is None:
        seed = random.randint(1, 10000)
    print('Random seed: {}'.format(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    '''
    # ----------------------------------------
    # Step--2 (creat dataloader)
    # ----------------------------------------
    '''

    # ----------------------------------------
    # 1) create_dataset
    # 2) creat_dataloader for train and test
    # ----------------------------------------
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            train_set = define_Dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt['dataloader_batch_size']))
            if opt['rank'] == 0:
                logger.info('Number of train images: {:,d}, iters: {:,d}'.format(len(train_set), train_size))
            if opt['dist']:
                train_sampler = DistributedSampler(train_set, shuffle=dataset_opt['dataloader_shuffle'], drop_last=True, seed=seed)
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size']//opt['num_gpu'],
                                          shuffle=False,
                                          num_workers=dataset_opt['dataloader_num_workers']//opt['num_gpu'],
                                          drop_last=True,
                                          pin_memory=True,
                                          sampler=train_sampler)
            else:
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size'],
                                          shuffle=dataset_opt['dataloader_shuffle'],
                                          num_workers=dataset_opt['dataloader_num_workers'],
                                          drop_last=dataset_opt.get('dataloader_drop_last', True),
                                          pin_memory=True)

        elif phase == 'test':
            test_set = define_Dataset(dataset_opt)
            test_loader = DataLoader(test_set, batch_size=2,
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True)
        elif phase == 'val':
            val_set = define_Dataset(dataset_opt)
            val_loader = DataLoader(val_set, batch_size=2,
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True)
        else:
            raise NotImplementedError("Phase [%s] is not recognized." % phase)

    '''
    # ----------------------------------------
    # Step--3 (initialize model)
    # ----------------------------------------
    '''

    model = define_Model(opt)
    model.init_train()
    if opt['rank'] == 0:
        logger.info(model.info_network())
        logger.info(model.info_params())

    '''
    # ----------------------------------------
    # Step--4 (main training)
    # ----------------------------------------
    '''

    for epoch in range(1000000):  # keep running
        if opt['dist']:
            train_sampler.set_epoch(epoch + seed)

        for i, train_data in enumerate(train_loader):

            current_step += 1

            # -------------------------------
            # 1) feed patch pairs
            # -------------------------------
            model.feed_data(train_data)

            # -------------------------------
            # 2) optimize parameters
            # -------------------------------
            model.optimize_parameters(current_step)

            # -------------------------------
            # 3) update learning rate
            # -------------------------------
            # NOTE: call scheduler.step() after optimizer.step() to avoid skipping the first LR value.
            model.update_learning_rate(current_step)

            if current_step == 1 and opt['rank'] == 0:
                logger.info('First iteration finished.')

            # -------------------------------
            # 4) training information
            # -------------------------------
            if current_step % opt['train']['checkpoint_print'] == 0 and opt['rank'] == 0:
                logs = model.current_log()  # such as loss
                message = '<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> '.format(epoch, current_step, model.current_learning_rate())
                for k, v in logs.items():  # merge log information into message
                    message += '{:s}: {:.3e} '.format(k, v)
                    if writer is not None:
                        writer.add_scalar(f'loss/{k}', v, current_step)
                if writer is not None:
                    writer.add_scalar('lr', model.current_learning_rate(), current_step)
                logger.info(message)

            # -------------------------------
            # 5) save model
            # -------------------------------
            if current_step % opt['train']['checkpoint_save'] == 0 and opt['rank'] == 0:
                logger.info('Saving the model.')
                model.save(current_step)

                # -------------------------------
                # 5.1) NAS snapshot (single CSV + TensorBoard)
                # -------------------------------
                snap = None
                try:
                    netG = model.get_bare_model(model.netG)
                    if hasattr(netG, 'get_nas_snapshot'):
                        snap = netG.get_nas_snapshot()
                except Exception:
                    snap = None

                if snap is not None:
                    nas_dir = os.path.join(opt['path']['log'], 'nas')
                    os.makedirs(nas_dir, exist_ok=True)
                    nas_csv_path = os.path.join(nas_dir, 'nas_weights.csv')

                    msa_ops = snap.get('msa_ops', [])
                    mlp_ops = snap.get('mlp_ops', [])
                    controllers = snap.get('controllers', [])
                    tau = snap.get('tau', None)

                    header = ['iter', 'tau']
                    scope_names = []
                    for ci, c in enumerate(controllers):
                        scopes = c.get('scopes', []) or [f'controller_{ci}']
                        scope_name = '+'.join(scopes)
                        scope_names.append(scope_name)
                        for op in msa_ops:
                            header.append(f'{scope_name}__msa__{op}')
                        for op in mlp_ops:
                            header.append(f'{scope_name}__mlp__{op}')

                    write_header = (not os.path.isfile(nas_csv_path))
                    with open(nas_csv_path, 'a', newline='') as f:
                        writer_csv = csv.writer(f)
                        if write_header:
                            writer_csv.writerow(header)
                        row = [current_step, tau]
                        for c in controllers:
                            row.extend(list(c.get('msa_probs', [])))
                            row.extend(list(c.get('mlp_probs', [])))
                        writer_csv.writerow(row)

                    if writer is not None:
                        if tau is not None:
                            writer.add_scalar('nas/tau', float(tau), current_step)

                        for ci, c in enumerate(controllers):
                            scope_name = scope_names[ci]
                            scope_tag = scope_name.replace('.', '_').replace('/', '_').replace('+', '__')
                            msa_probs = c.get('msa_probs', [])
                            mlp_probs = c.get('mlp_probs', [])
                            for oi, op in enumerate(msa_ops):
                                if oi < len(msa_probs):
                                    writer.add_scalar(f'nas/{scope_tag}/msa/{op}', float(msa_probs[oi]), current_step)
                            for oi, op in enumerate(mlp_ops):
                                if oi < len(mlp_probs):
                                    writer.add_scalar(f'nas/{scope_tag}/mlp/{op}', float(mlp_probs[oi]), current_step)

                        try:
                            msa_all = []
                            mlp_all = []
                            for c in controllers:
                                msa_all.extend(list(c.get('msa_probs', [])))
                                mlp_all.extend(list(c.get('mlp_probs', [])))
                            if msa_all:
                                writer.add_histogram('nas/msa_probs', torch.tensor(msa_all), current_step)
                            if mlp_all:
                                writer.add_histogram('nas/mlp_probs', torch.tensor(mlp_all), current_step)
                        except Exception:
                            pass

            # -------------------------------
            # 6) testing
            # -------------------------------
            if current_step % opt['train']['checkpoint_test'] == 0 and opt['rank'] == 0:

                avg_psnr = 0.0
                idx = 0

                def eval_loader(loader, split_name='val'):
                    avg = 0.0
                    count = 0
                    for data in loader:
                        count += 1
                        image_name_ext = os.path.basename(data['L_path'][0])
                        img_name, ext = os.path.splitext(image_name_ext)

                        img_dir = os.path.join(opt['path']['images'], split_name, img_name)
                        util.mkdir(img_dir)

                        model.feed_data(data)
                        model.test()

                        visuals = model.current_visuals()
                        E_img = util.tensor2uint(visuals['E'])
                        H_img = util.tensor2uint(visuals['H'])

                        save_img_path = os.path.join(img_dir, '{:s}_{:d}.png'.format(img_name, current_step))
                        util.imsave(E_img, save_img_path)

                        if writer is not None and count <= 3:  # log a few samples to TB
                            writer.add_image(f'{split_name}/{img_name}_E', visuals['E'].detach().float().cpu(), current_step)
                            writer.add_image(f'{split_name}/{img_name}_H', visuals['H'].detach().float().cpu(), current_step)

                        current_psnr = util.calculate_psnr(E_img, H_img, border=border)
                        logger.info('[{}] {:>4d}--> {:>10s} | {:<4.2f}dB'.format(split_name, count, image_name_ext, current_psnr))
                        avg += current_psnr
                    return avg / count if count > 0 else 0.0

                if 'val_loader' in locals():
                    avg_psnr_val = eval_loader(val_loader, 'val')
                    logger.info('<epoch:{:3d}, iter:{:8,d}, Val PSNR : {:<.2f}dB'.format(epoch, current_step, avg_psnr_val))
                if 'test_loader' in locals():
                    avg_psnr = eval_loader(test_loader, 'test')
                    logger.info('<epoch:{:3d}, iter:{:8,d}, Test PSNR : {:<.2f}dB\n'.format(epoch, current_step, avg_psnr))

        # ----------------------------------------
        # DHSW: TensorBoard-only weight distribution (no CSV, no per-sample export)
        # ----------------------------------------
        if opt['rank'] == 0 and writer is not None and hasattr(model, 'enable_dhsw') and model.enable_dhsw:
            cache = getattr(model, 'dhsw_prev', {})
            if cache:
                eps_val = float(getattr(model, 'dhsw_eps', 1e-6))
                clip_val = getattr(model, 'dhsw_clip', None)
                mean_loss = float(np.mean(list(cache.values()))) if len(cache) > 0 else 1.0
                weights = []
                for _, ema_loss in cache.items():
                    w = float(ema_loss) / (mean_loss + eps_val)
                    if clip_val is not None:
                        lo, hi = clip_val
                        w = max(float(lo), min(float(hi), w))
                    weights.append(w)
                if weights:
                    w_tensor = torch.tensor(weights)
                    # match training-side normalization: weights /= mean(weights)
                    w_tensor = w_tensor / (w_tensor.mean() + 1e-8)
                    writer.add_histogram('dhsw/weights', w_tensor, current_step)
                    writer.add_scalar('dhsw/weight_mean', float(w_tensor.mean()), current_step)
                    writer.add_scalar('dhsw/weight_min', float(w_tensor.min()), current_step)
                    writer.add_scalar('dhsw/weight_max', float(w_tensor.max()), current_step)
                    writer.add_scalar('dhsw/num_tracked', float(len(weights)), current_step)

if __name__ == '__main__':
    main()
