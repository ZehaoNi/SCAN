from torch.utils.tensorboard import SummaryWriter
import os, utils, glob, losses
import sys
from torch.utils.data import DataLoader
from data import datasets, trans
import numpy as np
import torch
from torchvision import transforms
from torch import optim
import torch.nn as nn
import matplotlib.pyplot as plt
from natsort import natsorted
#from models.New_sinw_conv_fusion2 import CONFIGS as CONFIGS_TM
#import models.New_sinw_conv_fusion2 as TransMorph

from models.TransMorph import CONFIGS as CONFIGS_TM
import models.TransMorph as TransMorph
import torch.nn.functional as F
import math
#from models.config1 import args
#import torch.utils.data as Data

class Logger(object):
    def __init__(self, save_dir):
        self.terminal = sys.stdout
        self.log = open(save_dir+"logfile.log", "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass
def dice_val(y_pred, y_true, num_clus):
    #y_pred = y_pred[:, :, :, :, 40:61]
    #y_true = y_true[:, :, :, :, 40:61]

    y_pred = nn.functional.one_hot(y_pred, num_classes=num_clus)
    y_pred = torch.squeeze(y_pred, 1)
    y_pred = y_pred.permute(0, 4, 1, 2, 3).contiguous()
    y_true = nn.functional.one_hot(y_true, num_classes=num_clus)
    y_true = torch.squeeze(y_true, 1)
    y_true = y_true.permute(0, 4, 1, 2, 3).contiguous()
    intersection = y_pred * y_true
    intersection = intersection.sum(dim=[2, 3, 4])
    union = y_pred.sum(dim=[2, 3, 4]) + y_true.sum(dim=[2, 3, 4])
    dsc = (2.*intersection) / (union + 1e-5)
    return torch.mean(torch.mean(dsc, dim=1))

class MIND_loss(torch.nn.Module):
    def __init__(self, win=None):
        super(MIND_loss, self).__init__()
        self.win = win

    def pdist_squared(self, x):
        x = x.float()  # 添加这一行，确保输入为浮点型
        xx = (x ** 2).sum(dim=1).unsqueeze(2)
        yy = xx.permute(0, 2, 1)
        dist = xx + yy - 2.0 * torch.bmm(x.permute(0, 2, 1), x)
        dist[dist != dist] = 0
        dist = torch.clamp(dist, 0.0, np.inf)
        return dist

    def MINDSSC(self, img, radius=2, dilation=2):
        kernel_size = radius * 2 + 1
        six_neighbourhood = torch.tensor([[0, 1, 1],
                                          [1, 1, 0],
                                          [1, 0, 1],
                                          [1, 1, 2],
                                          [2, 1, 1],
                                          [1, 2, 1]], dtype=torch.long, device=img.device)

        dist = self.pdist_squared(six_neighbourhood.t().unsqueeze(0).float()).squeeze(0)
        # 替换 in-place 赋值
        dist = torch.where(torch.isnan(dist), torch.zeros_like(dist), dist)
        dist = torch.clamp(dist, 0.0, np.inf)

        x, y = torch.meshgrid(torch.arange(6, device=img.device), torch.arange(6, device=img.device), indexing='ij')
        mask = ((x > y).view(-1) & (dist == 2).view(-1))

        idx_shift1 = six_neighbourhood.unsqueeze(1).repeat(1, 6, 1).view(-1, 3)[mask, :]
        idx_shift2 = six_neighbourhood.unsqueeze(0).repeat(6, 1, 1).view(-1, 3)[mask, :]

        num_kernels = idx_shift1.shape[0]
        mshift1 = torch.zeros(num_kernels, 1, 3, 3, 3, device=img.device)
        mshift2 = torch.zeros(num_kernels, 1, 3, 3, 3, device=img.device)

        flat_indices1 = idx_shift1[:, 0] * 9 + idx_shift1[:, 1] * 3 + idx_shift1[:, 2]
        flat_indices2 = idx_shift2[:, 0] * 9 + idx_shift2[:, 1] * 3 + idx_shift2[:, 2]
        offset1 = torch.arange(num_kernels, device=img.device) * 27
        offset2 = torch.arange(num_kernels, device=img.device) * 27
        global_idx1 = offset1 + flat_indices1
        global_idx2 = offset2 + flat_indices2

        mshift1.view(-1).scatter_(0, global_idx1, torch.ones_like(global_idx1, dtype=mshift1.dtype))
        mshift2.view(-1).scatter_(0, global_idx2, torch.ones_like(global_idx2, dtype=mshift2.dtype))

        rpad1 = nn.ReplicationPad3d(dilation)
        rpad2 = nn.ReplicationPad3d(radius)

        conv1 = F.conv3d(rpad1(img), mshift1, dilation=dilation)
        conv2 = F.conv3d(rpad1(img), mshift2, dilation=dilation)
        ssd = F.avg_pool3d(rpad2((conv1 - conv2) ** 2), kernel_size, stride=1)

        mind = ssd - torch.min(ssd, dim=1, keepdim=True)[0]
        mind_var = torch.mean(mind, dim=1, keepdim=True)
        mind_var = torch.clamp(mind_var, (mind_var.mean() * 0.001).item(), (mind_var.mean() * 1000).item())
        # 关键修改：使用非 in-place 除法
        mind = mind / mind_var
        mind = torch.exp(-mind)

        order = torch.tensor([6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3], device=img.device, dtype=torch.long)
        mind = mind[:, order, :, :, :]
        return mind

    def forward(self, y_pred, y_true):
        return torch.mean((self.MINDSSC(y_pred) - self.MINDSSC(y_true)) ** 2)


def gradient_loss(s, penalty='l2'):
    dy = torch.abs(s[:, :, 1:, :, :] - s[:, :, :-1, :, :])
    dx = torch.abs(s[:, :, :, 1:, :] - s[:, :, :, :-1, :])
    dz = torch.abs(s[:, :, :, :, 1:] - s[:, :, :, :, :-1])

    if (penalty == 'l2'):
        dy = dy * dy
        dx = dx * dx
        dz = dz * dz

    d = torch.mean(dx) + torch.mean(dy) + torch.mean(dz)
    return d / 3.0

def ncc_loss(I, J, win=None):
    '''
    输入大小是[B,C,D,W,H]格式的，在计算ncc时用卷积来实现指定窗口内求和
    '''
    ndims = len(list(I.size())) - 2
    assert ndims in [1, 2, 3], "volumes should be 1 to 3 dimensions. found: %d" % ndims
    if win is None:
        win = [9] * ndims
    sum_filt = torch.ones([1, 1, *win]).to("cuda:{}".format(0))
    pad_no = math.floor(win[0] / 2)
    stride = [1] * ndims
    padding = [pad_no] * ndims
    I_var, J_var, cross = compute_local_sums(I, J, sum_filt, stride, padding, win)
    cc = cross * cross / (I_var * J_var + 1e-5)
    return -1 * torch.mean(cc)

def compute_local_sums(I, J, filt, stride, padding, win):
    I2, J2, IJ = I * I, J * J, I * J
    I_sum = F.conv3d(I, filt, stride=stride, padding=padding)
    J_sum = F.conv3d(J, filt, stride=stride, padding=padding)
    I2_sum = F.conv3d(I2, filt, stride=stride, padding=padding)
    J2_sum = F.conv3d(J2, filt, stride=stride, padding=padding)
    IJ_sum = F.conv3d(IJ, filt, stride=stride, padding=padding)
    win_size = np.prod(win)
    u_I = I_sum / win_size
    u_J = J_sum / win_size
    cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
    I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
    J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size
    return I_var, J_var, cross

def main():
    seed_value = 42
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)

    #device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    batch_size = 1

    #需要调整1
    train_dir1 = '/root/autodl-tmp/MR_US/train/mr_images/'
    train_dir2 = '/root/autodl-tmp/MR_US/train/us_images/'
    val_dir1 = '/root/autodl-tmp/MR_US/val/mr_images/'
    val_dir2 = '/root/autodl-tmp/MR_US/val/us_images/'

    weights = [1, 0.01] # loss weights
    log_name = "TM_1_0.01MIND_3mindgenfusion_crossatten_mr2us"
    print("log_name: ", log_name)
    f = open(os.path.join("/root/MR2US/TM_us2mr/logs", log_name + ".txt"), "w")
    lr = 0.0001 # learning rate
    epoch_start = 0
    max_epoch = 500 #max traning epoch
    cont_training = False #if continue training

    '''
    Initialize model
    '''
    config = CONFIGS_TM['TransMorph']
    model = TransMorph.TransMorph_genfusion_crossatten(config)
    model.cuda()

    '''
    Initialize spatial transformation function
    '''
    reg_model = utils.register_model(config.img_size, 'nearest')
    reg_model.cuda()
    reg_model_bilin = utils.register_model(config.img_size, 'bilinear')
    reg_model_bilin.cuda()

    '''
    If continue from previous training
    '''
    if cont_training:
        epoch_start = 0
        model_dir = 'experiments/'+save_dir
        updated_lr = round(lr * np.power(1 - (epoch_start) / max_epoch,0.9),8)
        best_model = torch.load(model_dir + natsorted(os.listdir(model_dir))[-2])['state_dict']
        print('Model: {} loaded!'.format(natsorted(os.listdir(model_dir))[-2]))
        model.load_state_dict(best_model)
    else:
        updated_lr = lr

    '''
    Initialize training
    '''

    train_set = datasets.JHUBrainDataset(glob.glob(train_dir1 + '*.nii.gz'), glob.glob(train_dir2 + '*.nii.gz'))
    val_set = datasets.JHUBrainInferDataset(glob.glob(val_dir1 + '*.nii.gz'), glob.glob(val_dir2 + '*.nii.gz'))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)


    optimizer = optim.Adam(model.parameters(), lr=updated_lr, weight_decay=0, amsgrad=True)
    gen_fn = MIND_loss()
    sim_loss_fn = MIND_loss()
    grad_loss_fn = gradient_loss
    best_dsc = 0

    for epoch in range(epoch_start, max_epoch):

        print('Training Starts')
        '''
        Training
        '''
        loss_all = utils.AverageMeter()
        idx = 0
        for data in train_loader:
            idx += 1
            model.train()
            adjust_learning_rate(optimizer, epoch, max_epoch, lr)
            #data = data.to(device).float()
            data = [t.cuda() for t in data]
            x = data[0].float()
            y = data[1].float()
            x_in = torch.cat((x,y), dim=1)
            x_moved, flow, pseudo_t2 = model(x_in)
            sim_loss = sim_loss_fn(x_moved, y)
            grad_loss = grad_loss_fn(flow)
            gen_loss = gen_fn(pseudo_t2, y)

            loss = sim_loss + 0.01 * grad_loss+ 3 * gen_loss
            # compute gradient and do SGD step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print("%d, %f, %f, %f, %f" % (epoch,  loss.item(), sim_loss.item(), grad_loss.item(), gen_loss.item()), file=f)
            print("%d, %f, %f, %f, %f" % (epoch, loss.item(), sim_loss.item(), grad_loss.item(), gen_loss.item()))
        '''
        Validation
        '''
        eval_dsc = utils.AverageMeter()
        with torch.no_grad():
            for data in val_loader:
                model.eval()
                data = [t.cuda() for t in data]
                x = data[0].float()
                y = data[1].float()
                x_seg = data[2].float()
                y_seg = data[3].float()
                x_in = torch.cat((x, y), dim=1)
                #grid_img = mk_grid_img(8, 1, config.img_size)
                x_moved, flow, pseudo_t2 = model(x_in)
                def_out = reg_model([x_seg.cuda().float(), flow.cuda()])
                #def_grid = reg_model_bilin([grid_img.float(), output[1].cuda()])
                dsc = dice_val(def_out.cpu().detach().long(), y_seg.cpu().detach().long(), 2)
                eval_dsc.update(dsc.item(), x.size(0))
                print(eval_dsc.avg)
        best_dsc = max(eval_dsc.avg, best_dsc)
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_dsc': best_dsc,
            'optimizer': optimizer.state_dict(),
        }, save_dir='/root/autodl-tmp/result/TM_1_0.01MIND_3mindgenfusion_crossatten_mr2us/', filename='dsc{:.3f}_epoch{}.pth.tar'.format(eval_dsc.avg, epoch+1))

        '''
        pred_fig = comput_fig(def_out)
        grid_fig = comput_fig(def_grid)
        x_fig = comput_fig(x_seg)
        tar_fig = comput_fig(y_seg)
        writer.add_figure('Grid', grid_fig, epoch)
        plt.close(grid_fig)
        writer.add_figure('input', x_fig, epoch)
        plt.close(x_fig)
        writer.add_figure('ground truth', tar_fig, epoch)
        plt.close(tar_fig)
        writer.add_figure('prediction', pred_fig, epoch)
        plt.close(pred_fig)
        '''
        loss_all.reset()


def comput_fig(img):
    img = img.detach().cpu().numpy()[0, 0, 48:64, :, :]
    fig = plt.figure(figsize=(12,12), dpi=180)
    for i in range(img.shape[0]):
        plt.subplot(4, 4, i + 1)
        plt.axis('off')
        plt.imshow(img[i, :, :], cmap='gray')
    fig.subplots_adjust(wspace=0, hspace=0)
    return fig

def adjust_learning_rate(optimizer, epoch, MAX_EPOCHES, INIT_LR, power=0.9):
    for param_group in optimizer.param_groups:
        param_group['lr'] = round(INIT_LR * np.power( 1 - (epoch) / MAX_EPOCHES ,power),8)

def mk_grid_img(grid_step, line_thickness=1, grid_sz=(160, 160, 96)):
    grid_img = np.zeros(grid_sz)
    for j in range(0, grid_img.shape[1], grid_step):
        grid_img[:, j+line_thickness-1, :] = 1
    for i in range(0, grid_img.shape[2], grid_step):
        grid_img[:, :, i+line_thickness-1] = 1
    grid_img = grid_img[None, None, ...]
    grid_img = torch.from_numpy(grid_img).cuda()
    return grid_img


def save_checkpoint(state, save_dir='models', filename='checkpoint.pth.tar', max_model_num=3):
    model_lists = natsorted(glob.glob(save_dir+  '*'))
    while len(model_lists) > max_model_num:
        os.remove(model_lists[0])
        model_lists = natsorted(glob.glob(save_dir + '*'))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    torch.save(state, save_dir+filename)

if __name__ == '__main__':
    '''
    GPU configuration
    '''
    GPU_iden = 0
    GPU_num = torch.cuda.device_count()
    print('Number of GPU: ' + str(GPU_num))
    for GPU_idx in range(GPU_num):
        GPU_name = torch.cuda.get_device_name(GPU_idx)
        print('     GPU #' + str(GPU_idx) + ': ' + GPU_name)
    torch.cuda.set_device(GPU_iden)
    GPU_avai = torch.cuda.is_available()
    print('Currently using: ' + torch.cuda.get_device_name(GPU_iden))
    print('If the GPU is available? ' + str(GPU_avai))
    main()