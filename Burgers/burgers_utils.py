import torch 
import torch.nn as nn 
import numpy as np 
import time
import scipy 
import torch.nn.functional as F 
import matplotlib.pyplot as plt 
import math


def make_dataset(dataset='1', k_rel=1024, u_rel=1024, num_train=1000, num_test=100):
    r_k, r_u = (1024-1) // (k_rel-1), (1024-1) // (u_rel-1)
    raw_data = scipy.io.loadmat('./data/Burgers_' + dataset + '.mat') 

    k_train_set = torch.nan_to_num(torch.tensor(raw_data['input_train'][:num_train,::r_k][:,:k_rel], dtype=torch.float))
    u_train_set = torch.nan_to_num(torch.tensor(raw_data['output_train'][:num_train,::r_u][:,:u_rel], dtype=torch.float))
    k_test_set = torch.nan_to_num(torch.tensor(raw_data['input_test'][:num_test,::r_k][:,:k_rel], dtype=torch.float))
    u_test_set = torch.nan_to_num(torch.tensor(raw_data['output_test'][:num_test,::r_u][:,:u_rel], dtype=torch.float))

    return k_train_set, u_train_set, k_test_set, u_test_set

class CustomIterator:
    def __init__(self, dataloader, device):
        self.dataloader = dataloader
        self.iterator = iter(self.dataloader)
        self.device = device

    def __next__(self):
        try:
            k, u = next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.dataloader)
            k, u = next(self.iterator)
        return k.to(self.device), u.to(self.device)
    
def make_recset(k_train_src, u_train_src, OT_map):
    freeze(OT_map)

    k_train_rec = []
    u_train_rec = []
    with torch.no_grad():
        for _, (k, u) in enumerate(zip(k_train_src, u_train_src)):
            k = torch.unsqueeze(k, dim=0); u = torch.unsqueeze(u, dim=0)
            k_src_rec, u_src_rec = OT_map(k, u)
            k_train_rec.append(k_src_rec)
            u_train_rec.append(u_src_rec)
    k_train_rec = torch.cat(k_train_rec, dim=0)
    u_train_rec = torch.cat(u_train_rec, dim=0)
    return k_train_rec, u_train_rec

################################################################
#  1d fourier layer
################################################################
class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1):
        super(SpectralConv1d, self).__init__()
        """
        1D Fourier layer. It does FFT, linear transform, and Inverse FFT.    
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  #Number of Fourier modes to multiply, at most floor(N/2) + 1

        self.scale = (1 / (in_channels*out_channels)) 
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul1d(self, input, weights):
        # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        #Compute Fourier coeffcients up to factor of e^(- something constant)
        x_ft = torch.fft.rfft(x) 

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1)//2 + 1,  device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :self.modes1] = self.compl_mul1d(x_ft[:, :, :self.modes1], self.weights1)

        #Return to physical space
        x = torch.fft.irfft(out_ft, n=x.size(-1))
        return x

class FNO1d(nn.Module):
    def __init__(self, modes, width):
        super(FNO1d, self).__init__()

        """
        The overall network. It contains 4 layers of the Fourier layer.
        1. Lift the input to the desire channel dimension by self.fc0 .
        2. 4 layers of the integral operators u' = (W + K)(u).
            W defined by self.w; K defined by self.conv .
        3. Project from the channel space to the output space by self.fc1 and self.fc2 .
        
        input: the solution of the initial condition and location (a(x), x)
        input shape: (batchsize, x=s, c=2)
        output: the solution of a later timestep
        output shape: (batchsize, x=s, c=1)
        """

        self.modes1 = modes
        self.width = width
        self.padding = 2 # pad the domain if input is non-periodic
        self.fc0 = nn.Linear(2, self.width) # input channel is 2: (a(x), x)

        self.conv0 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv2 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv3 = SpectralConv1d(self.width, self.width, self.modes1)

        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)
        self.bn0 = torch.nn.BatchNorm1d(self.width)
        self.bn1 = torch.nn.BatchNorm1d(self.width)
        self.bn2 = torch.nn.BatchNorm1d(self.width)
        self.bn3 = torch.nn.BatchNorm1d(self.width)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.unsqueeze(x,2)
        grid = self.get_grid(x.shape, x.device) 
        x = torch.cat((x, grid), dim=-1) 
        x = self.fc0(x) 
        x = x.permute(0, 2, 1) 
        # x = F.pad(x, [0,self.padding]) # pad the domain if input is non-periodic

        x1 = self.conv0(x) 
        x2 = self.w0(x) 
        x = x1 + x2 
        x = self.bn0(x)
        x = F.gelu(x) 

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = self.bn1(x)
        x = F.gelu(x)

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = self.bn2(x)
        x = F.gelu(x)

        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2
        x = self.bn3(x)

        # x = x[..., :-self.padding] # pad the domain if input is non-periodic
        x = x.permute(0, 2, 1) 
        x = self.fc1(x) 
        x = F.gelu(x)
        x = self.fc2(x)
        return x

    def get_grid(self, shape, device):
        batchsize, size_x = shape[0], shape[1]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
        return gridx.to(device)

def test_val(G_net, test_loader, device):
    G_net.eval()
    
    loss_test = 0.0
    count = 0
    with torch.no_grad():
        for k_test, u_test in test_loader:
            bs = k_test.shape[0]
            k_test, u_test = k_test.to(device), u_test.to(device)
            u_pred_test = G_net(k_test)
            loss_test += torch.sum(torch.norm(u_pred_test.reshape(bs,-1) - u_test.reshape(bs,-1), p=2, dim=1) / torch.norm(u_test.reshape(bs,-1), p=2, dim=1)) 
            count += bs
    return (loss_test.item() / count)

def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()    
    
def unfreeze(model):
    for p in model.parameters():
        p.requires_grad_(True)
    model.train(True)

def check_exception_cost(t):
    if math.isnan(t):
        raise ValueError("Cost becomes NaN.")
    if math.isinf(t):
        raise ValueError("Cost becomes Inf.")
    return

class Branch(nn.Module):
    def __init__(self, p):
        super(Branch, self).__init__()
        self.p = p
        self.fc_layer1 = nn.Sequential(nn.Linear(1024, 512), nn.ReLU())
        self.fc_layer2 = nn.Sequential(nn.Linear(512, 256), nn.ReLU())
        self.fc_layer3 = nn.Sequential(nn.Linear(256, 128), nn.ReLU())
        self.fc_layer4 = nn.Linear(128, p)

        self.fc_fea = nn.Sequential(self.fc_layer1, self.fc_layer2, self.fc_layer3)
        self.fc_pre = self.fc_layer4

    def forward(self, x):
        x_fea = self.fc_fea(x)
        x_pre = self.fc_pre(x_fea)
        return x_pre

class Trunk(nn.Module):
    def __init__(self, p):
        super(Trunk, self).__init__()
        self.p = p
        self.fc1 = nn.Sequential(nn.Linear(1, 128), nn.LeakyReLU())
        self.fc2 = nn.Sequential(nn.Linear(128, 128), nn.LeakyReLU())
        self.fc3 = nn.Sequential(nn.Linear(128, 128), nn.LeakyReLU())
        self.fc4 = nn.Linear(128, p)
        
        self.fc_fea = nn.Sequential(self.fc1, self.fc2, self.fc3)
        self.fc_pre = self.fc4

    def forward(self, x):
        x_fea = self.fc_fea(x)
        x_pre = self.fc_pre(x_fea)
        return x_pre

class NeuralOT(nn.Module):
    def __init__(self):
        super(NeuralOT, self).__init__()
        self.p = 100
        self.Tk_branch_net = Branch(self.p)
        self.Tk_trunk_net = Trunk(self.p)
        self.Tu_branch_net = Branch(self.p)
        self.Tu_trunk_net = Trunk(self.p)

    def forward(self, k, u):
        bs, k_rel, u_rel = k.shape[0], k.shape[-1], u.shape[-1]
        grid = self.get_grid(k.shape, k.device)

        kt_branch = self.Tk_branch_net(k)  
        kt_trunk = self.Tk_trunk_net(grid)  
        kt_B = kt_branch.view(bs, 1, self.p).repeat(1, k_rel, 1)
        kt_T = kt_trunk.view(1, k_rel, self.p).repeat(bs, 1, 1)
        kt = torch.sum((kt_B * kt_T), dim=-1)

        ut_branch = self.Tu_branch_net(u)  
        ut_trunk = self.Tu_trunk_net(grid)  
        ut_B = ut_branch.view(bs, 1, self.p).repeat(1, u_rel, 1)
        ut_T = ut_trunk.view(1, u_rel, self.p).repeat(bs, 1, 1)
        ut = torch.sum((ut_B * ut_T), dim=-1)

        return kt, ut

    def get_grid(self, shape, device):
        size_x= shape[-1] 

        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(size_x, 1)

        return gridx.to(device)

class Potential(nn.Module):
    def __init__(self):
        super(Potential, self).__init__()
        self.fc_layer1 = nn.Sequential(nn.Linear(1024, 128), nn.ReLU())
        self.fc_layer2 = nn.Sequential(nn.Linear(128, 128), nn.ReLU())
        self.flatten = nn.Flatten()
        self.fc_layer3 = nn.Sequential(nn.Linear(256, 128), nn.Tanh())
        self.fc_layer4 = nn.Linear(128, 1)

    def forward(self, k, u):
        x = torch.cat((k.unsqueeze(1),u.unsqueeze(1)), dim=1)       
        x_fc1 = self.fc_layer1(x)
        x_fc2 = self.fc_layer2(x_fc1)
        x_fla = self.flatten(x_fc2)
        x_fc3 = self.fc_layer3(x_fla)
        x_fc4 = self.fc_layer4(x_fc3)
        return x_fc4

class Potential_pos(nn.Module):
    def __init__(self):
        super(Potential_pos, self).__init__()
        self.fc_layer1 = nn.Sequential(nn.Linear(1024, 128), nn.ReLU())
        self.fc_layer2 = nn.Sequential(nn.Linear(128, 128), nn.ReLU())
        self.flatten = nn.Flatten()
        self.fc_layer3 = nn.Sequential(nn.Linear(256, 128), nn.Tanh())
        self.fc_layer4 = nn.Linear(128, 1)
        self.softplus = nn.Softplus()

    def forward(self, k, u):
        x = torch.cat((k.unsqueeze(1),u.unsqueeze(1)), dim=1)     
        x_fc1 = self.fc_layer1(x)
        x_fc2 = self.fc_layer2(x_fc1)
        x_fla = self.flatten(x_fc2)
        x_fc3 = self.fc_layer3(x_fla)
        x_fc4 = self.fc_layer4(x_fc3)
        
        # x_fc = self.softplus(x_fc4)
        x_fc = x_fc4 ** 2
        return x_fc

def plot_surface_grid(k_src, u_src, k_rec, u_rec, k_tgt, u_tgt, plt_num, save_path):
    fig, axes = plt.subplots(plt_num, 6)
    fig.set_size_inches(30, int(plt_num * 5))
    plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.9, wspace=0.1, hspace=0.1)

    k_rel_src = k_src.shape[-1]
    u_rel_src = u_src.shape[-1]
    k_rel_tgt = k_tgt.shape[-1]
    u_rel_tgt = u_tgt.shape[-1]

    for i in range(plt_num):
        # k of source
        ax = axes[i][0]
        ax.axis('off')
        Z = k_src[i, :].clone().detach().cpu().numpy()
        ax.plot(Z, label='k_src', color='blue')
        ax.fill_between(np.arange(k_rel_src), Z, color='blue', alpha=0.1)

        # k reconstructed on target
        ax = axes[i][1]
        ax.axis('off')
        Z = k_rec[i, :].clone().detach().cpu().numpy()
        ax.plot(Z, label='k_rec', color='orange')
        ax.fill_between(np.arange(k_rel_tgt), Z, color='orange', alpha=0.1)

        # k on target
        ax = axes[i][2]
        ax.axis('off')
        Z = k_tgt[i, :].clone().detach().cpu().numpy()
        ax.plot(Z, label='k_tgt', color='green')
        ax.fill_between(np.arange(k_rel_tgt), Z, color='green', alpha=0.1)

        # u of source
        ax = axes[i][3]
        ax.axis('off')
        Z = u_src[i, :].clone().detach().cpu().numpy()
        ax.plot(Z, label='u_src', color='red')
        ax.fill_between(np.arange(u_rel_src), Z, color='red', alpha=0.1)

        # u reconstructed on target
        ax = axes[i][4]
        ax.axis('off')
        Z = u_rec[i, :].clone().detach().cpu().numpy()
        ax.plot(Z, label='u_rec', color='purple')
        ax.fill_between(np.arange(u_rel_tgt), Z, color='purple', alpha=0.1)

        # u on target
        ax = axes[i][5]
        ax.axis('off')
        Z = u_tgt[i, :].clone().detach().cpu().numpy()
        ax.plot(Z, label='u_tgt', color='brown')
        ax.fill_between(np.arange(u_rel_tgt), Z, color='brown', alpha=0.1)

    # plt.show()
    plt.savefig(save_path)


def calculate_statistics(k_set, u_set):
    k_set, u_set = k_set.detach().cpu().numpy(), u_set.detach().cpu().numpy()
    mean_k = np.mean(k_set, axis=0)
    cov_k = np.cov(k_set, rowvar=False)
    mean_u = np.mean(u_set, axis=0)
    cov_u = np.cov(u_set, rowvar=False)
    return mean_k, cov_k, mean_u, cov_u

def calculate_fid(mean1, cov1, mean2, cov2):
    mean1 = torch.from_numpy(mean1).float()
    cov1 = torch.from_numpy(cov1).float()
    mean2 = torch.from_numpy(mean2).float()
    cov2 = torch.from_numpy(cov2).float()

    mean_diff = (mean1 - mean2).pow(2).sum()
    cov_mean = scipy.linalg.sqrtm(cov1 @ cov2)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real
    fid = mean_diff + torch.trace(cov1 + cov2 - 2 * cov_mean)
    return fid.item()

def get_fid(k_set_src, u_set_src, k_set_tgt, u_set_tgt, OT_map, device):
    
    k_set_rec, u_set_rec = OT_map(k_set_src.to(device),u_set_src.to(device))
    k_set_tgt, u_set_tgt = k_set_tgt.to(device), u_set_tgt.to(device)

    mean_k_rec, cov_k_rec, mean_u_rec, cov_u_rec = calculate_statistics(k_set_rec, u_set_rec)
    mean_k_tgt, cov_k_tgt, mean_u_tgt, cov_u_tgt = calculate_statistics(k_set_tgt, u_set_tgt)

    fid_k = calculate_fid(mean_k_rec, cov_k_rec, mean_k_tgt, cov_k_tgt)
    fid_u = calculate_fid(mean_u_rec, cov_u_rec, mean_u_tgt, cov_u_tgt)

    return fid_k, fid_u