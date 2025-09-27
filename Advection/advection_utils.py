import torch 
import torch.nn as nn 
import torchvision.models as models
import numpy as np 
import scipy 
import matplotlib.pyplot as plt 
import math

def make_dataset2d(dataset='q', u_rel=100, t_step=50, num_train=1000, num_test=100):
    raw_data = np.load('./data/Advection_' + dataset + '.npz') 

    x, t = raw_data["x"], raw_data["t"] # u_rel; t
    u_train, u_test = raw_data["u_train"][:num_train,:,:], raw_data["u_test"][:num_test,:,:]  # (N, nt, nx)

    k_train = np.repeat(np.expand_dims(u_train[:, 0, :], axis=[1,3]), t_step, axis=1)  # (N, nx)-->(N, nt, nx, 1)
    x_train = np.repeat(np.repeat(np.reshape(x, (1, 1, u_rel, 1)), num_train, axis=0), t_step, axis=1) # (N, nt, nx, 1)
    t_train = np.repeat(np.repeat(np.reshape(t, (1, t_step, 1, 1)), num_train, axis=0), u_rel, axis=2) # (nt)-->(N, nt, nx, 1)
    k_train = np.concatenate((k_train, t_train, x_train), axis=-1) # (N, nt, nx, 3)
    k_train = torch.tensor(k_train, dtype=torch.float); u_train = torch.tensor(u_train, dtype=torch.float)

    k_test = np.repeat(np.expand_dims(u_test[:, 0, :], axis=[1,3]), t_step, axis=1)  # (N, nx)-->(N, nt, nx, 1)
    x_test = np.repeat(np.repeat(np.reshape(x, (1, 1, u_rel, 1)), num_test, axis=0), t_step, axis=1) # (N, nt, nx, 1)
    t_test = np.repeat(np.repeat(np.reshape(t, (1, t_step, 1, 1)), num_test, axis=0), u_rel, axis=2) # (nt)-->(N, nt, nx, 1)
    k_test = np.concatenate((k_test, t_test, x_test), axis=-1) # (N, nt, nx, 3)
    k_test = torch.tensor(k_test, dtype=torch.float); u_test = torch.tensor(u_test, dtype=torch.float)

    return k_train, u_train, k_test, u_test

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
            k = k.unsqueeze(0); u = u.unsqueeze(0)
            k_src_rec, u_src_rec = OT_map(k, u)
            k_train_rec.append(k_src_rec)
            u_train_rec.append(u_src_rec)
    k_train_rec = torch.cat(k_train_rec, dim=0)
    u_train_rec = torch.cat(u_train_rec, dim=0)
    return k_train_rec, u_train_rec

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv_layer1 = nn.Sequential(nn.Conv2d(1, 16, 3, stride=1), nn.ReLU(), nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv_layer2 = nn.Sequential(nn.Conv2d(16, 16, 3, stride=1), nn.ReLU(), nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv_layer3 = nn.Sequential(nn.Conv2d(16, 16, 3, stride=1), nn.ReLU(), nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv_layer4 = nn.Sequential(nn.Conv2d(16, 64, 3, stride=1), nn.ReLU(), nn.AvgPool2d(kernel_size=2, stride=2))
        self.flatten = nn.Flatten()
        self.fc_layer1 = nn.Sequential(nn.Linear(256, 512), nn.Tanh())
        self.fc_layer2 = nn.Sequential(nn.Linear(512, 256), nn.Tanh())
        self.fc_layer3 = nn.Linear(256, 150)

        self.backbone = nn.Sequential(self.conv_layer1, self.conv_layer2, self.conv_layer3, self.conv_layer4)
        self.finetune_layer = nn.Sequential(self.fc_layer1, self.fc_layer2, self.fc_layer3)

    def forward(self, x):
        x_conv1 = self.conv_layer1(x)
        x_conv2 = self.conv_layer2(x_conv1)
        x_conv3 = self.conv_layer3(x_conv2)
        x_conv = self.conv_layer4(x_conv3)
        
        x_fla = self.flatten(x_conv)
        x_fc1 = self.fc_layer1(x_fla)
        x_fc2 = self.fc_layer2(x_fc1)
        x_fc3 = self.fc_layer3(x_fc2)

        return x_fc3
      
class FNN(nn.Module):
    def __init__(self):
        super(FNN, self).__init__()

        self.fc1 = nn.Sequential(nn.Linear(2, 128), nn.LeakyReLU())
        self.fc2 = nn.Sequential(nn.Linear(128, 128), nn.LeakyReLU())
        self.fc3 = nn.Sequential(nn.Linear(128, 128), nn.LeakyReLU())
        self.fc4 = nn.Linear(128, 150)
        
        self.fc_fea = nn.Sequential(self.fc1, self.fc2, self.fc3)
        self.fc_pre = self.fc4 

    def forward(self, x):
        x_fea = self.fc_fea(x)
        x_pre = self.fc_pre(x_fea)
        return x_pre

class GOperator(nn.Module):
    def __init__(self):
        super(GOperator, self).__init__()
        self.p = 150
        self.branch_net = CNN()
        self.trunk_net = FNN()

    def forward(self, k):
        bs, t_step, u_rel = k.shape[0], k.shape[1], k.shape[2]
        grid = k[0,:,:,-2:]
        k = k[:,:,:,0].view(bs,1,t_step,u_rel)
        u_branch = self.branch_net(k) # (bs, p)
        u_trunk = self.trunk_net(grid) # (rel, rel, p)
        u_B = u_branch.view(bs, 1, 1, self.p).repeat(1, t_step, u_rel, 1) # (bs, rel, rel, p)
        u_T = u_trunk.view(1, t_step, u_rel, self.p).repeat(bs, 1, 1, 1) # (bs, rel, rel, p)
        u_pred = torch.sum((u_B * u_T), dim=-1) # (bs, rel, rel)

        return u_pred

class NeuralOT(nn.Module):
    def __init__(self):
        super(NeuralOT, self).__init__()
        self.p = 150
        self.Tk_branch_net = CNN()
        self.Tk_trunk_net = FNN()
        self.Tu_branch_net = CNN()
        self.Tu_trunk_net = FNN()

    def forward(self, k, u):
        bs, t_step, u_rel = k.shape[0], k.shape[1], k.shape[2] 
        grid = k[0,:,:,-2:] 
        k = k[:,:,:,0].view(bs,1,t_step,u_rel)
        u = u.unsqueeze(1) # (bs,t,rel)->(bs,1,t,rel)

        kt_branch = self.Tk_branch_net(k) # (bs, p)
        kt_trunk = self.Tk_trunk_net(grid) # (rel, rel, p)
        kt_B = kt_branch.view(bs, 1, 1, self.p).repeat(1, t_step, u_rel, 1) # (bs, rel, rel, p)
        kt_T = kt_trunk.view(1, t_step, u_rel, self.p).repeat(bs, 1, 1, 1) # (bs, rel, rel, p)
        kt = torch.sum((kt_B * kt_T), dim=-1) # (bs, rel, rel)
        kt = torch.cat((kt.unsqueeze(3), grid.unsqueeze(0).repeat(bs,1,1,1)),dim=-1)

        ut_branch = self.Tu_branch_net(u) # (bs, p)
        ut_trunk = self.Tu_trunk_net(grid) # (rel, rel, p)
        ut_B = ut_branch.view(bs, 1, 1, self.p).repeat(1, t_step, u_rel, 1) # (bs, rel, rel, p)
        ut_T = ut_trunk.view(1, t_step, u_rel, self.p).repeat(bs, 1, 1, 1) # (bs, rel, rel, p)
        ut = torch.sum((ut_B * ut_T), dim=-1) # (bs, rel, rel)

        return kt, ut
        
class Potential(nn.Module):
    def __init__(self):
        super(Potential, self).__init__()
        self.conv_layer1 = nn.Sequential(nn.Conv2d(4, 16, 3, stride=1), nn.ReLU(), nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv_layer2 = nn.Sequential(nn.Conv2d(16, 16, 3, stride=1), nn.ReLU(), nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv_layer3 = nn.Sequential(nn.Conv2d(16, 16, 3, stride=1), nn.ReLU(), nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv_layer4 = nn.Sequential(nn.Conv2d(16, 64, 3, stride=1), nn.ReLU(), nn.AvgPool2d(kernel_size=2, stride=2))
        self.flatten = nn.Flatten()
        self.fc_layer1 = nn.Sequential(nn.Linear(256, 512), nn.Tanh())
        self.fc_layer2 = nn.Sequential(nn.Linear(512, 256), nn.Tanh())
        self.fc_layer3 = nn.Linear(256, 1)

    def forward(self, k, u):
        k = k.permute(0,3,1,2) # (bs,t,rel,3)->(bs,3,t,rel)
        u = u.unsqueeze(1) # (bs,t,rel)->(bs,1,t,rel)
        x = torch.cat((k,u), dim=1)
        x_conv1 = self.conv_layer1(x)
        x_conv2 = self.conv_layer2(x_conv1)
        x_conv3 = self.conv_layer3(x_conv2)
        x_conv = self.conv_layer4(x_conv3)
        
        x_fla = self.flatten(x_conv)
        x_fc1 = self.fc_layer1(x_fla)
        x_fc2 = self.fc_layer2(x_fc1)
        x_fc3 = self.fc_layer3(x_fc2)

        return x_fc3

def test_val(G_net, test_loader, device):
    G_net.eval()
    
    loss_test = 0.0
    count = 0
    with torch.no_grad():
        for k_test, u_test in test_loader:
            bs = k_test.shape[0]
            k_test, u_test = k_test.to(device), u_test.to(device)
            u_pred = G_net(k_test)

            loss_test += torch.sum(torch.norm(u_pred.reshape(bs,-1) - u_test.reshape(bs,-1), p=2, dim=1) / torch.norm(u_test.reshape(bs,-1), p=2, dim=1)) 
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

def plot_surface_grid(k_src, u_src, k_rec, u_rec, k_tgt, u_tgt, plt_num, save_path):
    fig, axes = plt.subplots(plt_num, 6)
    fig.set_size_inches(30,int(plt_num*5)); plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.9, wspace=0.1, hspace=0.1)
    t_step, u_rel = k_src.shape[1], k_src.shape[2]

    t = np.arange(t_step) 
    x = np.arange(u_rel)
    T, X = np.meshgrid(x, t)

    for i in range(plt_num):
        # k of source
        ax = axes[i][0]
        # ax.set_title('k_src', fontsize=10)
        # ax.axis('equal')
        ax.axis('off') 
        Z = k_src[i,:,:,0].clone().detach().cpu().numpy().reshape(t_step,u_rel)
        surf = ax.contourf(T, X, Z, cmap='viridis')

        # k reconstructed on target
        ax = axes[i][1]
        # ax.set_title('k_rec', fontsize=10)
        # ax.axis('equal')
        ax.axis('off') 
        Z = k_rec[i,:,:,0].clone().detach().cpu().numpy().reshape(t_step,u_rel)
        surf = ax.contourf(T, X, Z, cmap='viridis')

        # k on target
        ax = axes[i][2]
        # ax.set_title('k_tgt', fontsize=10)
        # ax.axis('equal')
        ax.axis('off') 
        Z = k_tgt[i,:,:,0].clone().detach().cpu().numpy().reshape(t_step,u_rel)
        surf = ax.contourf(T, X, Z, cmap='viridis')

        # u of source
        ax = axes[i][3]
        # ax.set_title('u_src', fontsize=10)
        # ax.axis('equal')
        ax.axis('off') 
        Z = u_src[i,:,:].clone().detach().cpu().numpy().reshape(t_step,u_rel)
        surf = ax.contourf(T, X, Z, cmap='viridis')

        # u reconstructed on target
        ax = axes[i][4]
        # ax.set_title('u_rec', fontsize=10)
        # ax.axis('equal')
        ax.axis('off') 
        Z = u_rec[i,:,:].clone().detach().cpu().numpy().reshape(t_step,u_rel)
        surf = ax.contourf(T, X, Z, cmap='viridis')

        # u on target
        ax = axes[i][5]
        # ax.set_title('u_tgt', fontsize=10)
        # ax.axis('equal')
        ax.axis('off') 
        Z = u_tgt[i,:,:].clone().detach().cpu().numpy().reshape(t_step,u_rel)
        surf = ax.contourf(T, X, Z, cmap='viridis')

    # plt.show()
    plt.savefig(save_path)


class InceptionV3(nn.Module):
    def __init__(self):
        super(InceptionV3, self).__init__()
        inception = models.inception_v3(pretrained=True)
        self.block1 = nn.Sequential(
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2)
        )
        self.block2 = nn.Sequential(
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2)
        )
        self.block3 = nn.Sequential(
            inception.Mixed_5b,
            inception.Mixed_5c,
            inception.Mixed_5d,
            inception.Mixed_6a,
            inception.Mixed_6b,
            inception.Mixed_6c,
            inception.Mixed_6d,
            inception.Mixed_6e, 
            nn.AdaptiveAvgPool2d(output_size=(1, 1))
        )
        # self.block4 = nn.Sequential(
        #     inception.Mixed_7a,
        #     inception.Mixed_7b,
        #     inception.Mixed_7c,
        #     nn.AdaptiveAvgPool2d(output_size=(1, 1))
        # )

    def forward(self, x):
        # x = x.repeat(1,3,1,1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        # print(x.shape)
        # x = self.block4(x)
        x = x.view(x.size(0), -1)
        return x

def calculate_statistics(k_set, u_set, device):
    IV3 = InceptionV3().to(device)
    IV3.eval()
    all_features_k = []
    all_features_u = []
    with torch.no_grad():
        for _, (k, u) in enumerate(zip(k_set, u_set)):
            k = k.unsqueeze(0); u = u.unsqueeze(0)
            k = k.permute(0,3,1,2) # (bs,t,rel,3)->(bs,3,t,rel)
            u = u.unsqueeze(1);  u = u.repeat(1,3,1,1) # (bs,t,rel)->(bs,1,t,rel)->(bs,3,t,rel)
            features_k = IV3(k)
            features_u = IV3(u)
            all_features_k.append(features_k.cpu().numpy())
            all_features_u.append(features_u.cpu().numpy())
    all_features_k = np.concatenate(all_features_k, axis=0)
    all_features_u = np.concatenate(all_features_u, axis=0)
    mean_k = np.mean(all_features_k, axis=0)
    cov_k = np.cov(all_features_k, rowvar=False)
    mean_u = np.mean(all_features_u, axis=0)
    cov_u = np.cov(all_features_u, rowvar=False)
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

    mean_k_rec, cov_k_rec, mean_u_rec, cov_u_rec = calculate_statistics(k_set_rec, u_set_rec, device)
    mean_k_tgt, cov_k_tgt, mean_u_tgt, cov_u_tgt = calculate_statistics(k_set_tgt, u_set_tgt, device)

    fid_k = calculate_fid(mean_k_rec, cov_k_rec, mean_k_tgt, cov_k_tgt)
    fid_u = calculate_fid(mean_u_rec, cov_u_rec, mean_u_tgt, cov_u_tgt)

    return fid_k, fid_u