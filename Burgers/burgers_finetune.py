import torch
import torch.optim as optim
import numpy as np
import time
from datetime import datetime
import warnings
import argparse
from burgers_utils import make_dataset, CustomIterator, FNO1d, test_val

start_time = datetime.now()
############################# parameter ################################
torch.manual_seed(0)
np.random.seed(0)
warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser(description='PDE-DA experiment-pretrain')

parser.add_argument('--src', type=str, default='2', help='source domain')
parser.add_argument('--tgt', type=str, default='3', help='target domain')

parser.add_argument('--num_epoch', type=int, default=500, help='number of training epoch')
parser.add_argument('--num_train_src', type=int, default=1000, help='number of training samples of source domain')
parser.add_argument('--num_train_tgt', type=int, default=1000, help='number of labeled training samples of target domain')
parser.add_argument('--num_train_tgt_labeled', type=int, default=100, help='number of labeled training samples of target domain')

parser.add_argument('--num_val', type=int, default=10, help='number of test samples of source domain')
parser.add_argument('--num_test', type=int, default=100, help='number of test samples')

parser.add_argument('--batch_size', type=int, default=100, help='batch size of both domain')
parser.add_argument('--batch_size_test', type=int, default=100, help='batch size of both domain')

parser.add_argument('--k_rel_src', type=int, default=64, help='resolution of k(x) of source domain')
parser.add_argument('--k_rel_tgt', type=int, default=64, help='resolution of k(x) of target domain')
parser.add_argument('--u_rel_src', type=int, default=64, help='resolution of u(x) of source domain')
parser.add_argument('--u_rel_tgt', type=int, default=64, help='resolution of u(x) of target domain')

parser.add_argument('--lr', type=float, default=1e-3, help='learning rate of branch and trunk')

args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = min(args.num_train_tgt_labeled, args.batch_size)

val_loss = np.zeros((args.num_epoch+1, 1)) 
test_loss = np.zeros((args.num_epoch+1, 1)) 

modes = 16; width = 64
######################### load data ############################
k_train_tgt, u_train_tgt, k_test_tgt, u_test_tgt = make_dataset(dataset=args.tgt, k_rel=args.k_rel_tgt, u_rel=args.u_rel_tgt, num_train=args.num_train_tgt, num_test=args.num_test)

k_val_tgt = k_train_tgt[-args.num_val:,:]
u_val_tgt = u_train_tgt[-args.num_val:,:]

k_train_tgt_labeled = k_train_tgt[:args.num_train_tgt_labeled,:]
u_train_tgt_labeled = u_train_tgt[:args.num_train_tgt_labeled,:]

train_loader_tgt_labeled = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_train_tgt_labeled, u_train_tgt_labeled), batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_val_tgt, u_val_tgt), batch_size=min(args.batch_size_test, args.num_val), shuffle=False, drop_last=False)
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_test_tgt, u_test_tgt), batch_size=args.batch_size_test, shuffle=False, drop_last=False)

iter_target_labeled = CustomIterator(train_loader_tgt_labeled, device)
num_iter = max(int(args.num_train_src/batch_size), len(train_loader_tgt_labeled))

############################# load model ###################################
G_net = FNO1d(modes, width).to(device)
param_pth =  './model_param/PT/Burgers_'+ args.src + '_PT.pt' 
G_net.load_state_dict(torch.load(param_pth))
optimizer = torch.optim.SGD([
    {'params': G_net.fc0.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.conv0.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.conv1.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.conv2.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.conv3.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.w0.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.w1.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.w2.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.w3.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.bn0.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.bn1.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.bn2.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.bn3.parameters(), 'lr': 0.1*args.lr},
    {'params': G_net.fc1.parameters(), 'lr': args.lr},
    {'params': G_net.fc2.parameters(), 'lr': args.lr}
], momentum=0.9, weight_decay=1e-10)  
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=args.num_epoch)

best_val = 1; best_model = FNO1d(modes, width)
print('G params:', np.sum([np.prod(p.shape) for p in G_net.parameters()]))

print(args)
interval_start_t = time.time()
print("************ Source model starts pre-training at {}************".format(start_time))
for epoch_num in range(1, args.num_epoch+1):
    train_loss_epoch = 0.0
    G_net.train()

    for iter_num in range(1, num_iter+1):
        optimizer.zero_grad()

        k_tgt_train_labeled, u_tgt_train_labeled = iter_target_labeled.__next__() 
        u_pred_tgt_labeled = G_net(k_tgt_train_labeled)
        loss = torch.mean(torch.norm(u_pred_tgt_labeled.reshape(batch_size,-1) - u_tgt_train_labeled.reshape(batch_size,-1), p=2, dim=1)) 

        train_loss_epoch += (loss.clone().detach().item())

        loss.backward(); optimizer.step()
    scheduler.step()

    ##################### record #######################
    v_loss = test_val(G_net, val_loader, device)
    t_loss = test_val(G_net, test_loader, device)
    test_loss[epoch_num] = t_loss
    test_loss = np.squeeze(test_loss)

    if v_loss < best_val:
        best_val = v_loss
        best_model.load_state_dict(G_net.state_dict())

    interval_end_t = time.time()
    print("Epoch {:3d}: Train_loss: {:.4f}; Test_loss: {:.4f}; Time cost: {:.4f}s".format(epoch_num, train_loss_epoch / num_iter, test_loss[epoch_num], (interval_end_t - interval_start_t)))
    interval_start_t = time.time()


##################### save model #######################
param_pth =  './model_param/FT/Burgers_'+ args.src + '_' + args.tgt + '_FT_' + str(args.num_train_tgt_labeled) + '.pt' 
torch.save(best_model.state_dict(), param_pth) 


end_time = datetime.now()
seconds = (end_time - start_time).seconds
minutes = seconds//60
second = seconds%60
hours = minutes//60
minute = minutes%60

print('Training accomplished in {}! Total Time Cost: {} Hour {} Minutes {} Seconds.'.format(end_time,hours,minute,second))
print("lowest val relative error is {:.4f}, achieved on epoch {}, with test error {:.4f}.".format(np.min(val_loss), np.argmin(val_loss)+1, test_loss[np.argmin(val_loss)]))