import torch
import torch.optim as optim
import numpy as np
import time
from datetime import datetime
import warnings
import argparse
from advection_utils import make_dataset2d, CustomIterator, test_val, GOperator

start_time = datetime.now()
############################# parameter ################################
torch.manual_seed(0)
np.random.seed(0)
warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser(description='PDE-DA experiment-pretrain')

parser.add_argument('--src', type=str, default='1', help='source domain')
# parser.add_argument('--src', type=str, default='2', help='source domain')
# parser.add_argument('--src', type=str, default='3', help='source domain')

parser.add_argument('--num_epoch', type=int, default=500, help='number of training epoch')

parser.add_argument('--num_train_src', type=int, default=1000, help='number of training samples of source domain')
parser.add_argument('--num_val', type=int, default=10, help='number of test samples of source domain')
parser.add_argument('--num_test', type=int, default=100, help='number of test samples of source domain')

parser.add_argument('--batch_size', type=int, default=100, help='batch size of both domain')
parser.add_argument('--batch_size_test', type=int, default=100, help='batch size of both domain')

parser.add_argument('--u_rel_src', type=int, default=100, help='resolution of k(x) of source domain')

parser.add_argument('--t_step', type=int, default=50, help='resolution of u(x) of source domain')

parser.add_argument('--lr', type=float, default=1e-3, help='learning rate of branch')

args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = min(args.num_train_src, args.batch_size)
val_loss = np.zeros((args.num_epoch+1, 1)) 
test_loss = np.zeros((args.num_epoch+1, 1)) 
best_val = 1
modes = 16; width = 64
######################### load data ############################
k_train_src, u_train_src, k_test_src, u_test_src = make_dataset2d(dataset=args.src, u_rel=args.u_rel_src, num_train=args.num_train_src, num_test=args.num_test)

k_val_src = k_train_src[-args.num_val:,:,:,:] # (N, nt, nx, 3)
u_val_src = u_train_src[-args.num_val:,:,:] # (N, nt, nx)

train_loader_src = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_train_src, u_train_src), batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_val_src, u_val_src), batch_size=args.num_val, shuffle=False, drop_last=False)
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_test_src, u_test_src), batch_size=args.batch_size_test, shuffle=False, drop_last=False)
  
iter_source = CustomIterator(train_loader_src, device)
num_iter = max(int(2000/batch_size), len(train_loader_src) )

############################# load model ###################################
G_net = GOperator().to(device)
optimizer = optim.Adam(G_net.parameters(), lr=args.lr, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=args.num_epoch)
print('G params:', np.sum([np.prod(p.shape) for p in G_net.parameters()]))

print(args)
interval_start_t = time.time()
print("************ Source model starts pre-training at {}************".format(start_time))
for epoch_num in range(1, args.num_epoch+1):
    train_loss_epoch = 0.0
    G_net.train()

    for iter_num in range(1, num_iter+1):
        optimizer.zero_grad()

        k_src_train, u_src_train = iter_source.__next__() 
        u_pred_src = G_net(k_src_train)
        loss = torch.mean(torch.norm(u_pred_src.reshape(batch_size,-1) - u_src_train.reshape(batch_size,-1), p=2, dim=1) / torch.norm(u_src_train.reshape(batch_size,-1), p=2, dim=1)) 
        train_loss_epoch += (loss.clone().detach().item())

        loss.backward(); optimizer.step()
    scheduler.step()

    ##################### record #######################
    v_loss = test_val(G_net, val_loader, device)
    t_loss = test_val(G_net, test_loader, device)
    val_loss[epoch_num] = v_loss
    test_loss[epoch_num] = t_loss
    val_loss = np.squeeze(val_loss)
    test_loss = np.squeeze(test_loss)

    if v_loss < best_val:
        best_val = v_loss
        best_model = G_net
    
    interval_end_t = time.time()
    print("Epoch {:3d}: Train_loss: {:.4f}; Test_loss: {:.4f}; Time cost: {:.4f}s".format(epoch_num, train_loss_epoch / num_iter, test_loss[epoch_num], (interval_end_t - interval_start_t)))
    interval_start_t = time.time()

#################### save model #######################
param_pth =  './model_param/PT/Advection_'+ args.src + '_PT.pt' 
torch.save(G_net.state_dict(), param_pth) 

end_time = datetime.now()
seconds = (end_time - start_time).seconds
minutes = seconds//60
second = seconds%60
hours = minutes//60
minute = minutes%60

print('Training accomplished in {}! Total Time Cost: {} Hour {} Minutes {} Seconds.'.format(end_time,hours,minute,second))
print("lowest val relative error is {:.4f}, achieved on epoch {}, with test error {:.4f}.".format(np.min(val_loss), np.argmin(val_loss)+1, test_loss[np.argmin(val_loss)]))