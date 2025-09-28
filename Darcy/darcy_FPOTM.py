import torch
import torch.optim as optim
import numpy as np
import time
from datetime import datetime
import warnings
import argparse
from darcy_utils import make_dataset, CustomIterator, make_recset, GOperator, NeuralOT, freeze, test_val, get_fid
start_time = datetime.now()
############################# parameter ################################
torch.manual_seed(0)
np.random.seed(0)
warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser(description='PDE-DA experiment: finetune')

# parser.add_argument('--src', type=str, default='square_gauss', help='source domain')
parser.add_argument('--src', type=str, default='triangle_gauss', help='source domain')
# parser.add_argument('--tgt', type=str, default='square_exp', help='target domain')
parser.add_argument('--tgt', type=str, default='square_gauss', help='source domain')
# parser.add_argument('--tgt', type=str, default='triangle_gauss', help='target domain')

parser.add_argument('--num_epoch', type=int, default=500, help='number of training epoch')
parser.add_argument('--num_train_src', type=int, default=2000, help='number of training samples of source domain')
parser.add_argument('--num_train_tgt', type=int, default=2000, help='number of labeled training samples of target domain')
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

parser.add_argument('--reg', type=float, default=1e-1, help='learning rate of branch and trunk')
parser.add_argument('--step_num', type=int, default=6500, help='batch size of both domain')
parser.add_argument('--rec', type=float, default=1e-1, help='learning rate of branch and trunk')


args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = min(args.num_train_tgt_labeled, args.batch_size)

val_loss = np.zeros((args.num_epoch+1, 1)) 
test_loss = np.zeros((args.num_epoch+1, 1)) 
fid_num = args.num_train_tgt_labeled
######################### load data ############################
k_train_src, u_train_src, _, _ = make_dataset(dataset=args.src, k_rel=args.k_rel_src, u_rel=args.u_rel_src, num_train=args.num_train_src, num_test=args.num_test)
k_train_tgt, u_train_tgt, k_test_tgt, u_test_tgt = make_dataset(dataset=args.tgt, k_rel=args.k_rel_tgt, u_rel=args.u_rel_tgt, num_train=args.num_train_tgt, num_test=args.num_test)

k_val_tgt = k_train_tgt[-args.num_val:,:,:,:]
u_val_tgt = u_train_tgt[-args.num_val:,:,:,:]

k_train_tgt_labeled = k_train_tgt[:args.num_train_tgt_labeled,:,:,:]
u_train_tgt_labeled = u_train_tgt[:args.num_train_tgt_labeled,:,:,:]

################### T #####################
OT_map = NeuralOT() 
param_pth = './model_param/POTM/' + args.src + '_' + args.tgt + '/Darcy_'+ args.src + '_' + args.tgt + '_POTM_' + str(args.num_train_tgt_labeled) + '_' + str(args.reg) + '_' + str(args.step_num) + '.pt'
OT_map.load_state_dict(torch.load(param_pth))
freeze(OT_map)

k_train_rec, u_train_rec = make_recset(k_train_src, u_train_src, OT_map)

train_loader_rec = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_train_rec, u_train_rec), batch_size=batch_size, shuffle=True, drop_last=True)
train_loader_tgt_labeled = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_train_tgt_labeled, u_train_tgt_labeled), batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_val_tgt, u_val_tgt), batch_size=min(args.batch_size_test, args.num_val), shuffle=False, drop_last=False)
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_test_tgt, u_test_tgt), batch_size=args.batch_size_test, shuffle=False, drop_last=False)

iter_rec = CustomIterator(train_loader_rec, device)
iter_target_labeled = CustomIterator(train_loader_tgt_labeled, device)
num_iter = max(len(train_loader_rec), len(train_loader_tgt_labeled))

k_set_src = k_train_src[:fid_num,:,:,:]
u_set_src = u_train_src[:fid_num,:,:,:]
k_set_tgt = k_train_tgt_labeled[:fid_num,:,:,:]
u_set_tgt = u_train_tgt_labeled[:fid_num,:,:,:]
fid_k, fid_u = get_fid(k_set_src, u_set_src, k_set_tgt, u_set_tgt, OT_map.to(device), device)
print((fid_k+fid_u)/2)

############################# load model ###################################
################### G #####################
G_net = GOperator().to(device)
param_pth =  './model_param/PT/Darcy_'+ args.src + '_PT.pt' 
# param_pth =  './model_param/FT/Darcy_'+ args.src + '_' + args.tgt + '_FT_' + str(args.num_train_tgt_labeled) + '.pt' 
G_net.load_state_dict(torch.load(param_pth))

best_val = 1; epochs_without_improvement = 0; patience = 50; early_stop_epoch = args.num_epoch+1
best_model = GOperator()

optimizer = optim.Adam([
        {'params': G_net.branch_net.backbone.parameters(), 'lr': 0.1*args.lr},
        {'params': G_net.branch_net.fc_layer1.parameters(), 'lr': 0.1*args.lr}, 
        {'params': G_net.branch_net.fc_layer2.parameters(), 'lr': args.lr}, 
        {'params': G_net.branch_net.fc_layer3.parameters(), 'lr': args.lr}, 
        {'params': G_net.trunk_net.fc_fea.parameters(), 'lr': 0.1*args.lr}, 
        {'params': G_net.trunk_net.fc_pre.parameters(), 'lr': args.lr}
    ])  # Set a default LR for the optimizer
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=args.num_epoch)

print(args)
interval_start_t = time.time()
print("************ Target model starts fine-tuning with POTM at {}************".format(start_time))
for epoch_num in range(1, args.num_epoch+1):
    train_loss_lab_epoch = train_loss_rec_epoch = 0.0
    G_net.train()

    for iter_num in range(1, num_iter+1):
        optimizer.zero_grad()
        
        k_src_rec, u_src_rec = iter_rec.__next__() 
        k_tgt_train_labeled, u_tgt_train_labeled = iter_target_labeled.__next__() 
 
        u_pred_tgt_labeled = G_net(k_tgt_train_labeled)
        u_pred_rec = G_net(k_src_rec)

        FT_loss_lab = torch.sum(torch.norm(u_pred_tgt_labeled.reshape(batch_size,-1) - u_tgt_train_labeled.reshape(batch_size,-1), p=2, dim=1) / torch.norm(u_tgt_train_labeled.reshape(batch_size,-1), p=2, dim=1)) 
        FT_loss_rec = torch.sum(torch.norm(u_pred_rec.reshape(batch_size,-1) - u_src_rec.reshape(batch_size,-1), p=2, dim=1) / torch.norm(u_src_rec.reshape(batch_size,-1), p=2, dim=1)) 

        Finetune_loss_G = FT_loss_lab + args.rec * FT_loss_rec

        train_loss_lab_epoch += FT_loss_lab.clone().detach().item()
        train_loss_rec_epoch += FT_loss_rec.clone().detach().item()

        Finetune_loss_G.backward(); optimizer.step()
    del Finetune_loss_G, FT_loss_lab, FT_loss_rec, k_tgt_train_labeled, u_tgt_train_labeled, k_src_rec, u_src_rec, u_pred_tgt_labeled, u_pred_rec; torch.cuda.empty_cache()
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
        best_model.load_state_dict(G_net.state_dict())

    interval_end_t = time.time()
    print("Epoch {:3d}: lab: {:.4f}; rec: {:.4f}; Val: {:.4f}; Test: {:.4f}; Time cost: {:.4f}s".format(epoch_num, train_loss_lab_epoch / num_iter, train_loss_rec_epoch / num_iter, v_loss, t_loss, (interval_end_t - interval_start_t)))
    interval_start_t = time.time()

#################### save model #######################
param_pth =  './model_param/FPOTM/' + args.src + '_' + args.tgt + '/Darcy_'+ args.src + '_' + args.tgt + '_FPOTM_' + str(args.num_train_tgt_labeled) + '_' + str(args.reg) + '_' + str(args.step_num) + '.pt' 
torch.save(best_model.state_dict(), param_pth) 

end_time = datetime.now()
seconds = (end_time - start_time).seconds
minutes = seconds//60
second = seconds%60
hours = minutes//60
minute = minutes%60

print('Training accomplished in {}! Total Time Cost: {} Hour {} Minutes {} Seconds.'.format(end_time,hours,minute,second))
print("lowest val relative error is {:.4f}, achieved on epoch {}, with test error {:.4f}.".format(np.min(val_loss), np.argmin(val_loss)+1, test_loss[np.argmin(val_loss)]))
print("lowest test relative error is {:.4f}, achieved on epoch {}.".format(np.min(test_loss), np.argmin(test_loss)+1))