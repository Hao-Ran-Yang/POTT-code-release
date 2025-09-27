import torch 
import torch.optim as optim 
import numpy as np 
import time
from datetime import datetime
import warnings
import argparse
from darcy_utils import make_dataset, CustomIterator, freeze, unfreeze, GOperator, NeuralOT, Potential, check_exception_cost, plot_surface_grid, get_fid

start_time = datetime.now()
############################# parameter ################################
torch.manual_seed(0)
np.random.seed(0)
warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser(description='PyTorch PDE-DA experiment')

parser.add_argument('--src', type=str, default='square_gauss', help='source domain')
parser.add_argument('--tgt', type=str, default='square_exp', help='target domain')
# parser.add_argument('--tgt', type=str, default='triangle_gauss', help='target domain')

parser.add_argument('--num_epoch', type=int, default=500, help='number of training epoch')
parser.add_argument('--num_step', type=int, default=20001, help='number of training step')
parser.add_argument('--num_train_src', type=int, default=2000, help='number of training samples of source domain')
parser.add_argument('--num_train_tgt', type=int, default=2000, help='number of labeled training samples of target domain')
parser.add_argument('--num_train_tgt_labeled', type=int, default=50, help='number of labeled training samples of target domain')
parser.add_argument('--num_val', type=int, default=10, help='number of test samples of source domain')
parser.add_argument('--num_test', type=int, default=100, help='number of test samples of target domain')

parser.add_argument('--batch_size', type=int, default=100, help='batch size of both domain')
parser.add_argument('--batch_size_test', type=int, default=100, help='batch size of both domain')
parser.add_argument('--plot_num', type=int, default=500, help='batch size of both domain')

parser.add_argument('--k_rel_src', type=int, default=64, help='resolution of k(x) of source domain')
parser.add_argument('--k_rel_tgt', type=int, default=64, help='resolution of k(x) of target domain')
parser.add_argument('--u_rel_src', type=int, default=64, help='resolution of u(x) of source domain')
parser.add_argument('--u_rel_tgt', type=int, default=64, help='resolution of u(x) of target domain')

parser.add_argument('--lr', type=float, default=1e-3, help='learning rate of branch and trunk')

parser.add_argument('--O_step_num', type=int, default=6000, help='batch size of both domain')
parser.add_argument('--cost', type=float, default=1e0, help='trade-off of alignment term')
parser.add_argument('--reg', type=float, default=1e-3, help='trade-off of alignment term')

args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = min(args.num_train_tgt_labeled, args.batch_size)
fid_result = np.zeros((int(args.num_step/args.plot_num), 3)) 

plt_num = 6; fid_num = args.num_train_tgt_labeled; T_num_iter = 10; P_num_iter = 1; G_num_iter = 1
######################### load data ############################
k_train_src, u_train_src, _, _ = make_dataset(dataset=args.src, k_rel=args.k_rel_src, u_rel=args.u_rel_src, num_train=args.num_train_src, num_test=args.num_test)
k_train_tgt, u_train_tgt, k_test_tgt, u_test_tgt = make_dataset(dataset=args.tgt, k_rel=args.k_rel_tgt, u_rel=args.u_rel_tgt, num_train=args.num_train_tgt, num_test=args.num_test)

k_train_tgt_labeled = k_train_tgt[:args.num_train_tgt_labeled,:,:,:]
u_train_tgt_labeled = u_train_tgt[:args.num_train_tgt_labeled,:,:,:]

k_src_plt = k_train_src[:plt_num,:,:,:]
u_src_plt = u_train_src[:plt_num,:,:,:]
k_tgt_plt_labeled = k_train_tgt_labeled[:plt_num,:,:,:]
u_tgt_plt_labeled = u_train_tgt_labeled[:plt_num,:,:,:]

k_set_src = k_train_src[:fid_num,:,:,:]
u_set_src = u_train_src[:fid_num,:,:,:]
k_set_tgt = k_train_tgt_labeled[:fid_num,:,:,:]
u_set_tgt = u_train_tgt_labeled[:fid_num,:,:,:]

train_loader_src = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_train_src, u_train_src), batch_size=batch_size, shuffle=True, drop_last=True)
train_loader_tgt_labeled = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_train_tgt_labeled, u_train_tgt_labeled), batch_size=batch_size, shuffle=True, drop_last=True)

iter_source = CustomIterator(train_loader_src, device)
iter_target_labeled = CustomIterator(train_loader_tgt_labeled, device)

############################# load model ###################################
################### G #####################
G_net = GOperator().to(device)
param_pth =  './model_param/PT/Darcy_'+ args.src + '_PT.pt' 
# param_pth =  './model_param/FT/Darcy_'+ args.src + '_' + args.tgt + '_FT_' + str(args.num_train_tgt_labeled) + '.pt' 
G_net.load_state_dict(torch.load(param_pth))
freeze(G_net)

best_val = 1; epochs_without_improvement = 0; patience = 50; early_stop_epoch = args.num_epoch+1
best_model = GOperator()
G_optimizer = optim.Adam([
        {'params': G_net.branch_net.backbone.parameters(), 'lr': 0.1*args.lr},
        {'params': G_net.branch_net.fc_layer1.parameters(), 'lr': 0.1*args.lr}, 
        {'params': G_net.branch_net.fc_layer2.parameters(), 'lr': args.lr}, 
        {'params': G_net.branch_net.fc_layer3.parameters(), 'lr': args.lr}, 
        {'params': G_net.trunk_net.fc_fea.parameters(), 'lr': 0.1*args.lr}, 
        {'params': G_net.trunk_net.fc_pre.parameters(), 'lr': args.lr}
    ])  
G_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=G_optimizer, T_max=args.num_epoch)
################### T #####################
OT_map = NeuralOT().to(device)
param_pth =  './model_param/OTM/' + args.src + '_' + args.tgt + '/Darcy_'+ args.src + '_' + args.tgt + '_OTM_' + str(args.num_train_tgt_labeled) + '_' + str(args.O_step_num) + '.pt' 
OT_map.load_state_dict(torch.load(param_pth))
T_optimizer = optim.Adam(OT_map.parameters(), lr=args.lr)
best_T = NeuralOT()
################### P #####################
P_net = Potential().to(device)
P_optimizer = optim.SGD(P_net.parameters(), lr=args.lr, weight_decay=1e-10)
best_fid = 1000; step_without_improvement = 0; patience_fid = 10; early_stop_step = args.num_step/500

print('T params:', np.sum([np.prod(p.shape) for p in OT_map.parameters()]))
print('P params:', np.sum([np.prod(p.shape) for p in P_net.parameters()]))

fid_k, fid_u = get_fid(k_set_src, u_set_src, k_set_tgt, u_set_tgt, OT_map, device)
print((fid_k+fid_u)/2)

print(args)
interval_start_t = time.time()
print("************ Target model starts fine-tuning with POTM at {}************".format(start_time))
for step_num in range(1, args.num_step+1):
    train_loss_cost_step = train_loss_reg_step = train_loss_dual_rec_step = train_loss_dual_tgt_step = train_loss_lab_step = train_loss_rec_step = 0.0

    ################ freeze P and G, train T #################
    unfreeze(OT_map); freeze(P_net)
    for iter_num in range(1, T_num_iter+1):
        T_optimizer.zero_grad()

        k_src_train, u_src_train = iter_source.__next__() 
        k_tgt_train_labeled, u_tgt_train_labeled = iter_target_labeled.__next__() 

        k_src_rec, u_src_rec = OT_map(k_src_train, u_src_train)
        cost_k = torch.mean(torch.norm((k_src_train.reshape(batch_size,-1) - k_src_rec.reshape(batch_size,-1)), p=2, dim=1)) 
        cost_u = torch.mean(torch.norm((u_src_train.reshape(batch_size,-1) - u_src_rec.reshape(batch_size,-1)), p=2, dim=1))
        cost = cost_k + cost_u 
        dual_rec = torch.mean(P_net(k_src_rec, u_src_rec))

        u_rec_pred = G_net(k_src_rec)
        reg = torch.mean(torch.norm((u_rec_pred.reshape(batch_size,-1) - u_src_rec.reshape(batch_size,-1)), p=2, dim=1)) 

        Dual_loss_T = cost - dual_rec + args.reg * (step_num/args.num_step) * reg
        train_loss_cost_step += cost.clone().detach().item()
        train_loss_reg_step += reg.clone().detach().item()

        Dual_loss_T.backward(); T_optimizer.step()
    del Dual_loss_T, k_tgt_train_labeled, u_tgt_train_labeled, k_src_train, u_src_train, k_src_rec, u_src_rec, u_rec_pred; torch.cuda.empty_cache()

    ################ freeze T and G, train P #################
    freeze(OT_map); unfreeze(P_net)
    for iter_num in range(1, P_num_iter+1):
        P_optimizer.zero_grad()

        k_src_train, u_src_train = iter_source.__next__() 
        k_tgt_train_labeled, u_tgt_train_labeled = iter_target_labeled.__next__() 

        k_src_rec, u_src_rec = OT_map(k_src_train, u_src_train)
        dual_rec = torch.mean(P_net(k_src_rec.detach(), u_src_rec.detach()))
        dual_tgt = torch.mean(P_net(k_tgt_train_labeled, u_tgt_train_labeled))
        Dual_loss_P = dual_rec - dual_tgt

        train_loss_dual_rec_step += dual_rec.clone().detach().item()
        train_loss_dual_tgt_step += dual_tgt.clone().detach().item()

        Dual_loss_P.backward(); P_optimizer.step()
    del Dual_loss_P, k_tgt_train_labeled, u_tgt_train_labeled, k_src_train, u_src_train, k_src_rec, u_src_rec; torch.cuda.empty_cache()
    
    try:
        check_exception_cost(train_loss_cost_step)
    except ValueError as e:
        print(e)  
        break

    if step_num % args.plot_num == 0:
        ##################### plot fig #######################
        with torch.no_grad():
            k_rec_plt, u_rec_plt = OT_map(k_src_plt.to(device), u_src_plt.to(device))
        fig_path = './model_param/POTM/' + args.src + '_' + args.tgt + '/Darcy_'+ args.src + '_' + args.tgt + '_POTM_' + str(args.num_train_tgt_labeled) + '_' + str(args.reg) + '_' + str(step_num) + '.png' 
        plot_surface_grid(k_src_plt, u_src_plt, k_rec_plt, u_rec_plt, k_tgt_plt_labeled, u_tgt_plt_labeled, plt_num, fig_path)

        ##################### save model #######################
        param_pth =  './model_param/POTM/' + args.src + '_' + args.tgt + '/Darcy_'+ args.src + '_' + args.tgt + '_POTM_' + str(args.num_train_tgt_labeled) + '_' + str(args.reg) + '_' + str(step_num) + '.pt' 
        torch.save(OT_map.state_dict(), param_pth) 

        ##################### comp. fid #######################
        fid_k, fid_u = get_fid(k_set_src, u_set_src, k_set_tgt, u_set_tgt, OT_map, device)
        fid_aver = (fid_k+fid_u)/2

        fid_result[int(step_num/args.plot_num)-1,:] = fid_k, fid_u, fid_aver

        if fid_aver <= best_fid:
            best_fid = fid_aver
            best_T.load_state_dict(OT_map.state_dict())
            step_without_improvement = 0
        else:
            step_without_improvement += 1

        if step_without_improvement >= patience_fid:
            early_stop_step = step_num
            print("Early stopping triggered.")
            break

        interval_T_end_t = time.time()
        print("step {:3d}; cost loss: {:.4f}; dual_rec: {:.4f}; reg: {:.4f}; time_cost: {:.2f}; fid score: {:.2f}, {:.2f}; average: {:.2f}; s_pa: {:2d}".format(step_num, train_loss_cost_step / T_num_iter, train_loss_dual_rec_step / P_num_iter, reg / T_num_iter, interval_T_end_t-interval_start_t, fid_k, fid_u, (fid_k+fid_u)/2, step_without_improvement))
        interval_start_t = time.time()

fid_result = fid_result[:int(early_stop_step/args.plot_num)-1,:]
fid_aver_result = fid_result[:,2]

print("************ OT map ends pre-training! Best OT map achieved in step {} with fid average scores {:.2F}. ************".format((np.argmin(fid_aver_result)+1)*args.plot_num, np.min(fid_aver_result)))

end_time = datetime.now()
seconds = (end_time - start_time).seconds
minutes = seconds//60
second = seconds%60
hours = minutes//60
minute = minutes%60

print('Training accomplished in {}! Total Time Cost: {} Hour {} Minutes {} Seconds.'.format(end_time,hours,minute,second))
