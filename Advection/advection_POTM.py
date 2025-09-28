import torch 
import torch.optim as optim 
import numpy as np 
import time
from datetime import datetime
import warnings
import argparse
from advection_utils import make_dataset2d, CustomIterator, freeze, unfreeze, check_exception_cost, GOperator, NeuralOT, Potential, plot_surface_grid, get_fid

start_time = datetime.now()
############################# parameter ################################
torch.manual_seed(0)
np.random.seed(0)
warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser(description='PyTorch PDE-DA experiment')

parser.add_argument('--src', type=str, default='1', help='source domain')
parser.add_argument('--tgt', type=str, default='2', help='target domain')

parser.add_argument('--num_epoch', type=int, default=500, help='number of training epoch')
parser.add_argument('--num_step', type=int, default=15000, help='number of training step')
parser.add_argument('--num_train_src', type=int, default=2000, help='number of training samples of source domain')
parser.add_argument('--num_train_tgt', type=int, default=2000, help='number of labeled training samples of target domain')
parser.add_argument('--num_train_tgt_labeled', type=int, default=50, help='number of labeled training samples of target domain')
parser.add_argument('--num_val', type=int, default=10, help='number of test samples of source domain')
parser.add_argument('--num_test', type=int, default=100, help='number of test samples of target domain')

parser.add_argument('--batch_size', type=int, default=100, help='batch size of both domain')
parser.add_argument('--batch_size_test', type=int, default=100, help='batch size of both domain')

parser.add_argument('--plot_num', type=int, default=100, help='batch size of both domain')

parser.add_argument('--u_rel', type=int, default=100, help='resolution of k(x) of source domain')
parser.add_argument('--t_step', type=int, default=50, help='resolution of u(x) of source domain')

parser.add_argument('--lr', type=float, default=1e-3, help='learning rate of branch and trunk')


parser.add_argument('--step_num', type=int, default=6000, help='batch size of both domain')
parser.add_argument('--reg', type=float, default=1e-1, help='trade-off of alignment term')
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = min(args.num_train_tgt_labeled, args.batch_size)

fid_result = np.zeros((int(args.num_step/args.plot_num), 3)) 
train_loss_rec = np.zeros((args.num_epoch+1, 1)) 
train_loss_lab = np.zeros((args.num_epoch+1, 1)) 
val_loss = np.zeros((args.num_epoch+1, 1)) 
test_loss = np.zeros((args.num_epoch+1, 1)) 

plt_num = 6; fid_num = args.num_train_tgt_labeled; T_num_iter = 10; P_num_iter = 1; G_num_iter = 1
######################### load data ############################
k_train_src, u_train_src, k_test_src, u_test_src = make_dataset2d(dataset=args.src, u_rel=args.u_rel, t_step= args.t_step, num_train=args.num_train_src, num_test=args.num_test)
k_train_tgt, u_train_tgt, k_test_tgt, u_test_tgt = make_dataset2d(dataset=args.tgt, u_rel=args.u_rel, t_step= args.t_step, num_train=args.num_train_tgt, num_test=args.num_test)

k_val_tgt = k_train_tgt[-args.num_val:,:,:,:]
u_val_tgt = u_train_tgt[-args.num_val:,:,:]

k_train_tgt_labeled = k_train_tgt[:args.num_train_tgt_labeled,:,:,:]
u_train_tgt_labeled = u_train_tgt[:args.num_train_tgt_labeled,:,:]

k_src_plt = k_train_src[:plt_num,:,:,:]
u_src_plt = u_train_src[:plt_num,:,:]
k_tgt_plt_labeled = k_train_tgt_labeled[:plt_num,:,:,:]
u_tgt_plt_labeled = u_train_tgt_labeled[:plt_num,:,:]

k_set_src = k_train_src[:fid_num,:,:,:]
u_set_src = u_train_src[:fid_num,:,:]
k_set_tgt = k_train_tgt_labeled[:fid_num,:,:,:]
u_set_tgt = u_train_tgt_labeled[:fid_num,:,:]

train_loader_src = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_train_src, u_train_src), batch_size=batch_size, shuffle=True, drop_last=True)
train_loader_tgt_labeled = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_train_tgt_labeled, u_train_tgt_labeled), batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_val_tgt, u_val_tgt), batch_size=args.batch_size_test, shuffle=False, drop_last=False)
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(k_test_tgt, u_test_tgt), batch_size=args.batch_size_test, shuffle=False, drop_last=False)

iter_source = CustomIterator(train_loader_src, device)
iter_target_labeled = CustomIterator(train_loader_tgt_labeled, device)
num_iter = max(len(train_loader_src), len(train_loader_tgt_labeled))

############################# load model ###################################
################### G #####################
G_net = GOperator().to(device)
param_pth =  './model_param/PT/Advection_'+ args.src + '_PT.pt' 
G_net.load_state_dict(torch.load(param_pth))
################### T #####################
OT_map = NeuralOT().to(device)
T_optimizer = optim.Adam(OT_map.parameters(), lr=args.lr)
best_T = NeuralOT()
################### P #####################
P_net = Potential().to(device)
P_optimizer = optim.SGD(P_net.parameters(), lr=args.lr, weight_decay=1e-10)

print('T params:', np.sum([np.prod(p.shape) for p in OT_map.parameters()]))
print('P params:', np.sum([np.prod(p.shape) for p in P_net.parameters()]))

fid_k, fid_u = get_fid(k_set_src, u_set_src, k_set_tgt, u_set_tgt, OT_map, device)
print((fid_k+fid_u)/2)

print(args)
interval_start_t = time.time()
print("************ OT map starts pre-training at {}************".format(start_time))
for step_num in range(1, args.num_step+1):
    train_loss_cost_step = train_loss_reg_step = train_loss_dual_rec_step = train_loss_dual_tgt_step = 0.0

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

        Dual_loss_T = cost - dual_rec + args.reg * reg # args.reg * (step_num/args.num_step) * reg
        train_loss_cost_step += (cost.clone().detach().item()/batch_size)

        Dual_loss_T.backward(); T_optimizer.step()
    del Dual_loss_T, k_tgt_train_labeled, u_tgt_train_labeled, k_src_train, u_src_train, k_src_rec, u_src_rec; torch.cuda.empty_cache()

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
        fig_path = './model_param/POTM/' + args.src + '_' + args.tgt + '/Advection_'+ args.src + '_' + args.tgt + '_POTM_' + str(args.num_train_tgt_labeled) + '_' + str(args.reg) + '_' + str(args.step_num) + '.png' 
        plot_surface_grid(k_src_plt, u_src_plt, k_rec_plt, u_rec_plt, k_tgt_plt_labeled, u_tgt_plt_labeled, plt_num, fig_path)

        ##################### save model #######################
        param_pth =  './model_param/POTM/' + args.src + '_' + args.tgt + '/Advection_'+ args.src + '_' + args.tgt + '_POTM_' + str(args.num_train_tgt_labeled) + '_' + str(args.reg) + '_' + str(args.step_num) + '.pt'
        torch.save(OT_map.state_dict(), param_pth) 

        ##################### compute fid #######################
        fid_k, fid_u = get_fid(k_set_src, u_set_src, k_set_tgt, u_set_tgt, OT_map, device)
        fid_aver = (fid_k+fid_u)/2

        fid_result[int(step_num/args.plot_num)-1,:] = fid_k, fid_u, fid_aver

        if fid_aver < best_fid:
            best_fid = fid_aver
            best_T.load_state_dict(OT_map.state_dict())

        interval_T_end_t = time.time()
        print("step {:3d}; cost loss: {:.4f}; dual_rec: {:.4f}; dual_tgt: {:.4f}; time_cost: {:.2f}; fid score: {:.2f}, {:.2f}; average: {:.2f}".format(step_num, train_loss_cost_step / T_num_iter, train_loss_dual_rec_step / P_num_iter, train_loss_dual_tgt_step / P_num_iter, interval_T_end_t-interval_start_t, fid_k, fid_u, (fid_k+fid_u)/2))
        interval_start_t = time.time()

fid_aver_result = fid_result[:,2]

fid_k_best, fid_u_best = get_fid(k_set_src, u_set_src, k_set_tgt, u_set_tgt, best_T.to(device), device)

end_time = datetime.now()
seconds = (end_time - start_time).seconds
minutes = seconds//60
second = seconds%60
hours = minutes//60
minute = minutes%60

print('Training accomplished in {}! Total Time Cost: {} Hour {} Minutes {} Seconds.'.format(end_time,hours,minute,second))
print("************ OT map ends pre-training! Best OT map achieved in step {} with fid average scores {}. ************".format((np.argmin(fid_aver_result)+1)*args.plot_num, np.min(fid_aver_result)))
print("************ Now the fid scores of the best OT map is {}. ************".format((fid_k_best+fid_u_best)/2))

