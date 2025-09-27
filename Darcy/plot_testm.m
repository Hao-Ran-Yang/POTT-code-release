H = 1; % vertical scale
L = 1; % horizontal scale
m = 256; % rows
n = 256; % columns
x = linspace(0,L,n);
y = linspace(0,H,m);
[X,Y] = meshgrid(x,y);
mesh = [X(:) Y(:)]; % 2-D mesh
N = 2100;   %number of samples

test_id = randi(N, 1);
test_id = 10;
F = coeff(test_id,:,:);
% F = K_field(:,test_id);
% F = log(K_field(:,test_id));
% plot the realization
figure;
surf(X,Y,reshape(F,m,n)); view(2); colorbar;
contourf(reshape(F,m,n),20,'linestyle','none')
colormap(jet)
colorbar