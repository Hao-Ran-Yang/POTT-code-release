% number of realizations to generate
N = 1100;

%% parameters for the Burgers equation
%C = sigma^2(-Delta + tau^2 I)^(-gamma)
% parameters for the Gaussian random field
% (2.5, 10, 10^2, 0, 1/1000); (2.5, 25, 25^2, 1, 1/1000); (2.5, 25, 25^2, 0, 1/250)  
% gamma = 2.5;
% tau = 7;
% sigma = 7^(2);
% gamma = 2; tau = 5; sigma = 25; m = 0; visc = 1/10; % viscosity
% gamma = 2.5; tau = 7; sigma = 7^2; m = 0.2; visc = 1/500; % viscosity
gamma = 2.5; tau = 25; sigma = 25^2; m = 0.5; visc = 1/250; % viscosity
% gamma = 2; tau = 50; sigma = 50; m = 0.1; visc = 1/500; % viscosity

%% generate data
% grid sizes
s = 1024;
steps = 200;


input = zeros(N, s);
if steps == 1
    output = zeros(N, s);
else
    output = zeros(N, steps, s);
end

tspan = linspace(0,1,steps+1);
x = linspace(0,1,s+1);
for j=1:N
    u0 = GRF1(s/2, m, gamma, tau, sigma, "periodic");
    u = burgers1(u0, tspan, s, visc);
    
    u0eval = u0(x);
    input(j,:) = u0eval(1:end-1);

    if steps == 1
        output(j,:) = u.values;
    else
        for k=2:(steps+1)
            output(j,k,:) = u{k}.values;
        end
    end

    % figure;
    % hold on
    % plot(x(1:end-1), u0(x(1:end-1)), 'DisplayName', 'u0');
    % plot(x(1:end-1), u{end}.values, 'DisplayName', 'u');
    % 
    disp(j);
end
output = squeeze(output(:,end,:));

input_train = input(1:1000,:); 
output_train = output(1:1000,:); 

input_test = input(1001:1100,:); 
output_test = output(1001:1100,:); 

save('Burgers_6.mat',"input_train","output_train", "input_test", "output_test");