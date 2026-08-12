%% run_noise_sweep.m
%  6.4절: 측정 노이즈 sigma를 바꿔가며 EKF vs 선형KF 평균 RMSE 비교 (몬테카를로)
clear; clc;

% --- 공통 설정 ---
dt     = 0.1;
N      = 320;
v0     = 12;
sigmas = [1, 3, 5, 7];      % 측정 노이즈 조건
trials = 30;                % 각 조건당 반복 횟수

rmse_ekf_mean = zeros(size(sigmas));
rmse_lkf_mean = zeros(size(sigmas));
rmse_ekf_std  = zeros(size(sigmas));
rmse_lkf_std  = zeros(size(sigmas));

for s = 1:length(sigmas)
    sigma = sigmas(s);
    re = zeros(trials,1);   % EKF RMSE 모음
    rl = zeros(trials,1);   % 선형KF RMSE 모음

    for t = 1:trials
        rng(1000 + t);                          % 반복마다 다른 시드
        gt = make_traj('s_curve', N, dt, v0);
        z  = gt(:,1:2) + sigma*randn(N,2);

        est    = run_ekf(z, dt, sigma, N);
        est_cv = run_lkf(z, dt, sigma, N);

        re(t) = sqrt(mean(sum((est(:,1:2) - gt(:,1:2)).^2, 2)));
        rl(t) = sqrt(mean(sum((est_cv     - gt(:,1:2)).^2, 2)));
    end

    rmse_ekf_mean(s) = mean(re);  rmse_ekf_std(s) = std(re);
    rmse_lkf_mean(s) = mean(rl);  rmse_lkf_std(s) = std(rl);

    fprintf('sigma=%d m | 선형KF=%.2f±%.2f | EKF=%.2f±%.2f | 개선율=%.1f%%\n', ...
        sigma, rmse_lkf_mean(s), rmse_lkf_std(s), ...
        rmse_ekf_mean(s), rmse_ekf_std(s), ...
        (rmse_lkf_mean(s)-rmse_ekf_mean(s))/rmse_lkf_mean(s)*100);
end

% --- 시각화: sigma vs 평균 RMSE (오차 막대 포함) ---
figure('Name','RMSE vs Measurement Noise','Color','w');
errorbar(sigmas, rmse_lkf_mean, rmse_lkf_std, '-o', ...
    'LineWidth', 1.5, 'Color', [0 0.3 0.8], 'MarkerFaceColor', [0 0.3 0.8]); hold on;
errorbar(sigmas, rmse_ekf_mean, rmse_ekf_std, '-s', ...
    'LineWidth', 1.5, 'Color', [0.85 0 0], 'MarkerFaceColor', [0.85 0 0]);
hold off; grid on;
xlabel('Measurement noise \sigma [m]'); ylabel('Position RMSE [m]');
title(sprintf('RMSE vs Measurement Noise (Monte Carlo, %d trials)', trials));
legend('Linear KF (CV)', 'EKF (CTRV)', 'Location', 'northwest');


%% ===== 로컬 함수 (반드시 맨 끝) =====

function est = run_ekf(z, dt, sigma, N)
% EKF (CTRV) 추정 루프
    H = [1 0 0 0 0; 0 1 0 0 0];
    R = sigma^2 * eye(2);
    Q = diag([0.05, 0.05, 0.8, 0.02, 0.04]);
    x = [z(1,1); z(1,2); 8; 0; 0];
    P = diag([400, 400, 25, 1, 1]);
    est = zeros(N,5);
    est(1,:) = x';
    for k = 2:N
        F = jac_ctrv(x, dt);
        x = f_ctrv(x, dt);
        P = F*P*F' + Q;
        y = z(k,:)' - H*x;
        S = H*P*H' + R;
        K = P*H'/S;
        x = x + K*y;
        P = (eye(5) - K*H)*P;
        est(k,:) = x';
    end
end

function est_cv = run_lkf(z, dt, sigma, N)
% 선형 칼만 필터 (등속 CV 모델)
    F_cv = [1 0 dt 0; 0 1 0 dt; 0 0 1 0; 0 0 0 1];
    H_cv = [1 0 0 0; 0 1 0 0];
    R = sigma^2 * eye(2);
    q = 6.0;
    G = [0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt];
    Q_cv = (G*G') * q;
    x_cv = [z(1,1); z(1,2); 0; 0];
    P_cv = diag([1, 1, 25, 25]);
    est_cv = zeros(N,2);
    est_cv(1,:) = x_cv(1:2)';
    for k = 2:N
        x_cv = F_cv*x_cv;
        P_cv = F_cv*P_cv*F_cv' + Q_cv;
        y_cv = z(k,:)' - H_cv*x_cv;
        S_cv = H_cv*P_cv*H_cv' + R;
        K_cv = P_cv*H_cv'/S_cv;
        x_cv = x_cv + K_cv*y_cv;
        P_cv = (eye(4) - K_cv*H_cv)*P_cv;
        est_cv(k,:) = x_cv(1:2)';
    end
end

function gt = make_traj(kind, N, dt, v0)
    x  = [0; 0; v0; 0; 0];
    gt = zeros(N, 5);
    gt(1,:) = x';
    for k = 2:N
        t = (k-1)*dt;
        switch kind
            case 's_curve'
                x(5) = 0.45*sin(2*pi*t/12);
            case 'circle'
                x(5) = 0.20;
        end
        x = f_ctrv(x, dt);
        gt(k,:) = x';
    end
end

function xn = f_ctrv(x, dt)
    px = x(1); py = x(2); v = x(3); th = x(4); w = x(5);
    if abs(w) < 1e-4
        px_n = px + v*cos(th)*dt;
        py_n = py + v*sin(th)*dt;
        th_n = th + w*dt;
    else
        a = th + w*dt;
        px_n = px + (v/w)*(sin(a) - sin(th));
        py_n = py + (v/w)*(cos(th) - cos(a));
        th_n = a;
    end
    xn = [px_n; py_n; v; th_n; w];
end

function F = jac_ctrv(x, dt)
    v = x(3); th = x(4); w = x(5);
    F = eye(5);
    if abs(w) < 1e-4
        F(1,3) = cos(th)*dt;   F(1,4) = -v*sin(th)*dt;   F(1,5) = 0;
        F(2,3) = sin(th)*dt;   F(2,4) =  v*cos(th)*dt;   F(2,5) = 0;
        F(4,5) = dt;
    else
        a = th + w*dt;
        F(1,3) = (sin(a) - sin(th))/w;
        F(1,4) = (v/w)*(cos(a) - cos(th));
        F(1,5) = (v*dt/w)*cos(a) - (v/w^2)*(sin(a) - sin(th));
        F(2,3) = (cos(th) - cos(a))/w;
        F(2,4) = (v/w)*(sin(a) - sin(th));
        F(2,5) = (v*dt/w)*sin(a) - (v/w^2)*(cos(th) - cos(a));
        F(4,5) = dt;
    end
end
