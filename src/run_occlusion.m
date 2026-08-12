%% run_occlusion.m
%  6.5절: 장애물에 의한 측정 단절(occlusion) 구간에서의 EKF/선형KF 거동
clear; clc;

% --- 설정 ---
dt    = 0.1;
N     = 320;
v0    = 12;
sigma = 3.0;
rng(7);

% --- 진실 궤적 + 측정값 ---
gt = make_traj('s_curve', N, dt, v0);
z  = gt(:,1:2) + sigma*randn(N,2);

% --- 가림 구간 설정: 측정이 끊기는 스텝 범위 ---
occ_start = 150;            % 15.0초
occ_end   = 174;           % 17.4초 (약 2.5초간 단절)
occ = false(N,1);
occ(occ_start:occ_end) = true;   % occ(k)=true 이면 그 스텝은 측정 없음

% --- 공통 행렬 ---
H = [1 0 0 0 0; 0 1 0 0 0];
R = sigma^2 * eye(2);

% ===== EKF (CTRV), 가림 구간엔 갱신 생략 =====
Q = diag([0.05, 0.05, 0.8, 0.02, 0.04]);
x = [z(1,1); z(1,2); 8; 0; 0];
P = diag([400, 400, 25, 1, 1]);
est  = zeros(N,5);   est(1,:) = x';
covs = zeros(2,2,N); covs(:,:,1) = P(1:2,1:2);

for k = 2:N
    % [예측] - 항상 수행
    F = jac_ctrv(x, dt);
    x = f_ctrv(x, dt);
    P = F*P*F' + Q;
    % [갱신] - 측정이 있을 때만 (가림 구간엔 생략)
    if ~occ(k)
        y = z(k,:)' - H*x;
        S = H*P*H' + R;
        K = P*H'/S;
        x = x + K*y;
        P = (eye(5) - K*H)*P;
    end
    est(k,:) = x';
    covs(:,:,k) = P(1:2,1:2);
end

% ===== 선형 KF (CV), 동일하게 가림 구간 갱신 생략 =====
F_cv = [1 0 dt 0; 0 1 0 dt; 0 0 1 0; 0 0 0 1];
H_cv = [1 0 0 0; 0 1 0 0];
q = 6.0;
G = [0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt];
Q_cv = (G*G') * q;
x_cv = [z(1,1); z(1,2); 0; 0];
P_cv = diag([1, 1, 25, 25]);
est_cv = zeros(N,2); est_cv(1,:) = x_cv(1:2)';

for k = 2:N
    x_cv = F_cv*x_cv;
    P_cv = F_cv*P_cv*F_cv' + Q_cv;
    if ~occ(k)
        y_cv = z(k,:)' - H_cv*x_cv;
        S_cv = H_cv*P_cv*H_cv' + R;
        K_cv = P_cv*H_cv'/S_cv;
        x_cv = x_cv + K_cv*y_cv;
        P_cv = (eye(4) - K_cv*H_cv)*P_cv;
    end
    est_cv(k,:) = x_cv(1:2)';
end

% --- 시각화 ---
figure('Name','Tracking through Occlusion','Color','w');
plot(gt(:,1), gt(:,2), 'k-', 'LineWidth', 2); hold on;
% 가림 구간의 진실 궤적을 굵은 노란색으로 강조
plot(gt(occ,1), gt(occ,2), 'Color', [1 0.75 0], 'LineWidth', 7);
% 보이는 측정값만 회색 점으로
zvis = z(~occ,:);
scatter(zvis(:,1), zvis(:,2), 8, [0.7 0.7 0.7], 'filled');
plot(est_cv(:,1), est_cv(:,2), 'b--', 'LineWidth', 1.5);
plot(est(:,1),    est(:,2),    'r-',  'LineWidth', 1.5);
% 가림 구간의 공분산 타원(팽창 확인)
for k = occ_start:6:occ_end
    draw_ellipse(est(k,1:2), covs(:,:,k), 2.0);
end
hold off; axis equal; grid on;
xlabel('x [m]'); ylabel('y [m]');
title(sprintf('Tracking through Occlusion (k=%d-%d)', occ_start, occ_end));
legend('Ground Truth','Occluded segment','Measurements (visible)', ...
       'Linear KF (CV)','EKF (CTRV)','2\sigma ellipse','Location','best');

% --- 가림 종료 시점의 위치 오차 비교 ---
err_ekf = norm(est(occ_end,1:2) - gt(occ_end,1:2));
err_lkf = norm(est_cv(occ_end,:) - gt(occ_end,1:2));
fprintf('가림 종료(k=%d) 위치오차 | EKF=%.2f m | 선형KF=%.2f m\n', ...
        occ_end, err_ekf, err_lkf);


%% ===== 로컬 함수 (반드시 맨 끝) =====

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

function draw_ellipse(center, C, nsig)
    [V, D] = eig(C);
    t = linspace(0, 2*pi, 60);
    circle = [cos(t); sin(t)];
    ellipse = V * sqrt(D) * nsig * circle;
    plot(center(1) + ellipse(1,:), center(2) + ellipse(2,:), ...
         'Color', [0 0.5 0], 'LineWidth', 1.0);
end
