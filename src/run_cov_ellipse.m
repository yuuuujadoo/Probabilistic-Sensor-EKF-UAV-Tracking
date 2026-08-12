%% run_cov_ellipse.m
%  6.3절: S자 궤적에 대해 EKF/선형KF 비교 + EKF 공분산 타원 시각화
clear; clc;

% --- 시뮬레이션 설정 ---
dt    = 0.1;
N     = 320;
v0    = 12;
sigma = 3.0;
rng(7);

% --- 진실 궤적 + 측정값 ---
gt = make_traj('s_curve', N, dt, v0);
z  = gt(:,1:2) + sigma*randn(N,2);      % 측정값 (N x 2)

% --- 공통 행렬 ---
H = [1 0 0 0 0;
     0 1 0 0 0];                        % 관측: 위치만
R = sigma^2 * eye(2);                   % 측정 노이즈 공분산

% ===== EKF (CTRV) =====
Q = diag([0.05, 0.05, 0.8, 0.02, 0.04]);% 프로세스 노이즈
x = [z(1,1); z(1,2); 8; 0; 0];          % 초기 추정값
P = diag([400, 400, 25, 1, 1]);             % 초기 공분산
est  = zeros(N,5);
covs = zeros(2,2,N);                    % 매 스텝 위치 공분산 저장
est(1,:)     = x';
covs(:,:,1)  = P(1:2,1:2);

for k = 2:N
    % [예측]
    F = jac_ctrv(x, dt);
    x = f_ctrv(x, dt);
    P = F*P*F' + Q;
    % [갱신]
    y = z(k,:)' - H*x;
    S = H*P*H' + R;
    K = P*H'/S;
    x = x + K*y;
    P = (eye(5) - K*H)*P;
    est(k,:)    = x';
    covs(:,:,k) = P(1:2,1:2);
end

% ===== 비교군: 선형 칼만 필터 (등속 CV 모델) =====
F_cv = [1 0 dt 0;
        0 1 0 dt;
        0 0 1  0;
        0 0 0  1];
H_cv = [1 0 0 0;
        0 1 0 0];
q = 6.0;                                 % 가속 노이즈 강도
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

% --- 시각화 1: 진실 / 측정 / 선형 KF / EKF ---
figure('Name','EKF vs Linear KF (S-curve)','Color','w');
plot(gt(:,1), gt(:,2), 'k-', 'LineWidth', 2); hold on;
scatter(z(:,1), z(:,2), 8, [0.7 0.7 0.7], 'filled');
plot(est_cv(:,1), est_cv(:,2), 'b--', 'LineWidth', 1.5);
plot(est(:,1),    est(:,2),    'r-',  'LineWidth', 1.5);
hold off; axis equal; grid on;
xlabel('x [m]'); ylabel('y [m]'); title('EKF vs Linear KF (S-curve)');
legend('Ground Truth','Measurements','Linear KF (CV)','EKF (CTRV)','Location','best');

% --- 시각화 2: EKF 공분산 타원 (6.3절) ---
figure('Name','EKF Covariance Ellipses','Color','w');
plot(gt(:,1), gt(:,2), 'k-', 'LineWidth', 2); hold on;
plot(est(:,1), est(:,2), 'r-', 'LineWidth', 1.5);
step = 18;                               % 18스텝마다 타원 하나
for k = 1:step:N
    draw_ellipse(est(k,1:2), covs(:,:,k), 2.0);   % 2-sigma 타원
end
hold off; axis equal; grid on;
xlabel('x [m]'); ylabel('y [m]');
title('EKF 2\sigma Covariance Ellipses (S-curve)');
legend('Ground Truth','EKF estimate','2\sigma ellipse','Location','best');

% --- 위치 RMSE 비교 출력 ---
rmse_meas = sqrt(mean(sum((z          - gt(:,1:2)).^2, 2)));
rmse_lkf  = sqrt(mean(sum((est_cv     - gt(:,1:2)).^2, 2)));
rmse_ekf  = sqrt(mean(sum((est(:,1:2) - gt(:,1:2)).^2, 2)));
fprintf('측정값      RMSE = %.3f m\n', rmse_meas);
fprintf('선형 KF(CV) RMSE = %.3f m\n', rmse_lkf);
fprintf('EKF(CTRV)   RMSE = %.3f m\n', rmse_ekf);
fprintf('EKF 개선율 = %.1f %%\n', (rmse_lkf - rmse_ekf)/rmse_lkf*100);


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
% 2D 공분산 C의 nsig-시그마 신뢰 타원을 그린다.
    [V, D] = eig(C);                    % 고유벡터(방향), 고유값(축 길이)
    t = linspace(0, 2*pi, 60);
    circle = [cos(t); sin(t)];          % 단위원
    ellipse = V * sqrt(D) * nsig * circle;
    plot(center(1) + ellipse(1,:), center(2) + ellipse(2,:), ...
         'Color', [0 0.5 0], 'LineWidth', 1.0);
end
