# EKF-Based UAV Target Tracking

Extended Kalman Filter design and simulation for nonlinear maneuvering target tracking in a UAV sensing scenario.

This repository was reconstructed from a probabilistic sensor engineering term-project report. The original report contained the MATLAB code and result figures; this GitHub-ready version separates the implementation, plots, and result summary into a clean project structure.

## Overview

The project estimates the full motion state of a ground target using only noisy 2D position measurements from a UAV sensor.
The target follows nonlinear turning motion modeled with a Constant Turn Rate and Velocity (CTRV) process model.

The main comparison is:

- EKF with a nonlinear CTRV state-transition model.
- Linear Kalman Filter with a constant-velocity (CV) baseline model.

## State And Sensor Model

The EKF estimates a 5D state vector:

```text
x = [px, py, v, theta, omega]^T
```

where:

- `px, py`: target position
- `v`: speed
- `theta`: heading angle
- `omega`: turn rate

The measurement model observes only position:

```text
z = [px, py]^T + measurement noise
```

## Key Results

With measurement noise standard deviation `sigma = 3.0 m`:

| Trajectory | Measurement RMSE | Linear KF RMSE | EKF RMSE | EKF Improvement |
| --- | ---: | ---: | ---: | ---: |
| S-curve | 4.414 m | 3.742 m | 2.344 m | 37.4% |
| Circular | 4.414 m | 3.063 m | 2.264 m | 26.1% |

Monte Carlo noise sweep on the S-curve trajectory:

| Noise sigma | Linear KF RMSE | EKF RMSE | EKF Improvement |
| ---: | ---: | ---: | ---: |
| 1 m | 1.45 +/- 0.06 | 0.87 +/- 0.04 | 40.0% |
| 3 m | 4.04 +/- 0.21 | 2.13 +/- 0.15 | 47.1% |
| 5 m | 6.19 +/- 0.38 | 3.26 +/- 0.30 | 47.3% |
| 7 m | 7.92 +/- 0.57 | 4.34 +/- 0.46 | 45.2% |

In an occlusion scenario from `k = 150` to `k = 174`, the measurement update is skipped and the filters propagate using prediction only.
At occlusion end, the reported position errors were:

- EKF: 24.50 m
- Linear KF: 34.19 m

## Result Figures

### S-Curve Tracking

![EKF vs Linear KF on S-curve](assets/ekf-vs-linear-kf-scurve.png)

### Circular Tracking

![EKF vs Linear KF on circular trajectory](assets/ekf-vs-linear-kf-circular.png)

### Covariance Ellipses

![EKF covariance ellipses](assets/covariance-ellipses.png)

### Measurement Noise Sweep

![Noise sweep RMSE](assets/noise-sweep-rmse.png)

### Occlusion Tracking

![Tracking through occlusion](assets/occlusion-tracking.png)

## Repository Structure

```text
src/
  run_compare_scurve.m     # EKF vs linear KF on S-curve trajectory
  run_compare_circle.m     # EKF vs linear KF on circular trajectory
  run_cov_ellipse.m        # EKF covariance ellipse visualization
  run_noise_sweep.m        # Monte Carlo noise sensitivity analysis
  run_occlusion.m          # Tracking during measurement dropout
assets/
  *.png                    # Result figures extracted from the report
docs/
  extracted-report-notes.md
```

## Running

Open MATLAB and run any script under `src/`.

Example:

```matlab
cd src
run_compare_scurve
run_compare_circle
run_cov_ellipse
run_noise_sweep
run_occlusion
```

Each script is self-contained and includes local helper functions for trajectory generation, CTRV propagation, and Jacobian calculation.

## Simulation Parameters

| Parameter | Value |
| --- | --- |
| Sample time `dt` | 0.1 s |
| Number of steps `N` | 320 |
| Target speed `v0` | 12 m/s |
| Measurement noise `sigma` | 3.0 m |
| EKF process noise `Q` | `diag([0.05, 0.05, 0.8, 0.02, 0.04])` |
| Linear KF process noise strength `q` | 6.0 |
| Occlusion range | `k = 150...174` |

## Notes

The original `.docx` report is not included in this public-ready folder because it contains personal metadata and cover-page information.
Only the code, result figures, and sanitized report notes are included.

No license has been selected yet.
