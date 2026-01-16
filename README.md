# daily_demo

## SPG 策略梯度推导与 REINFORCE 整理

### 1) 问题设定与目标
- MDP: 状态 S、动作 A、转移 P(s'|s,a)、奖励 r、折扣因子 gamma。
- 可微随机策略: pi_theta(a|s)。
- 目标函数:
  - J(theta) = E_{tau ~ p_theta(tau)}[sum_{t=0}^{T-1} gamma^t r_t]。

### 2) 轨迹概率分解
tau = (s_0, a_0, r_0, s_1, ...)
p_theta(tau) = mu(s_0) * prod_{t=0}^{T-1} pi_theta(a_t|s_t) * P(s_{t+1}|s_t,a_t)
其中 mu 和 P 与 theta 无关。

### 3) 对目标函数求梯度
使用对数导数技巧:
  grad_theta p_theta(tau) = p_theta(tau) * grad_theta log p_theta(tau)
因此:
  grad_theta J(theta)
    = E_{tau}[R(tau) * grad_theta log p_theta(tau)]

展开 log p_theta(tau):
  log p_theta(tau) = log mu(s_0) + sum_t [log pi_theta(a_t|s_t) + log P(s_{t+1}|s_t,a_t)]
与 theta 相关的仅有 log pi_theta(a_t|s_t)，所以:
  grad_theta log p_theta(tau) = sum_t grad_theta log pi_theta(a_t|s_t)

### 4) 用未来回报替换总回报
对时间 t 的梯度贡献，仅需未来回报:
  G_t = sum_{k=t}^{T-1} gamma^{k-t} r_k
于是:
  grad_theta J(theta)
    = E_{tau}[sum_t G_t * grad_theta log pi_theta(a_t|s_t)]

### 5) 策略梯度定理（PGT）
引入折扣状态访问分布 d^pi(s):
  grad_theta J(theta)
    = E_{s ~ d^pi, a ~ pi_theta}[grad_theta log pi_theta(a|s) * Q^pi(s,a)]

### 6) 代理目标函数（MC 形式）
将 G_t 视为对 theta 的常量，可构造单轨迹代理目标:
  J_MC(theta) = sum_t G_t * log pi_theta(a_t|s_t)
其梯度为无偏估计:
  grad_theta J_MC(theta) = sum_t G_t * grad_theta log pi_theta(a_t|s_t)

### 7) REINFORCE（MC 估计）
核心更新:
  theta <- theta + alpha * sum_t G_t * grad_theta log pi_theta(a_t|s_t)
要点:
- G_t 使用整条 episode 的实际回报。
- 无偏但方差较大，可用 baseline 或归一化降低方差。