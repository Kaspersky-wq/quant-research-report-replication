# -*- coding: utf-8 -*-
"""
量价抢跑，推陈出新：基于价量互动的选股因子3 —— 11 个量价因子
================================================================
方正证券「因子七十二变」系列之四（2018-12-06，韩振国）。公式与边界处理对齐教程
「迪的量化笔记」的窗口实现。

对每只股票、每个交易日 t，取最近连续 21 个交易日（d_{t-20} … d_t）的 20 对观测：

    P_t   前复权收盘价，r_t = P_t / P_{t-1} - 1
    T_t   换手率（小数，0.01 = 1%）
    V_t   成交额 / 流通市值（按成交金额计的换手率）
    t = 1..20 对应窗口内第 2..21 天

十一因子（window_factors 返回顺序）：

    0   FR_abs     = corr(V_{t-1}, |r_t|)
    1   FR_u       = corr(V_{t-1}, r_t)        t ∈ U：r_t 最高的 10 天
    2   FR_d       = corr(V_{t-1}, r_t)        t ∈ D：r_t 最低的 10 天
    3   FR_mix     = 1.42 * FR_d - 0.42 * FR_u
    4   FLY        = corr(P_t, T_t)
    5   FLY_Cut    = corr(P_t, T_t)            t ∈ {P_t > Q40%(P)}
    6   FLY_R2     = FLY ** 2
    7   FR_signed  = corr(T_{t-1}, r_t)
    8   FR_Cut     = corr(T_{t-1}, r_t)        t ∈ {r_t < Q90%(r)}
    9   FR_Pure    = corr(ε_t, r_t)            ε_t 为 T_{t-1} = α + β·T_t + ε_t 的 OLS 残差
    10  PV         = FR_Pure + FR_Cut - FLY_R2 - FLY_Cut

边界处理：
    * corr 少于 2 个点、或任一列恒定 → NaN
    * 排序用稳定排序（收益相同按交易日先后），低 10 天为 D、高 10 天为 U
    * 分位点用 np.quantile 线性插值，截尾用严格不等号
    * 回归用闭式解（截距由去均值吸收）；残差平方和 ≤ 1e-24 * ΣT_{t-1}² 时 FR_Pure 记 NaN
    * 窗口内任意一天缺数据（停牌等）→ 该窗口 11 个因子全为 NaN（调用前先用掩码筛掉这类列）

用法：
    from 复现 import window_factors, FACTOR_NAMES

    P    = ...    # (21, m) 前复权收盘价
    turn = ...    # (21, m) 换手率，小数（stockdb turnover 字段 ÷ 100）
    v    = ...    # (21, m) 成交额 / 流通市值
    f = window_factors(P, turn, v)      # -> (11, m)，行序 = FACTOR_NAMES
"""
import numpy as np

FACTOR_NAMES = ["FR_abs", "FR_u", "FR_d", "FR_mix", "FLY", "FLY_Cut", "FLY_R2",
                "FR_signed", "FR_Cut", "FR_Pure", "PV"]
WINDOW = 21      # 窗口长度：21 个交易日 → 20 对观测


def corr_cols(a, b, w=None):
    """按列计算 Pearson 相关。

    a, b : (k, m) float64（已满足：w 为 True 处为有限值）
    w    : (k, m) bool 掩码，或 None（全部参与）
    """
    if w is None:
        x = a - a.mean(0)
        y = b - b.mean(0)
        sx = (x * x).sum(0)
        sy = (y * y).sum(0)
        sxy = (x * y).sum(0)
        out = sxy / np.sqrt(sx * sy)
        out[~((sx > 0) & (sy > 0))] = np.nan
        return out

    n = w.sum(0).astype(np.float64)
    n_safe = np.maximum(n, 1.0)
    mx = np.where(w, a, 0.0).sum(0) / n_safe
    my = np.where(w, b, 0.0).sum(0) / n_safe
    x = np.where(w, a - mx, 0.0)
    y = np.where(w, b - my, 0.0)
    sx = (x * x).sum(0)
    sy = (y * y).sum(0)
    sxy = (x * y).sum(0)
    out = sxy / np.sqrt(sx * sy)
    out[(n < 2) | ~(sx > 0) | ~(sy > 0)] = np.nan
    return out


def window_factors(P, turn, v):
    """计算一个窗口的 11 个因子。

    P    : (21, m) 前复权收盘价
    turn : (21, m) 换手率（小数）
    v    : (21, m) 成交额 / 流通市值
    返回 : (11, m) float64，无法计算的记 NaN
    """
    m = P.shape[1]
    out = np.full((11, m), np.nan, dtype=np.float64)

    price = P[1:]          # P_t, t=1..20
    ret = price / P[:-1] - 1.0
    today = turn[1:]       # T_t
    prev = turn[:-1]       # T_{t-1}
    vprev = v[:-1]         # V_{t-1}

    # --- 1 绝对收益抢跑 ---
    out[0] = corr_cols(vprev, np.abs(ret))

    # --- 2/3 相对上涨端 / 下跌端抢跑：按 r_t 升序，低 10 天 D，高 10 天 U ---
    order = np.argsort(ret, axis=0, kind="stable")
    low = order[:10]
    high = order[10:]
    ret_high = np.take_along_axis(ret, high, axis=0)
    ret_low = np.take_along_axis(ret, low, axis=0)
    v_high = np.take_along_axis(vprev, high, axis=0)
    v_low = np.take_along_axis(vprev, low, axis=0)
    fr_u = corr_cols(v_high, ret_high)
    fr_d = corr_cols(v_low, ret_low)
    out[1] = fr_u
    out[2] = fr_d
    out[3] = -.42 * fr_u + 1.42 * fr_d

    # --- 4 量价齐飞 ---
    fly = corr_cols(price, today)
    out[4] = fly

    # --- 5 价格截尾量价齐飞（严格大于 40% 分位） ---
    q40 = np.quantile(price, 0.40, axis=0)
    keep_p = price > q40
    out[5] = corr_cols(price, today, keep_p)

    # --- 6 FLY_R2 ---
    out[6] = fly * fly

    # --- 7 隔日抢跑（有符号收益） ---
    out[7] = corr_cols(prev, ret)

    # --- 8 收益截尾抢跑（严格小于 90% 分位） ---
    q90 = np.quantile(ret, 0.90, axis=0)
    keep_r = ret < q90
    fr_cut = corr_cols(prev, ret, keep_r)
    out[8] = fr_cut

    # --- 9 纯净隔日抢跑：T_{t-1} = a + b*T_t + eps ---
    xm = today - today.mean(0)
    ym = prev - prev.mean(0)
    sxx = (xm * xm).sum(0)
    sxy = (xm * ym).sum(0)
    beta = np.full(m, np.nan)
    good = sxx > 0
    beta[good] = sxy[good] / sxx[good]
    eps = ym - beta * xm            # 截距已由去均值吸收
    crit = (eps * eps).sum(0) > 1e-24 * (prev * prev).sum(0)
    pure = corr_cols(np.where(np.isfinite(eps), eps, 0.0), ret)
    pure[~crit] = np.nan
    out[9] = pure

    # --- 10 价量互动 ---
    out[10] = pure + fr_cut - fly * fly - out[5]
    return out