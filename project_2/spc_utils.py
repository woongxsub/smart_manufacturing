import numpy as np
import pandas as pd
from scipy.special import gamma as scipy_gamma

# 관리도 불편화 상수 테이블 (n=2~10)
CHART_CONSTANTS = {
    2:  {'A2': 1.880, 'A3': 2.659, 'D3': 0.000, 'D4': 3.267, 'B3': 0.000, 'B4': 3.267, 'd2': 1.128},
    3:  {'A2': 1.023, 'A3': 1.954, 'D3': 0.000, 'D4': 2.575, 'B3': 0.000, 'B4': 2.568, 'd2': 1.693},
    4:  {'A2': 0.729, 'A3': 1.628, 'D3': 0.000, 'D4': 2.282, 'B3': 0.000, 'B4': 2.266, 'd2': 2.059},
    5:  {'A2': 0.577, 'A3': 1.427, 'D3': 0.000, 'D4': 2.115, 'B3': 0.000, 'B4': 2.089, 'd2': 2.326},
    6:  {'A2': 0.483, 'A3': 1.287, 'D3': 0.000, 'D4': 2.004, 'B3': 0.030, 'B4': 1.970, 'd2': 2.534},
    7:  {'A2': 0.419, 'A3': 1.182, 'D3': 0.076, 'D4': 1.924, 'B3': 0.118, 'B4': 1.882, 'd2': 2.704},
    8:  {'A2': 0.373, 'A3': 1.099, 'D3': 0.136, 'D4': 1.864, 'B3': 0.185, 'B4': 1.815, 'd2': 2.847},
    9:  {'A2': 0.337, 'A3': 1.032, 'D3': 0.184, 'D4': 1.816, 'B3': 0.239, 'B4': 1.761, 'd2': 2.970},
    10: {'A2': 0.308, 'A3': 0.975, 'D3': 0.223, 'D4': 1.777, 'B3': 0.284, 'B4': 1.716, 'd2': 3.078},
}


def get_c4(n):
    """c4 불편화 상수 - gamma 함수로 계산"""
    return np.sqrt(2 / (n - 1)) * (scipy_gamma(n / 2) / scipy_gamma((n - 1) / 2))


def prepare_subgroups(df, n):
    """데이터프레임을 부분군 배열(m x n)로 변환"""
    values = df.values.astype(float)
    if values.shape[1] >= n:
        return values[:, :n]
    # 단일 열인 경우 n개씩 재구성
    flat = values.flatten()
    total = (len(flat) // n) * n
    return flat[:total].reshape(-1, n)


def calc_xbar_r(active_data):
    """Xbar-R 관리도 계산 (n=2~10)"""
    n = active_data.shape[1]
    c = CHART_CONSTANTS[min(n, 10)]

    xbar = active_data.mean(axis=1)
    R = active_data.max(axis=1) - active_data.min(axis=1)

    xbar_bar = xbar.mean()
    R_bar = R.mean()

    UCL_xbar = xbar_bar + c['A2'] * R_bar
    LCL_xbar = xbar_bar - c['A2'] * R_bar
    UCL_R = c['D4'] * R_bar
    LCL_R = c['D3'] * R_bar
    sigma_within = R_bar / c['d2']

    return {
        'chart_type': 'Xbar-R',
        'xbar': xbar, 'R': R,
        'xbar_bar': xbar_bar, 'R_bar': R_bar,
        'UCL_xbar': UCL_xbar, 'CL_xbar': xbar_bar, 'LCL_xbar': LCL_xbar,
        'UCL_R': UCL_R, 'CL_R': R_bar, 'LCL_R': LCL_R,
        'sigma_within': sigma_within,
    }


def calc_xbar_s(active_data):
    """Xbar-S 관리도 계산 (n>=10)"""
    n = active_data.shape[1]
    c = CHART_CONSTANTS.get(n, CHART_CONSTANTS[10])
    c4_val = get_c4(n)

    xbar = active_data.mean(axis=1)
    S = active_data.std(axis=1, ddof=1)

    xbar_bar = xbar.mean()
    S_bar = S.mean()

    UCL_xbar = xbar_bar + c['A3'] * S_bar
    LCL_xbar = xbar_bar - c['A3'] * S_bar
    UCL_S = c['B4'] * S_bar
    LCL_S = c['B3'] * S_bar
    sigma_within = S_bar / c4_val

    return {
        'chart_type': 'Xbar-S',
        'xbar': xbar, 'S': S,
        'xbar_bar': xbar_bar, 'S_bar': S_bar,
        'UCL_xbar': UCL_xbar, 'CL_xbar': xbar_bar, 'LCL_xbar': LCL_xbar,
        'UCL_S': UCL_S, 'CL_S': S_bar, 'LCL_S': LCL_S,
        'sigma_within': sigma_within,
    }


def calc_imr(data_1d):
    """I-MR 관리도 계산 (n=1, 이동범위 window=2)"""
    X = np.array(data_1d, dtype=float)
    MR = np.concatenate([[np.nan], np.abs(np.diff(X))])

    d2 = CHART_CONSTANTS[2]['d2']
    D4 = CHART_CONSTANTS[2]['D4']
    D3 = CHART_CONSTANTS[2]['D3']

    X_bar = X.mean()
    MR_bar = np.nanmean(MR)

    UCL_X = X_bar + 3 * MR_bar / d2
    LCL_X = X_bar - 3 * MR_bar / d2
    UCL_MR = D4 * MR_bar
    LCL_MR = D3 * MR_bar
    sigma_within = MR_bar / d2

    return {
        'chart_type': 'I-MR',
        'X': X, 'MR': MR,
        'X_bar': X_bar, 'MR_bar': MR_bar,
        'UCL_X': UCL_X, 'CL_X': X_bar, 'LCL_X': LCL_X,
        'UCL_MR': UCL_MR, 'CL_MR': MR_bar, 'LCL_MR': LCL_MR,
        'sigma_within': sigma_within,
    }


def run_phase1(subgroups, chart_type='Xbar-R'):
    """Phase 1 반복: Rule 1 이탈점 자동 제거 (최대 20회)"""
    phases = []
    mask = np.ones(len(subgroups), dtype=bool)

    for iteration in range(20):
        active_data = subgroups[mask]

        if chart_type == 'Xbar-R':
            result = calc_xbar_r(active_data)
            viol_xbar = (result['xbar'] > result['UCL_xbar']) | (result['xbar'] < result['LCL_xbar'])
            viol_disp = (result['R'] > result['UCL_R']) | (result['R'] < result['LCL_R'])
            violations = viol_xbar | viol_disp
        else:
            result = calc_xbar_s(active_data)
            viol_xbar = (result['xbar'] > result['UCL_xbar']) | (result['xbar'] < result['LCL_xbar'])
            viol_disp = (result['S'] > result['UCL_S']) | (result['S'] < result['LCL_S'])
            violations = viol_xbar | viol_disp

        active_indices = np.where(mask)[0]

        phases.append({
            'phase': iteration + 1,
            'result': result,
            'active_indices': active_indices,
            'violations': violations,
            'n_removed': int(violations.sum()),
        })

        if not violations.any():
            break

        # 이탈 부분군을 마스크에서 제거
        mask[active_indices[violations]] = False

        # 남은 부분군이 너무 적으면 중단
        if mask.sum() < 3:
            break

    return phases


def detect_nelson_rules(values, UCL, CL, LCL):
    """Nelson Rules 1/2/3/5/6 위반점 탐지"""
    v = np.array(values, dtype=float)
    n = len(v)
    sigma = (UCL - CL) / 3.0 if (UCL - CL) != 0 else 1e-9

    def collect(idx_list):
        return sorted(set(idx_list))

    # Rule 1: 3σ 초과
    r1 = [i for i in range(n) if v[i] > UCL or v[i] < LCL]

    # Rule 2: 9점 연속 중심선 같은 쪽
    r2 = []
    for i in range(8, n):
        w = v[i - 8:i + 1]
        if all(x > CL for x in w) or all(x < CL for x in w):
            r2.extend(range(i - 8, i + 1))

    # Rule 3: 6점 연속 단조 증가 또는 감소
    r3 = []
    for i in range(5, n):
        w = v[i - 5:i + 1]
        if all(w[j] < w[j + 1] for j in range(5)) or all(w[j] > w[j + 1] for j in range(5)):
            r3.extend(range(i - 5, i + 1))

    # Rule 5: 3점 중 2점이 2σ 초과 (같은 쪽)
    r5 = []
    z2u = CL + 2 * sigma
    z2l = CL - 2 * sigma
    for i in range(2, n):
        w = v[i - 2:i + 1]
        if sum(1 for x in w if x > z2u) >= 2 or sum(1 for x in w if x < z2l) >= 2:
            r5.extend(range(i - 2, i + 1))

    # Rule 6: 5점 중 4점이 1σ 초과 (같은 쪽)
    r6 = []
    z1u = CL + sigma
    z1l = CL - sigma
    for i in range(4, n):
        w = v[i - 4:i + 1]
        if sum(1 for x in w if x > z1u) >= 4 or sum(1 for x in w if x < z1l) >= 4:
            r6.extend(range(i - 4, i + 1))

    return {
        'rule1': collect(r1),
        'rule2': collect(r2),
        'rule3': collect(r3),
        'rule5': collect(r5),
        'rule6': collect(r6),
    }


def calc_np_chart(defects_df):
    """NP 관리도 계산 (검사수 동일 가정)"""
    n_arr = defects_df.iloc[:, 1].values.astype(float)
    np_arr = defects_df.iloc[:, 2].values.astype(float)

    n_bar = n_arr.mean()
    np_bar = np_arr.mean()
    p_bar = np_bar / n_bar

    CL = np_bar
    UCL = np_bar + 3 * np.sqrt(np_bar * (1 - p_bar))
    LCL = max(0.0, np_bar - 3 * np.sqrt(np_bar * (1 - p_bar)))

    violations = np.where((np_arr > UCL) | (np_arr < LCL))[0].tolist()

    return {
        'chart_type': 'NP',
        'values': np_arr, 'n': n_arr,
        'UCL': UCL, 'CL': CL, 'LCL': LCL,
        'violations': violations,
        'p_bar': p_bar, 'np_bar': np_bar,
    }


def calc_p_chart(defects_df):
    """P 관리도 계산 (검사수 가변)"""
    n_arr = defects_df.iloc[:, 1].values.astype(float)
    np_arr = defects_df.iloc[:, 2].values.astype(float)
    p_arr = np_arr / n_arr

    p_bar = np_arr.sum() / n_arr.sum()

    CL = p_bar
    UCL_arr = p_bar + 3 * np.sqrt(p_bar * (1 - p_bar) / n_arr)
    LCL_arr = np.maximum(0.0, p_bar - 3 * np.sqrt(p_bar * (1 - p_bar) / n_arr))

    violations = np.where((p_arr > UCL_arr) | (p_arr < LCL_arr))[0].tolist()

    return {
        'chart_type': 'P',
        'values': p_arr, 'n': n_arr,
        'UCL': UCL_arr, 'CL': CL, 'LCL': LCL_arr,
        'violations': violations,
        'p_bar': p_bar,
    }
