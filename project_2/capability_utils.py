import numpy as np
from scipy import stats


def shapiro_wilk_test(data):
    """Shapiro-Wilk 정규성 검정 (n>=3 필요)"""
    data = np.array(data, dtype=float)
    data = data[~np.isnan(data)]
    if len(data) < 3:
        return None, None, None
    # scipy는 최대 5000개 제한
    sample = data if len(data) <= 5000 else np.random.choice(data, 5000, replace=False)
    stat, p_value = stats.shapiro(sample)
    return float(stat), float(p_value), bool(p_value > 0.05)


def boxcox_transform(data):
    """Box-Cox 변환 (양수 데이터 필요, shift 처리 포함)"""
    data = np.array(data, dtype=float)
    shift = 0.0
    if np.any(data <= 0):
        shift = abs(data.min()) + 1.0
        data = data + shift
    transformed, lambda_ = stats.boxcox(data)
    return transformed, float(lambda_), float(shift)


def get_grade(index_val):
    """공정능력지수 등급 판정 (0~4등급)"""
    if np.isnan(index_val):
        return "판정 불가", "gray"
    if index_val >= 1.67:
        return "0등급 (매우 우수, Cpk≥1.67)", "#1a7a1a"
    elif index_val >= 1.33:
        return "1등급 (우수, 1.33≤Cpk<1.67)", "#2196F3"
    elif index_val >= 1.00:
        return "2등급 (보통, 1.00≤Cpk<1.33)", "#FF9800"
    elif index_val >= 0.67:
        return "3등급 (미흡, 0.67≤Cpk<1.00)", "#F44336"
    else:
        return "4등급 (불량, Cpk<0.67)", "#7B1FA2"


def calc_capability(all_values, USL, LSL, sigma_within, sigma_overall=None):
    """Cp/Cpk/Pp/Ppk 공정능력지수 계산"""
    data = np.array(all_values, dtype=float)
    data = data[~np.isnan(data)]
    xbar = data.mean()

    if sigma_overall is None:
        sigma_overall = data.std(ddof=1)

    def safe_div(num, den):
        return num / den if den > 0 else np.nan

    # 군내변동 기반 (Cp, Cpk)
    Cp  = safe_div(USL - LSL, 6 * sigma_within)
    CPU = safe_div(USL - xbar,  3 * sigma_within)
    CPL = safe_div(xbar - LSL,  3 * sigma_within)
    Cpk = min(CPU, CPL) if not (np.isnan(CPU) or np.isnan(CPL)) else np.nan

    # 전체변동 기반 (Pp, Ppk)
    Pp  = safe_div(USL - LSL, 6 * sigma_overall)
    PPU = safe_div(USL - xbar,  3 * sigma_overall)
    PPL = safe_div(xbar - LSL,  3 * sigma_overall)
    Ppk = min(PPU, PPL) if not (np.isnan(PPU) or np.isnan(PPL)) else np.nan

    return {
        'xbar': xbar,
        'sigma_within': sigma_within,
        'sigma_overall': sigma_overall,
        'Cp': Cp, 'Cpk': Cpk, 'CPU': CPU, 'CPL': CPL,
        'Pp': Pp, 'Ppk': Ppk, 'PPU': PPU, 'PPL': PPL,
        'Cp_grade':  get_grade(Cp)[0],
        'Cpk_grade': get_grade(Cpk)[0],
        'Pp_grade':  get_grade(Pp)[0],
        'Ppk_grade': get_grade(Ppk)[0],
    }


import pandas as pd


def calc_subgroup_capability(subgroups, USL, LSL, chart_type='Xbar-R'):
    """부분군별 Cp/Cpk 계산"""
    from spc_utils import CHART_CONSTANTS, get_c4

    n = subgroups.shape[1]
    c = CHART_CONSTANTS.get(n, CHART_CONSTANTS[10])
    c4_val = get_c4(n)

    rows = []
    for i, sg in enumerate(subgroups):
        mean_i = sg.mean()
        if chart_type == 'Xbar-R':
            R_i = sg.max() - sg.min()
            sigma_i = R_i / c['d2'] if c['d2'] > 0 else np.nan
        else:
            S_i = sg.std(ddof=1)
            sigma_i = S_i / c4_val if c4_val > 0 else np.nan

        if np.isnan(sigma_i) or sigma_i == 0:
            Cp_i = Cpk_i = np.nan
        else:
            Cp_i  = (USL - LSL) / (6 * sigma_i)
            CPU_i = (USL - mean_i) / (3 * sigma_i)
            CPL_i = (mean_i - LSL) / (3 * sigma_i)
            Cpk_i = min(CPU_i, CPL_i)

        rows.append({'부분군': i + 1, 'Cp': round(float(Cp_i), 4) if not np.isnan(Cp_i) else np.nan,
                     'Cpk': round(float(Cpk_i), 4) if not np.isnan(Cpk_i) else np.nan,
                     '평균': round(float(mean_i), 4)})

    return pd.DataFrame(rows)
