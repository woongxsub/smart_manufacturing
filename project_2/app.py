import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from sample_data import get_sample_measurements, get_sample_defects
from spc_utils import (
    CHART_CONSTANTS, get_c4,
    prepare_subgroups, calc_xbar_r, calc_xbar_s, calc_imr,
    run_phase1, detect_nelson_rules,
    calc_np_chart, calc_p_chart,
)
from capability_utils import (
    shapiro_wilk_test, boxcox_transform,
    calc_capability, calc_subgroup_capability, get_grade,
)

# ============================================================
# 페이지 설정
# ============================================================
st.set_page_config(
    page_title="SPC 공정분석 대시보드",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("SPC + 공정능력분석 대시보드")
st.markdown("---")

# ============================================================
# 공통 색상 상수
# ============================================================
C_BLUE   = "steelblue"
C_RED    = "#E53935"
C_GREEN  = "#2E7D32"
C_ORANGE = "#F57C00"
C_GRAY   = "#9E9E9E"


def make_control_chart(x, y, UCL, CL, LCL, title, viol_idx=None,
                       secondary=None, secondary_UCL=None, secondary_CL=None,
                       secondary_LCL=None, secondary_title="", ylabel="", secondary_ylabel="",
                       secondary_viol_idx=None):
    """Xbar/R/S/I/MR 관리도를 생성하는 범용 함수"""
    if secondary is not None:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=(title, secondary_title),
                            vertical_spacing=0.12)
    else:
        fig = make_subplots(rows=1, cols=1, subplot_titles=(title,))

    viol_set = set(viol_idx) if viol_idx else set()
    colors = [C_RED if i in viol_set else C_BLUE for i in range(len(y))]

    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode='lines+markers',
        marker=dict(color=colors, size=7, line=dict(color='white', width=1)),
        line=dict(color=C_BLUE, width=1.5),
        name=title,
    ), row=1, col=1)

    for val, color, dash, label in [
        (UCL, C_RED,   'dash',  f'UCL={UCL:.3f}'),
        (CL,  C_GREEN, 'solid', f'CL={CL:.3f}'),
        (LCL, C_RED,   'dash',  f'LCL={LCL:.3f}'),
    ]:
        fig.add_hline(y=val, line_color=color, line_dash=dash,
                      annotation_text=label, annotation_position='right',
                      row=1, col=1)

    fig.update_yaxes(title_text=ylabel, row=1, col=1)

    if secondary is not None:
        s_viol_set = set(secondary_viol_idx) if secondary_viol_idx else set()
        s_colors = [C_RED if i in s_viol_set else C_ORANGE for i in range(len(secondary))]
        y_s = np.where(np.isnan(secondary.astype(float)), None, secondary)

        fig.add_trace(go.Scatter(
            x=x, y=secondary,
            mode='lines+markers',
            marker=dict(color=s_colors, size=7, line=dict(color='white', width=1)),
            line=dict(color=C_ORANGE, width=1.5),
            name=secondary_title,
        ), row=2, col=1)

        for val, color, dash, label in [
            (secondary_UCL, C_RED,   'dash',  f'UCL={secondary_UCL:.3f}'),
            (secondary_CL,  C_GREEN, 'solid', f'CL={secondary_CL:.3f}'),
        ]:
            fig.add_hline(y=val, line_color=color, line_dash=dash,
                          annotation_text=label, annotation_position='right',
                          row=2, col=1)
        if secondary_LCL > 0:
            fig.add_hline(y=secondary_LCL, line_color=C_RED, line_dash='dash',
                          annotation_text=f'LCL={secondary_LCL:.3f}',
                          annotation_position='right', row=2, col=1)

        fig.update_yaxes(title_text=secondary_ylabel, row=2, col=1)
        fig.update_xaxes(title_text="부분군 번호", row=2, col=1)

    fig.update_layout(height=480 if secondary is None else 700,
                      showlegend=False,
                      margin=dict(l=60, r=120, t=50, b=40))
    return fig


# ============================================================
# 사이드바
# ============================================================
with st.sidebar:
    st.header("데이터 설정")
    use_sample = st.checkbox("샘플 데이터 사용", value=True)

    meas_df = None
    defects_df = None

    if use_sample:
        meas_df    = get_sample_measurements()
        defects_df = get_sample_defects()
        st.success("샘플 데이터 로드됨")
        with st.expander("계량형 데이터 미리보기"):
            st.dataframe(meas_df, use_container_width=True)
        with st.expander("계수형 데이터 미리보기"):
            st.dataframe(defects_df, use_container_width=True)
    else:
        meas_file    = st.file_uploader("계량형 CSV (부분군별 측정값)", type=['csv'])
        defects_file = st.file_uploader("계수형 CSV (로트별 불량수)", type=['csv'])

        if meas_file:
            try:
                meas_df = pd.read_csv(meas_file)
                st.success(f"계량형 데이터 로드: {meas_df.shape[0]}행 x {meas_df.shape[1]}열")
            except Exception as e:
                st.error(f"파일 읽기 오류: {e}")

        if defects_file:
            try:
                defects_df = pd.read_csv(defects_file)
                st.success(f"계수형 데이터 로드: {defects_df.shape[0]}행")
            except Exception as e:
                st.error(f"파일 읽기 오류: {e}")

    st.divider()
    st.subheader("규격 한계값")
    USL    = st.number_input("USL (상한 규격)", value=120.0, step=1.0)
    LSL    = st.number_input("LSL (하한 규격)", value=80.0,  step=1.0)
    target = st.number_input("Target (목표값)", value=100.0, step=1.0)

    if USL <= LSL:
        st.error("USL은 LSL보다 커야 합니다.")

    st.divider()
    st.subheader("부분군 크기")
    n_sub = st.number_input("부분군 크기 (n)", min_value=1, max_value=25, value=5, step=1)

# ============================================================
# 데이터 전처리 (탭 공통)
# ============================================================
subgroups      = None
chart_type     = None
all_values     = None
clean_values   = None   # Phase 1 이탈점 제거 후 정제된 측정값 (정규성 검정용)
sigma_within   = None
sigma_overall  = None
cap_result     = None
phases         = None
final_result   = None
nelson_viol    = None
np_result      = None
p_result       = None

if meas_df is not None and USL > LSL:
    try:
        n = int(n_sub)
        subgroups  = prepare_subgroups(meas_df, n)
        all_values = subgroups.flatten()

        if n == 1:
            chart_type   = 'I-MR'
            final_result = calc_imr(all_values)
            sigma_within = final_result['sigma_within']
            phases       = None
        elif 2 <= n <= 10:
            chart_type = 'Xbar-R'
            phases       = run_phase1(subgroups, chart_type)
            final_result = phases[-1]['result']
            sigma_within = final_result['sigma_within']
        else:
            chart_type = 'Xbar-S'
            phases       = run_phase1(subgroups, chart_type)
            final_result = phases[-1]['result']
            sigma_within = final_result['sigma_within']

        # Phase 1 이탈 부분군 제거 후 정제된 데이터
        # 정규성 검정 / sigma_overall / Cp·Cpk·Pp·Ppk 계산 / 히스토그램 모두 이 데이터 기준
        if phases is not None:
            final_active_idx = phases[-1]['active_indices']
            clean_values  = subgroups[final_active_idx].flatten()
        else:
            clean_values  = all_values.copy()  # I-MR은 부분군 개념 없으므로 전체 사용

        sigma_overall = np.std(clean_values, ddof=1)
        cap_result    = calc_capability(clean_values, USL, LSL, sigma_within, sigma_overall)

        # Nelson Rules 탐지 (Xbar 또는 I 차트 기준)
        if chart_type == 'I-MR':
            vals_for_nelson = final_result['X']
            ucl_n = final_result['UCL_X']
            cl_n  = final_result['CL_X']
            lcl_n = final_result['LCL_X']
        else:
            vals_for_nelson = final_result['xbar']
            ucl_n = final_result['UCL_xbar']
            cl_n  = final_result['CL_xbar']
            lcl_n = final_result['LCL_xbar']

        nelson_viol = detect_nelson_rules(vals_for_nelson, ucl_n, cl_n, lcl_n)

    except Exception as e:
        st.error(f"데이터 처리 오류: {e}")

if defects_df is not None:
    try:
        np_result = calc_np_chart(defects_df)
        p_result  = calc_p_chart(defects_df)
    except Exception as e:
        st.error(f"계수형 데이터 처리 오류: {e}")

# ============================================================
# 탭 구성
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs(["SPC 분석 (계량형)", "공정능력분석", "계수형 관리도", "종합 요약"])


# ============================================================
# TAB 1: SPC 분석 (계량형)
# ============================================================
with tab1:
    if meas_df is None:
        st.info("사이드바에서 계량형 CSV 파일을 업로드하거나 '샘플 데이터 사용'을 선택하세요.")
        st.stop()

    st.subheader(f"선택된 관리도 유형: {chart_type}  (부분군 크기 n={n_sub})")

    # ---- Phase 1 반복 과정 ----
    if phases is not None:
        st.markdown("### Phase 1: 이탈점 자동 제거 반복")

        # 단계별 요약 테이블
        summary_rows = []
        for ph in phases:
            r = ph['result']
            summary_rows.append({
                '단계': ph['phase'],
                '사용 부분군 수': len(ph['active_indices']),
                'UCL (Xbar)': f"{r['UCL_xbar']:.4f}",
                'CL (Xbar)':  f"{r['CL_xbar']:.4f}",
                'LCL (Xbar)': f"{r['LCL_xbar']:.4f}",
                '이탈점 수': ph['n_removed'],
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        # 단계별 소형 관리도 (최대 4단계 나란히)
        n_phases = min(len(phases), 4)
        cols = st.columns(n_phases)
        for col, ph in zip(cols, phases[:n_phases]):
            with col:
                r    = ph['result']
                viol = ph['violations']
                x_ax = list(range(1, len(r['xbar']) + 1))
                colors = [C_RED if viol[i] else C_BLUE for i in range(len(r['xbar']))]

                fig_ph = go.Figure()
                fig_ph.add_trace(go.Scatter(
                    x=x_ax, y=r['xbar'],
                    mode='lines+markers',
                    marker=dict(color=colors, size=6),
                    line=dict(color=C_BLUE, width=1),
                ))
                for val, clr, dash in [
                    (r['UCL_xbar'], C_RED, 'dash'),
                    (r['CL_xbar'],  C_GREEN, 'solid'),
                    (r['LCL_xbar'], C_RED, 'dash'),
                ]:
                    fig_ph.add_hline(y=val, line_color=clr, line_dash=dash)

                fig_ph.update_layout(
                    title=dict(text=f"Phase {ph['phase']} (이탈 {ph['n_removed']}점 제거)", font=dict(size=12)),
                    height=260,
                    margin=dict(l=10, r=10, t=40, b=20),
                    showlegend=False,
                    xaxis_title="부분군",
                    yaxis_title="Xbar",
                )
                st.plotly_chart(fig_ph, use_container_width=True)

        st.divider()

    # ---- 최종 관리도 ----
    st.markdown("### 최종 관리도 (Nelson Rules 위반점 강조)")

    all_viol_set = set()
    if nelson_viol:
        for pts in nelson_viol.values():
            all_viol_set.update(pts)

    x_labels = list(range(1, len(vals_for_nelson) + 1))

    if chart_type == 'I-MR':
        mr_vals = final_result['MR']
        mr_viol = [i for i in range(len(mr_vals)) if
                   (not np.isnan(mr_vals[i])) and mr_vals[i] > final_result['UCL_MR']]

        fig_final = make_control_chart(
            x=x_labels, y=final_result['X'],
            UCL=final_result['UCL_X'], CL=final_result['CL_X'], LCL=final_result['LCL_X'],
            title="I (개별값) 관리도", viol_idx=all_viol_set, ylabel="측정값",
            secondary=mr_vals,
            secondary_UCL=final_result['UCL_MR'], secondary_CL=final_result['CL_MR'],
            secondary_LCL=final_result['LCL_MR'],
            secondary_title="MR (이동범위) 관리도",
            secondary_ylabel="이동범위", secondary_viol_idx=mr_viol,
        )

    elif chart_type == 'Xbar-R':
        r_viol = [i for i in range(len(final_result['R'])) if
                  final_result['R'][i] > final_result['UCL_R'] or
                  final_result['R'][i] < final_result['LCL_R']]

        fig_final = make_control_chart(
            x=x_labels, y=final_result['xbar'],
            UCL=final_result['UCL_xbar'], CL=final_result['CL_xbar'], LCL=final_result['LCL_xbar'],
            title="Xbar 관리도", viol_idx=all_viol_set, ylabel="부분군 평균",
            secondary=final_result['R'],
            secondary_UCL=final_result['UCL_R'], secondary_CL=final_result['CL_R'],
            secondary_LCL=final_result['LCL_R'],
            secondary_title="R (범위) 관리도",
            secondary_ylabel="범위 (R)", secondary_viol_idx=r_viol,
        )

    else:  # Xbar-S
        s_viol = [i for i in range(len(final_result['S'])) if
                  final_result['S'][i] > final_result['UCL_S'] or
                  final_result['S'][i] < final_result['LCL_S']]

        fig_final = make_control_chart(
            x=x_labels, y=final_result['xbar'],
            UCL=final_result['UCL_xbar'], CL=final_result['CL_xbar'], LCL=final_result['LCL_xbar'],
            title="Xbar 관리도", viol_idx=all_viol_set, ylabel="부분군 평균",
            secondary=final_result['S'],
            secondary_UCL=final_result['UCL_S'], secondary_CL=final_result['CL_S'],
            secondary_LCL=final_result['LCL_S'],
            secondary_title="S (표준편차) 관리도",
            secondary_ylabel="표준편차 (S)", secondary_viol_idx=s_viol,
        )

    st.plotly_chart(fig_final, use_container_width=True)

    # ---- Nelson Rules 결과 ----
    st.markdown("### Nelson Rules 위반 분석")

    # Rule 이름과 통계적 판정 기준만 표시 (도메인 해석 제외)
    RULE_INFO = {
        'rule1': ('Rule 1', '연속 3σ 이탈', '관리 한계를 벗어난 점이 존재합니다. 이상 원인(Special Cause)을 조사하세요.'),
        'rule2': ('Rule 2', '9점 연속 편향', '9개 연속점이 중심선 같은 방향에 위치합니다. 공정 평균의 이동을 의심할 수 있습니다.'),
        'rule3': ('Rule 3', '6점 연속 추세', '6개 연속점이 단조 증가 또는 감소합니다. 공정에 지속적인 추세(trend)가 존재합니다.'),
        'rule5': ('Rule 5', '2/3점이 2σ 초과', '연속 3점 중 2점이 2σ 경계를 벗어납니다. 관리 한계 돌파 전 조기 경고 신호입니다.'),
        'rule6': ('Rule 6', '4/5점이 1σ 초과', '연속 5점 중 4점이 1σ 경계를 벗어납니다. 공정 중심의 점진적 이동 신호입니다.'),
    }

    any_viol = False
    if nelson_viol:
        for key, (rule, condition, desc) in RULE_INFO.items():
            pts = nelson_viol.get(key, [])
            if pts:
                any_viol = True
                st.warning(
                    f"**{rule} 위반 — {condition}**  |  위반 부분군: {[p+1 for p in sorted(pts)]}\n\n"
                    f"{desc}"
                )

    if not any_viol:
        st.success("모든 Nelson Rules를 만족합니다. 공정이 통계적으로 안정된 상태입니다.")


# ============================================================
# TAB 2: 공정능력분석
# ============================================================
with tab2:
    if meas_df is None or cap_result is None:
        st.info("사이드바에서 계량형 데이터를 로드하고 규격값을 입력하세요.")
        st.stop()

    # ---- 정규성 검정 ----
    st.markdown("### 1. 정규성 검정 (Shapiro-Wilk)")

    n_clean = len(clean_values)
    n_removed = len(all_values) - n_clean
    st.caption(
        f"검정 대상: Phase 1 이탈 부분군 제거 후 정제된 데이터 {n_clean}개 "
        f"(전체 {len(all_values)}개에서 이탈 {n_removed}개 제외)"
    )

    sw_stat, sw_p, is_normal = shapiro_wilk_test(clean_values)
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("검정 통계량 (W)", f"{sw_stat:.4f}" if sw_stat else "N/A")
    with col_b:
        st.metric("p-value", f"{sw_p:.4f}" if sw_p else "N/A")

    data_for_cap = clean_values.copy()
    transform_info = ""

    if is_normal is None:
        st.warning("데이터 수가 부족하여 정규성 검정을 수행할 수 없습니다.")
    elif is_normal:
        st.success(f"정규성 만족 (p={sw_p:.4f} > 0.05) — 정제된 데이터로 분석을 수행합니다.")
    else:
        st.error(f"정규성 불만족 (p={sw_p:.4f} ≤ 0.05) — Box-Cox 변환을 자동 적용합니다.")
        try:
            transformed, lambda_, shift = boxcox_transform(clean_values)
            data_for_cap = transformed
            sw2_stat, sw2_p, is_normal2 = shapiro_wilk_test(transformed)
            transform_info = f"Box-Cox 변환 완료 (λ={lambda_:.4f}, shift={shift:.2f})"
            if is_normal2:
                st.info(f"{transform_info} → 변환 후 정규성 만족 (p={sw2_p:.4f})")
            else:
                st.warning(
                    f"{transform_info} → 변환 후에도 정규성 불만족 (p={sw2_p:.4f}).  \n"
                    f"샘플 수가 충분(n={n_clean}≥50)하므로 중심극한정리에 의해 Cp/Cpk 추정치의 "
                    "신뢰도는 유지됩니다. Box-Cox 변환 데이터로 계속 진행합니다."
                )
        except Exception as e:
            st.warning(f"Box-Cox 변환 실패 ({e}). 정제 데이터 원본으로 계속 진행합니다.")

    st.divider()

    # ---- 공정능력지수 ----
    st.markdown("### 2. 공정능력지수 (Cp / Cpk / Pp / Ppk)")

    cr = cap_result
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        grade, color = get_grade(cr['Cp'])
        st.metric("Cp (군내변동)", f"{cr['Cp']:.4f}")
        st.markdown(f"<span style='color:{color};font-weight:bold'>{grade}</span>", unsafe_allow_html=True)
    with m2:
        grade, color = get_grade(cr['Cpk'])
        st.metric("Cpk", f"{cr['Cpk']:.4f}")
        st.markdown(f"<span style='color:{color};font-weight:bold'>{grade}</span>", unsafe_allow_html=True)
    with m3:
        grade, color = get_grade(cr['Pp'])
        st.metric("Pp (전체변동)", f"{cr['Pp']:.4f}")
        st.markdown(f"<span style='color:{color};font-weight:bold'>{grade}</span>", unsafe_allow_html=True)
    with m4:
        grade, color = get_grade(cr['Ppk'])
        st.metric("Ppk", f"{cr['Ppk']:.4f}")
        st.markdown(f"<span style='color:{color};font-weight:bold'>{grade}</span>", unsafe_allow_html=True)

    # 공정능력 지수 바 차트
    fig_cap_bar = go.Figure()
    indices = ['Cp', 'Cpk', 'Pp', 'Ppk']
    values  = [cr['Cp'], cr['Cpk'], cr['Pp'], cr['Ppk']]
    bar_colors = [get_grade(v)[1] for v in values]

    fig_cap_bar.add_trace(go.Bar(
        x=indices, y=values,
        marker_color=bar_colors,
        text=[f"{v:.3f}" for v in values],
        textposition='outside',
    ))
    fig_cap_bar.add_hline(y=1.33, line_dash='dash', line_color=C_GREEN,
                          annotation_text="1.33 (1등급 기준)")
    fig_cap_bar.add_hline(y=1.00, line_dash='dot', line_color=C_ORANGE,
                          annotation_text="1.00 (최소 기준)")
    fig_cap_bar.update_layout(title="공정능력지수 비교", height=360,
                               yaxis_title="공정능력지수", xaxis_title="지수 종류",
                               margin=dict(t=50, b=40))
    st.plotly_chart(fig_cap_bar, use_container_width=True)

    # 히스토그램 + 정규곡선
    st.markdown("#### 측정값 분포 (히스토그램)")
    st.caption(
        f"전체 {len(all_values)}개 개별 측정값의 분포입니다 "
        f"({subgroups.shape[0]}부분군 × {subgroups.shape[1]}개/부분군). "
        "Cp/Cpk 산출에는 이 히스토그램이 아닌 σ_within = R̄/d₂ (부분군 범위 기반 추정값)이 사용됩니다."
    )

    fig_hist = go.Figure()

    # 히스토그램 (Phase 1 정제 데이터 기준)
    fig_hist.add_trace(go.Histogram(
        x=clean_values, nbinsx=20,
        marker_color='rgba(70,130,180,0.6)',
        name='측정값 (정제)',
        histnorm='probability density',
    ))

    # 정규 분포 곡선 오버레이
    x_range = np.linspace(clean_values.min() - 3 * sigma_overall,
                          clean_values.max() + 3 * sigma_overall, 300)
    pdf = stats.norm.pdf(x_range, cr['xbar'], sigma_overall)
    fig_hist.add_trace(go.Scatter(
        x=x_range, y=pdf,
        mode='lines', line=dict(color=C_BLUE, width=2),
        name='정규분포 곡선'
    ))

    # 규격선 및 기준선 — y를 paper 기준으로 분산 배치해 겹침 방지
    vline_specs = [
        (LSL,         C_RED,   f'LSL={LSL:.1f}',        0.97, 'right'),
        (USL,         C_RED,   f'USL={USL:.1f}',        0.97, 'left'),
        (target,      C_GREEN, f'Target={target:.1f}',  0.62, 'right'),
        (cr['xbar'],  C_BLUE,  f'X̄={cr["xbar"]:.2f}',  0.38, 'left'),
    ]
    for val, clr, lbl, y_pos, xanchor in vline_specs:
        fig_hist.add_vline(
            x=val, line_color=clr, line_dash='dash',
            annotation=dict(
                text=lbl,
                yref='paper',
                y=y_pos,
                xanchor=xanchor,
                font=dict(size=11),
            ),
        )

    fig_hist.update_layout(
        title="측정값 분포 및 규격 한계",
        height=400,
        xaxis_title="측정값",
        yaxis_title="확률밀도",
        showlegend=True,
        margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    st.divider()

    # ---- 부분군별 Cp/Cpk ----
    if subgroups is not None and chart_type != 'I-MR':
        st.markdown("### 3. 부분군별 Cp / Cpk 비교")

        # Phase 1 정제된 부분군만 사용
        clean_subgroups = subgroups[phases[-1]['active_indices']] if phases else subgroups
        sg_df = calc_subgroup_capability(clean_subgroups, USL, LSL, chart_type)

        # 바 차트
        sg_colors_cp  = [C_RED if v < 1.00 else C_BLUE for v in sg_df['Cp'].fillna(0)]
        sg_colors_cpk = [C_RED if v < 1.00 else C_BLUE for v in sg_df['Cpk'].fillna(0)]

        fig_sg = make_subplots(rows=1, cols=2, subplot_titles=('부분군별 Cp', '부분군별 Cpk'))

        fig_sg.add_trace(go.Bar(
            x=sg_df['부분군'], y=sg_df['Cp'],
            marker_color=sg_colors_cp,
            text=[f"{v:.2f}" for v in sg_df['Cp'].fillna(0)],
            textposition='outside',
            name='Cp',
        ), row=1, col=1)

        fig_sg.add_trace(go.Bar(
            x=sg_df['부분군'], y=sg_df['Cpk'],
            marker_color=sg_colors_cpk,
            text=[f"{v:.2f}" for v in sg_df['Cpk'].fillna(0)],
            textposition='outside',
            name='Cpk',
        ), row=1, col=2)

        for col_idx in [1, 2]:
            fig_sg.add_hline(y=1.00, line_dash='dash', line_color=C_RED,
                             annotation_text="1.00 기준", row=1, col=col_idx)

        fig_sg.update_layout(height=420, showlegend=False,
                              margin=dict(t=50, b=40))
        st.plotly_chart(fig_sg, use_container_width=True)

        # 문제 부분군 자동 식별
        problem_sg = sg_df[sg_df['Cpk'] < 1.00]
        if not problem_sg.empty:
            st.error(f"Cpk < 1.00 부분군: {problem_sg['부분군'].tolist()} — 해당 부분군의 원인 분석이 필요합니다.")
        else:
            st.success("모든 부분군의 Cpk가 1.00 이상입니다.")

        with st.expander("부분군별 상세 데이터"):
            st.dataframe(sg_df, use_container_width=True, hide_index=True)

    st.divider()

    # ---- Sigma 개선 시뮬레이션 ----
    st.markdown("### 4. Sigma 개선 시뮬레이션")
    st.markdown(
        "> **왜 sigma를 목표로 삼는가?**  \n"
        "> Cpk = min(CPU, CPL) = (USL − X̄) / 3σ 또는 (X̄ − LSL) / 3σ 로 정의됩니다.  \n"
        "> 공정 평균이 목표에 근접해 있을 때, 공정능력 향상의 핵심은 **산포(σ) 감소**입니다.  \n"
        "> σ를 줄이면 Cp와 Cpk가 동시에 향상되며, 불량률이 지수적으로 감소합니다."
    )

    sigma_reduce_pct = st.slider("Sigma 감소율 (%)", min_value=0, max_value=50, value=10, step=1)

    reduce_range = np.arange(0, 51, 1)
    sim_Cp  = []
    sim_Cpk = []

    for pct in reduce_range:
        new_sigma = sigma_within * (1 - pct / 100)
        new_Cp  = (USL - LSL) / (6 * new_sigma) if new_sigma > 0 else np.nan
        new_CPU = (USL - cr['xbar']) / (3 * new_sigma) if new_sigma > 0 else np.nan
        new_CPL = (cr['xbar'] - LSL) / (3 * new_sigma) if new_sigma > 0 else np.nan
        new_Cpk = min(new_CPU, new_CPL) if (new_sigma > 0) else np.nan
        sim_Cp.append(new_Cp)
        sim_Cpk.append(new_Cpk)

    fig_sim = go.Figure()
    fig_sim.add_trace(go.Scatter(x=reduce_range, y=sim_Cp,
                                  mode='lines', name='Cp', line=dict(color=C_BLUE, width=2)))
    fig_sim.add_trace(go.Scatter(x=reduce_range, y=sim_Cpk,
                                  mode='lines', name='Cpk', line=dict(color=C_ORANGE, width=2)))

    # 현재 감소율 마커
    cur_Cp  = sigma_within * (1 - sigma_reduce_pct / 100)
    cur_cp_val  = (USL - LSL) / (6 * cur_Cp)
    cur_cpu_val = (USL - cr['xbar']) / (3 * cur_Cp)
    cur_cpl_val = (cr['xbar'] - LSL) / (3 * cur_Cp)
    cur_cpk_val = min(cur_cpu_val, cur_cpl_val)

    fig_sim.add_trace(go.Scatter(
        x=[sigma_reduce_pct, sigma_reduce_pct],
        y=[cur_cp_val, cur_cpk_val],
        mode='markers',
        marker=dict(color=C_RED, size=12, symbol='circle'),
        name=f'현재 ({sigma_reduce_pct}% 감소)',
    ))

    for y_val, lbl, clr in [(1.67, '1.67 (0등급)', C_GREEN),
                              (1.33, '1.33 (1등급)', C_BLUE),
                              (1.00, '1.00 (2등급)', C_ORANGE)]:
        fig_sim.add_hline(y=y_val, line_dash='dash', line_color=clr,
                          annotation_text=lbl, annotation_position='right')

    fig_sim.update_layout(
        title=f"Sigma 감소율에 따른 Cp/Cpk 변화  |  현재: Cp={cur_cp_val:.3f}, Cpk={cur_cpk_val:.3f}",
        height=420,
        xaxis_title="Sigma 감소율 (%)",
        yaxis_title="공정능력지수",
        legend=dict(x=0.02, y=0.98),
        margin=dict(t=60, b=40),
    )
    st.plotly_chart(fig_sim, use_container_width=True)

    # 목표 등급 달성 최소 감소율 자동 계산
    target_grades = {'0등급 (Cpk≥1.67)': 1.67, '1등급 (Cpk≥1.33)': 1.33, '2등급 (Cpk≥1.00)': 1.00}
    info_rows = []
    for g_name, g_threshold in target_grades.items():
        needed_pct = None
        for pct in reduce_range:
            new_sigma = sigma_within * (1 - pct / 100)
            new_CPU = (USL - cr['xbar']) / (3 * new_sigma) if new_sigma > 0 else np.nan
            new_CPL = (cr['xbar'] - LSL) / (3 * new_sigma) if new_sigma > 0 else np.nan
            new_Cpk = min(new_CPU, new_CPL) if new_sigma > 0 else np.nan
            if not np.isnan(new_Cpk) and new_Cpk >= g_threshold:
                needed_pct = pct
                break
        info_rows.append({'목표 등급': g_name,
                          '필요 최소 감소율': f"{needed_pct}%" if needed_pct is not None else "50% 이상 필요"})

    st.markdown("**목표 등급 달성을 위한 최소 Sigma 감소율**")
    st.dataframe(pd.DataFrame(info_rows), use_container_width=True, hide_index=True)


# ============================================================
# TAB 3: 계수형 관리도
# ============================================================
with tab3:
    if defects_df is None:
        st.info("사이드바에서 계수형 CSV 파일을 업로드하거나 '샘플 데이터 사용'을 선택하세요.")
        st.stop()

    n_inspect = defects_df.iloc[:, 1].values
    is_const_n = (n_inspect.max() == n_inspect.min())

    st.subheader(f"관리도 자동 선택: {'검사수 일정 → NP 관리도 (주)' if is_const_n else '검사수 가변 → P 관리도 (주)'}")

    lot_labels = list(range(1, len(defects_df) + 1))

    def draw_attribute_chart(result, lot_labels, title, ylabel):
        fig = go.Figure()
        vals = result['values']
        UCL  = result['UCL']
        CL   = result['CL']
        LCL  = result['LCL']
        viol = set(result['violations'])

        # UCL/LCL이 배열인 경우 (P 관리도)
        ucl_arr = UCL if isinstance(UCL, np.ndarray) else np.full(len(vals), UCL)
        lcl_arr = LCL if isinstance(LCL, np.ndarray) else np.full(len(vals), LCL)

        colors = [C_RED if i in viol else C_BLUE for i in range(len(vals))]
        symbols = ['x' if i in viol else 'circle' for i in range(len(vals))]

        fig.add_trace(go.Scatter(
            x=lot_labels, y=vals,
            mode='lines+markers',
            marker=dict(color=colors, size=9, symbol=symbols,
                        line=dict(color='white', width=1)),
            line=dict(color=C_BLUE, width=1.5),
            name=ylabel,
        ))

        if isinstance(UCL, np.ndarray):
            fig.add_trace(go.Scatter(x=lot_labels, y=ucl_arr,
                                      mode='lines', line=dict(color=C_RED, dash='dash'), name='UCL'))
            fig.add_trace(go.Scatter(x=lot_labels, y=lcl_arr,
                                      mode='lines', line=dict(color=C_RED, dash='dash'), name='LCL'))
        else:
            fig.add_hline(y=UCL, line_color=C_RED, line_dash='dash',
                          annotation_text=f'UCL={UCL:.4f}', annotation_position='right')
            if LCL > 0:
                fig.add_hline(y=LCL, line_color=C_RED, line_dash='dash',
                              annotation_text=f'LCL={LCL:.4f}', annotation_position='right')

        fig.add_hline(y=CL, line_color=C_GREEN,
                      annotation_text=f'CL={CL:.4f}', annotation_position='right')

        # 이탈 로트 강조 텍스트
        for i in viol:
            fig.add_annotation(
                x=lot_labels[i], y=vals[i],
                text=f"로트 {lot_labels[i]}",
                showarrow=True, arrowhead=2,
                arrowcolor=C_RED, font=dict(color=C_RED, size=10),
                ay=-30,
            )

        fig.update_layout(title=title, height=420,
                          xaxis_title="로트 번호", yaxis_title=ylabel,
                          showlegend=False, margin=dict(t=50, r=120, b=40))
        return fig

    # NP 관리도
    st.markdown("#### NP 관리도 (불량품 수)")
    fig_np = draw_attribute_chart(np_result, lot_labels, "NP 관리도", "불량수")
    st.plotly_chart(fig_np, use_container_width=True)

    if np_result['violations']:
        viol_lots = [lot_labels[i] for i in np_result['violations']]
        viol_np   = [int(np_result['values'][i]) for i in np_result['violations']]
        viol_info = pd.DataFrame({'이탈 로트': viol_lots, '불량수': viol_np})
        st.error(f"NP 관리도 이탈 로트: {viol_lots} — 관리 한계를 벗어난 로트입니다. 이상 원인을 조사하세요.")
        st.dataframe(viol_info, use_container_width=True, hide_index=True)
    else:
        st.success("NP 관리도 이탈 로트 없음. 계수형 공정이 안정적입니다.")

    st.divider()

    # P 관리도
    st.markdown("#### P 관리도 (불량률)")
    fig_p = draw_attribute_chart(p_result, lot_labels, "P 관리도", "불량률 (p)")
    st.plotly_chart(fig_p, use_container_width=True)

    if p_result['violations']:
        viol_lots_p = [lot_labels[i] for i in p_result['violations']]
        viol_p_vals = [round(float(p_result['values'][i]), 4) for i in p_result['violations']]
        viol_info_p = pd.DataFrame({'이탈 로트': viol_lots_p, '불량률': viol_p_vals})
        st.error(f"P 관리도 이탈 로트 발생: {viol_lots_p}")
        st.dataframe(viol_info_p, use_container_width=True, hide_index=True)
    else:
        st.success("P 관리도 이탈 로트 없음.")

    st.divider()
    st.markdown(f"**전체 평균 불량률: {p_result['p_bar']:.4f}  ({p_result['p_bar']*100:.2f}%)**")


# ============================================================
# TAB 4: 종합 요약
# ============================================================
with tab4:
    st.markdown("### 전체 분석 결과 종합 요약")

    # ---- SPC 결과 요약 ----
    if final_result is not None:
        st.markdown("#### SPC 분석 결과")
        if chart_type == 'I-MR':
            spc_row = {
                '관리도 유형': chart_type,
                'UCL': round(final_result['UCL_X'], 4),
                'CL':  round(final_result['CL_X'],  4),
                'LCL': round(final_result['LCL_X'],  4),
                'σ (군내)': round(sigma_within, 4),
                'Nelson 위반 규칙 수': sum(1 for v in (nelson_viol or {}).values() if v),
            }
        else:
            n_iter = len(phases) if phases else 0
            spc_row = {
                '관리도 유형': chart_type,
                'Phase 1 반복 횟수': n_iter,
                'UCL (Xbar)': round(final_result['UCL_xbar'], 4),
                'CL (Xbar)':  round(final_result['CL_xbar'],  4),
                'LCL (Xbar)': round(final_result['LCL_xbar'],  4),
                'σ (군내)': round(sigma_within, 4),
                'Nelson 위반 규칙 수': sum(1 for v in (nelson_viol or {}).values() if v),
            }
        st.dataframe(pd.DataFrame([spc_row]), use_container_width=True, hide_index=True)

    # ---- 공정능력 결과 요약 ----
    if cap_result is not None:
        st.markdown("#### 공정능력분석 결과")
        cr = cap_result
        cap_row = {
            'Cp':  f"{cr['Cp']:.4f}  ({cr['Cp_grade']})",
            'Cpk': f"{cr['Cpk']:.4f}  ({cr['Cpk_grade']})",
            'Pp':  f"{cr['Pp']:.4f}  ({cr['Pp_grade']})",
            'Ppk': f"{cr['Ppk']:.4f}  ({cr['Ppk_grade']})",
            'σ (군내)': f"{cr['sigma_within']:.4f}",
            'σ (전체)': f"{cr['sigma_overall']:.4f}",
            'Xbar': f"{cr['xbar']:.4f}",
        }
        st.dataframe(pd.DataFrame([cap_row]), use_container_width=True, hide_index=True)

    # ---- 계수형 결과 요약 ----
    if np_result is not None and p_result is not None:
        st.markdown("#### 계수형 관리도 결과")
        attr_row = {
            '평균 불량률 (p̄)': f"{p_result['p_bar']:.4f}  ({p_result['p_bar']*100:.2f}%)",
            '평균 불량수 (np̄)': f"{np_result['np_bar']:.2f}",
            'NP 관리도 이탈 로트 수': len(np_result['violations']),
            'P 관리도 이탈 로트 수': len(p_result['violations']),
        }
        st.dataframe(pd.DataFrame([attr_row]), use_container_width=True, hide_index=True)

    st.divider()

    # ---- 개선 방향 자동 생성 ----
    st.markdown("### 개선 방향 및 조치 권고")

    recommendations = []

    if cap_result is not None:
        cr = cap_result

        # Cp > Cpk → 공정 평균 편향
        if not (np.isnan(cr['Cp']) or np.isnan(cr['Cpk'])):
            if cr['Cp'] - cr['Cpk'] > 0.15:
                recommendations.append((
                    "공정 평균 보정 필요",
                    f"Cp({cr['Cp']:.3f}) > Cpk({cr['Cpk']:.3f}): 공정 산포는 양호하나 평균이 "
                    f"목표값({target})에서 벗어나 있습니다. 공정 세팅값을 조정하여 평균을 목표에 근접시키세요.",
                    "warning"
                ))

        # Cp >> Pp → 군간 변동 큼
        if not (np.isnan(cr['Cp']) or np.isnan(cr['Pp'])):
            if cr['Cp'] - cr['Pp'] > 0.2:
                recommendations.append((
                    "로트 간 변동 감소 필요",
                    f"Cp({cr['Cp']:.3f}) >> Pp({cr['Pp']:.3f}): 군내 변동은 작으나 로트 간 변동이 큽니다. "
                    "원재료 로트별 특성 산포, 설비 조건 변화, 작업 교대별 차이를 점검하세요.",
                    "warning"
                ))

        # Ppk < 1.33 → sigma_overall 개선 필요 (Ppk는 전체 sigma 기반)
        if not np.isnan(cr['Ppk']) and cr['Ppk'] < 1.33:
            # Ppk = min(CPU_p, CPL_p) 제한 요인에서 필요 σ_overall 역산
            limiting_dist = min(USL - cr['xbar'], cr['xbar'] - LSL)
            needed_sigma_overall = limiting_dist / (3 * 1.33)
            reduce_needed_overall = max(0, (1 - needed_sigma_overall / cr['sigma_overall']) * 100)
            recommendations.append((
                "전체 Sigma (σ_overall) 개선 필요",
                f"Ppk={cr['Ppk']:.3f} < 1.33 (1등급 기준).  \n"
                f"Ppk는 σ_overall(전체 표준편차, 군내+군간 변동 포함) 기반 지수입니다.  \n"
                f"현재 σ_overall={cr['sigma_overall']:.4f} → 목표 σ_overall={needed_sigma_overall:.4f}  \n"
                f"전체 sigma를 약 **{reduce_needed_overall:.1f}%** 감소시켜야 1등급에 도달합니다.  \n"
                "군내 변동(σ_within)뿐 아니라 군간 변동도 포함된 지표이므로, "
                "로트 간 산포 감소가 병행되어야 합니다.",
                "error"
            ))

    # Nelson Rules 위반 요약 (통계적 사실만 기술)
    if nelson_viol:
        violated_rules = {k: v for k, v in nelson_viol.items() if v}
        if violated_rules:
            rule_labels = {
                'rule1': 'Rule 1 (3σ 이탈)',
                'rule2': 'Rule 2 (9점 편향)',
                'rule3': 'Rule 3 (6점 추세)',
                'rule5': 'Rule 5 (2/3점 2σ 초과)',
                'rule6': 'Rule 6 (4/5점 1σ 초과)',
            }
            viol_summary = ', '.join(rule_labels[k] for k in violated_rules)
            recommendations.append((
                "Nelson Rules 위반 탐지",
                f"위반 규칙: {viol_summary}.  \n"
                "공정이 통계적으로 안정(in-control) 상태가 아닙니다. "
                "SPC 탭에서 위반 부분군을 확인하고 이상 원인(Special Cause)을 조사하세요.",
                "warning"
            ))

    if np_result is not None and np_result['violations']:
        recommendations.append((
            "계수형 관리도 이탈 로트 발생",
            f"관리 한계를 벗어난 로트: {[i+1 for i in np_result['violations']]}.  \n"
            "해당 로트에 대해 이상 원인 조사 및 재발 방지 조치가 필요합니다.",
            "error"
        ))

    if not recommendations:
        st.success("현재 공정 상태가 양호합니다. 지속적인 모니터링을 유지하세요.")
    else:
        for title_r, msg_r, severity in recommendations:
            if severity == "error":
                st.error(f"**{title_r}**\n\n{msg_r}")
            else:
                st.warning(f"**{title_r}**\n\n{msg_r}")

    st.divider()
    st.caption("본 대시보드는 Streamlit + Plotly 기반의 SPC/공정능력 분석 도구입니다. 분석 결과는 엔지니어의 도메인 판단과 함께 활용하세요.")
