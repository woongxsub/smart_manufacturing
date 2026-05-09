import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from model import solve_and_extract, DEFAULT_PARAMS

MONTHS = ["1월", "2월", "3월", "4월", "5월", "6월"]
DEFAULT_DEMAND = [1600, 3000, 3200, 3800, 2200, 2200]
COST_COLORS = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3", "#FF6692", "#B6E880"]

st.set_page_config(page_title="총괄생산계획 최적화", layout="wide")
st.title("총괄생산계획 (APP) 최적화 대시보드")
st.caption("원예장비 제조업체 6개월 생산계획 — Pyomo + GLPK")

# ── 사이드바 ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("파라미터 설정")

    st.subheader("월별 수요 (ea/월)")
    D = [
        st.number_input(m, min_value=0, max_value=20000,
                        value=DEFAULT_DEMAND[i], step=100, key=f"d{i}")
        for i, m in enumerate(MONTHS)
    ]

    st.subheader("비용 파라미터 (단위: 천원)")
    params = DEFAULT_PARAMS.copy()
    params["c_inventory"]   = st.number_input("재고유지비 (천원/개/월)",   value=2,   min_value=0, step=1)
    params["c_backlog"]     = st.number_input("부재고비용 (천원/개/월)",   value=5,   min_value=0, step=1)
    params["c_hire"]        = st.number_input("고용비용 (천원/인)",        value=300, min_value=0, step=10)
    params["c_fire"]        = st.number_input("해고비용 (천원/인)",        value=500, min_value=0, step=10)
    params["c_subcontract"] = st.number_input("하청비용 (천원/개)",        value=30,  min_value=0, step=1)

    st.subheader("초기 조건")
    params["W0"]          = st.number_input("초기 종업원 수 (명)", value=80,   min_value=1,   step=1)
    params["I0"]          = st.number_input("초기 재고 (개)",      value=1000, min_value=0,   step=100)
    params["I_min_final"] = st.number_input("최종 재고 하한 (개)", value=500,  min_value=0,   step=100)

    st.subheader("모델 유형")
    type_label = st.radio("선택", ["LP (연속 최적화)", "IP (정수 최적화)"], label_visibility="collapsed")
    type_mp = "LP" if "LP" in type_label else "IP"

    run_btn = st.button("최적화 실행", type="primary", use_container_width=True)

# ── 최적화 실행 ─────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("최적화 계산 중..."):
        res, err = solve_and_extract(D, params, type_mp)
    if err:
        st.error(f"최적화 실패: {err}")
        st.session_state.pop("result", None)
    else:
        st.session_state["result"] = res
        st.session_state["D"]      = D
        st.session_state["params"] = params

if "result" not in st.session_state:
    st.info("사이드바에서 파라미터를 설정하고 **최적화 실행** 버튼을 누르세요.")
    st.stop()

res    = st.session_state["result"]
D_used = st.session_state["D"]
p      = st.session_state["params"]

# ── 섹션 1: 총비용 요약 ────────────────────────────────────────────────────
st.header("1. 총비용 요약")

cost_labels = ["정규노동비", "초과근무비", "고용비", "해고비", "재고유지비", "부재고비", "재료비", "하청비"]
cost_values = [
    res["cost_regular"], res["cost_overtime"],
    res["cost_hire"],    res["cost_fire"],
    res["cost_inventory"], res["cost_backlog"],
    res["cost_material"], res["cost_subcontract"],
]

col_metric, col_pie = st.columns([1, 2])
with col_metric:
    st.metric("총비용", f"{res['total_cost']:,.0f} 천원")
    st.divider()
    for label, val in zip(cost_labels, cost_values):
        st.metric(label, f"{val:,.0f} 천원")

with col_pie:
    fig_pie = go.Figure(go.Pie(
        labels=cost_labels, values=cost_values,
        hole=0.45, marker_colors=COST_COLORS,
        textinfo="label+percent",
    ))
    fig_pie.update_layout(title="비용 구성 비율", height=420, showlegend=False)
    st.plotly_chart(fig_pie, use_container_width=True)

# ── 섹션 2: 월별 생산계획 ─────────────────────────────────────────────────
st.header("2. 월별 생산계획")

fig2 = go.Figure()
fig2.add_trace(go.Bar(name="수요",   x=MONTHS, y=D_used,   marker_color="#AED6F1"))
fig2.add_trace(go.Bar(name="생산량", x=MONTHS, y=res["P"], marker_color="#2E86C1"))
fig2.add_trace(go.Bar(name="하청",   x=MONTHS, y=res["C"], marker_color="#F39C12"))
if any(s > 0.01 for s in res["S"]):
    fig2.add_trace(go.Bar(name="부족재고", x=MONTHS, y=res["S"], marker_color="#E74C3C"))
fig2.add_trace(go.Scatter(
    name="월말재고", x=MONTHS, y=res["I"],
    mode="lines+markers", line=dict(color="#27AE60", width=2),
    yaxis="y2",
))
fig2.update_layout(
    barmode="group",
    yaxis=dict(title="수량 (개)"),
    yaxis2=dict(title="재고 (개)", overlaying="y", side="right", showgrid=False),
    legend=dict(orientation="h", y=1.08),
    height=400,
)
st.plotly_chart(fig2, use_container_width=True)

# ── 섹션 3: 인력 계획 ──────────────────────────────────────────────────────
st.header("3. 인력 계획")

col_wf, col_ot = st.columns(2)
with col_wf:
    fig3a = go.Figure()
    fig3a.add_trace(go.Bar(name="종업원 수", x=MONTHS, y=res["W"], marker_color="#1ABC9C"))
    fig3a.add_trace(go.Bar(name="고용",      x=MONTHS, y=res["H"], marker_color="#2ECC71"))
    fig3a.add_trace(go.Bar(name="해고",      x=MONTHS, y=res["L"], marker_color="#E74C3C"))
    fig3a.update_layout(barmode="group", title="월별 인력 변동 (명)",
                        yaxis_title="인원 (명)", height=350)
    st.plotly_chart(fig3a, use_container_width=True)

with col_ot:
    fig3b = go.Figure()
    fig3b.add_trace(go.Bar(name="초과근무 시간", x=MONTHS, y=res["O"], marker_color="#F39C12"))
    # 초과근무 한도 라인
    ot_limit = [p["overtime_limit"] * res["W"][i] for i in range(6)]
    fig3b.add_trace(go.Scatter(
        name="한도", x=MONTHS, y=ot_limit,
        mode="lines+markers", line=dict(color="#E74C3C", dash="dash"),
    ))
    fig3b.update_layout(title="월별 초과근무 시간 (hr/월)",
                        yaxis_title="초과시간 (hr)", height=350)
    st.plotly_chart(fig3b, use_container_width=True)

# ── 섹션 4: 비용 breakdown ────────────────────────────────────────────────
st.header("4. 월별 비용 분해")

month_costs = [
    [p["c_regular"]     * res["W"][i] for i in range(6)],
    [p["c_overtime"]    * res["O"][i] for i in range(6)],
    [p["c_hire"]        * res["H"][i] for i in range(6)],
    [p["c_fire"]        * res["L"][i] for i in range(6)],
    [p["c_inventory"]   * res["I"][i] for i in range(6)],
    [p["c_backlog"]     * res["S"][i] for i in range(6)],
    [p["c_material"]    * res["P"][i] for i in range(6)],
    [p["c_subcontract"] * res["C"][i] for i in range(6)],
]

fig4 = go.Figure()
for label, vals, color in zip(cost_labels, month_costs, COST_COLORS):
    fig4.add_trace(go.Bar(name=label, x=MONTHS, y=vals, marker_color=color))
fig4.update_layout(
    barmode="stack", title="월별 비용 분해 (천원)",
    yaxis_title="비용 (천원)", legend=dict(orientation="h", y=1.08), height=420,
)
st.plotly_chart(fig4, use_container_width=True)

# ── 섹션 5: 계획 적절성 판단 ──────────────────────────────────────────────
st.header("5. 계획 적절성 판단")

prod_per_worker = (p["hours_per_day"] * p["days_per_month"]) / p["std_time"]  # 40
EPS = 1e-4

col_chk, col_rate = st.columns(2)

with col_chk:
    st.subheader("제약조건 충족 여부")

    all_ok = True
    for i, month in enumerate(MONTHS):
        max_prod  = prod_per_worker * res["W"][i] + res["O"][i] / p["std_time"]
        ot_max    = p["overtime_limit"] * res["W"][i]
        prod_ok   = res["P"][i] <= max_prod + EPS
        ot_ok     = res["O"][i] <= ot_max  + EPS
        prod_icon = "✅" if prod_ok else "❌"
        ot_icon   = "✅" if ot_ok   else "❌"
        if not (prod_ok and ot_ok):
            all_ok = False
        st.write(
            f"**{month}** — "
            f"생산능력 {prod_icon} `P={res['P'][i]:.1f} / {max_prod:.1f}`  "
            f"초과근무 {ot_icon} `O={res['O'][i]:.1f} / {ot_max:.1f}`"
        )

    final_inv_ok = res["I"][-1] >= p["I_min_final"] - EPS
    final_bl_ok  = res["S"][-1] <= EPS
    if not (final_inv_ok and final_bl_ok):
        all_ok = False

    st.write(
        f"{'✅' if final_inv_ok else '❌'} **최종 재고** "
        f"`{res['I'][-1]:.1f}` ≥ {p['I_min_final']}"
    )
    st.write(
        f"{'✅' if final_bl_ok else '❌'} **최종 부족재고** "
        f"`{res['S'][-1]:.4f}` ≈ 0"
    )

    if all_ok:
        st.success("모든 제약조건 충족")
    else:
        st.error("일부 제약조건 위반 — 위 항목 확인")

with col_rate:
    st.subheader("월별 수요충족률")
    for i, month in enumerate(MONTHS):
        rate = (D_used[i] - res["S"][i]) / D_used[i] * 100 if D_used[i] > 0 else 100.0
        rate = max(0.0, rate)
        color = "green" if rate >= 99.9 else "red"
        st.markdown(
            f"**{month}**: <span style='color:{color}; font-size:1.1em'>{rate:.1f}%</span>",
            unsafe_allow_html=True,
        )

# ── 섹션 6: 결과 테이블 ───────────────────────────────────────────────────
st.header("6. 결과 테이블 (결정변수)")

df = pd.DataFrame({
    "월":          MONTHS,
    "종업원 (명)": [f"{v:.2f}" for v in res["W"]],
    "고용 (명)":   [f"{v:.2f}" for v in res["H"]],
    "해고 (명)":   [f"{v:.2f}" for v in res["L"]],
    "생산량 (개)": [f"{v:.2f}" for v in res["P"]],
    "재고 (개)":   [f"{v:.2f}" for v in res["I"]],
    "부족재고 (개)":[f"{v:.2f}" for v in res["S"]],
    "하청 (개)":   [f"{v:.2f}" for v in res["C"]],
    "초과시간 (hr)":[f"{v:.2f}" for v in res["O"]],
})
st.dataframe(df, use_container_width=True, hide_index=True)
