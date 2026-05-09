from pyomo.environ import (
    ConcreteModel, Var, Objective, Constraint,
    NonNegativeReals, NonNegativeIntegers,
    minimize, value,
)
from pyomo.opt import SolverFactory, TerminationCondition

DEFAULT_PARAMS = {
    "c_regular":     640,   # 4천원/hr × 8hr/day × 20day/mon
    "c_overtime":    6,     # 초과근무 6천원/hr
    "c_hire":        300,   # 고용비 300천원/인
    "c_fire":        500,   # 해고비 500천원/인
    "c_inventory":   2,     # 재고유지비 2천원/개/월
    "c_backlog":     5,     # 부재고비 5천원/개/월
    "c_material":    10,    # 재료비 10천원/개
    "c_subcontract": 30,    # 하청비 30천원/개
    "W0":            80,    # 초기 종업원 수
    "I0":            1000,  # 초기 재고
    "I_min_final":   500,   # 최종 재고 하한
    "std_time":      4,     # 표준작업시간 hr/개
    "days_per_month": 20,
    "hours_per_day":  8,
    "overtime_limit": 10,   # 초과시간 한도 hr/인/월
}


def setup_model(D, params, type_mp="LP"):
    TH = len(D)
    TIME = range(0, TH + 1)
    T = range(1, TH + 1)
    type_var = NonNegativeIntegers if type_mp == "IP" else NonNegativeReals

    m = ConcreteModel()
    m.W = Var(TIME, domain=type_var, bounds=(0, None))
    m.H = Var(TIME, domain=type_var, bounds=(0, None))
    m.L = Var(TIME, domain=type_var, bounds=(0, None))
    m.P = Var(TIME, domain=type_var, bounds=(0, None))
    m.I = Var(TIME, domain=type_var, bounds=(0, None))
    m.S = Var(TIME, domain=type_var, bounds=(0, None))
    m.C = Var(TIME, domain=type_var, bounds=(0, None))
    m.O = Var(TIME, domain=type_var, bounds=(0, None))

    # 정규시간 최대 생산량 = hours_per_day × days_per_month / std_time = 40 개/인/월
    prod_per_worker = (params["hours_per_day"] * params["days_per_month"]) / params["std_time"]

    # 목적함수
    def obj_rule(m):
        return sum(
            params["c_regular"]     * m.W[t] +
            params["c_overtime"]    * m.O[t] +
            params["c_hire"]        * m.H[t] +
            params["c_fire"]        * m.L[t] +
            params["c_inventory"]   * m.I[t] +
            params["c_backlog"]     * m.S[t] +
            params["c_material"]    * m.P[t] +
            params["c_subcontract"] * m.C[t]
            for t in T
        )
    m.obj = Objective(rule=obj_rule, sense=minimize)

    # 1. 노동력 균형: Wt = W(t-1) + Ht - Lt
    m.workforce_balance = Constraint(
        T, rule=lambda m, t: m.W[t] == m.W[t - 1] + m.H[t] - m.L[t]
    )

    # 2. 생산능력: Pt ≤ 40·Wt + Ot/4
    m.production_capacity = Constraint(
        T, rule=lambda m, t: m.P[t] <= prod_per_worker * m.W[t] + m.O[t] / params["std_time"]
    )

    # 3. 재고균형: It = I(t-1) + Pt + Ct - Dt - S(t-1) + St
    m.inventory_balance = Constraint(
        T, rule=lambda m, t: m.I[t] == m.I[t - 1] + m.P[t] + m.C[t] - D[t - 1] - m.S[t - 1] + m.S[t]
    )

    # 4. 초과근무 한도: Ot ≤ 10·Wt
    m.overtime_limit = Constraint(
        T, rule=lambda m, t: m.O[t] <= params["overtime_limit"] * m.W[t]
    )

    # 초기 조건
    m.W[0].fix(params["W0"])
    m.I[0].fix(params["I0"])
    m.S[0].fix(0)

    # 최종 조건
    m.final_inventory = Constraint(expr=m.I[TH] >= params["I_min_final"])
    m.final_backlog   = Constraint(expr=m.S[TH] == 0)

    return m


def solve_and_extract(D, params, type_mp="LP"):
    m = setup_model(D, params, type_mp)

    solver = None
    for name in ["glpk", "cbc", "glpk_executable"]:
        s = SolverFactory(name)
        if s.available():
            solver = s
            break
    if solver is None:
        return None, "사용 가능한 solver가 없습니다. glpk 또는 cbc를 설치하세요."

    result = solver.solve(m, tee=False)

    if result.solver.termination_condition != TerminationCondition.optimal:
        return None, f"최적해를 찾지 못했습니다: {result.solver.termination_condition}"

    TH = len(D)
    T = range(1, TH + 1)

    res = {
        "W": [value(m.W[t]) for t in T],
        "H": [value(m.H[t]) for t in T],
        "L": [value(m.L[t]) for t in T],
        "P": [value(m.P[t]) for t in T],
        "I": [value(m.I[t]) for t in T],
        "S": [value(m.S[t]) for t in T],
        "C": [value(m.C[t]) for t in T],
        "O": [value(m.O[t]) for t in T],
        "total_cost":        value(m.obj),
        "cost_regular":      sum(params["c_regular"]     * value(m.W[t]) for t in T),
        "cost_overtime":     sum(params["c_overtime"]    * value(m.O[t]) for t in T),
        "cost_hire":         sum(params["c_hire"]        * value(m.H[t]) for t in T),
        "cost_fire":         sum(params["c_fire"]        * value(m.L[t]) for t in T),
        "cost_inventory":    sum(params["c_inventory"]   * value(m.I[t]) for t in T),
        "cost_backlog":      sum(params["c_backlog"]     * value(m.S[t]) for t in T),
        "cost_material":     sum(params["c_material"]    * value(m.P[t]) for t in T),
        "cost_subcontract":  sum(params["c_subcontract"] * value(m.C[t]) for t in T),
    }
    return res, None
