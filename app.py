import streamlit as st
import pyomo.environ as pyo
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────
st.set_page_config(
    page_title="총괄생산계획 최적화",
    layout="wide",
    page_icon="🏭"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .kpi-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        color: white;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .kpi-label { font-size: 0.8rem; opacity: 0.7; }
    .kpi-value { font-size: 1.6rem; font-weight: 700; }
    .status-ok   { background:#d4edda; color:#155724; border-radius:8px; padding:0.5rem 1rem; margin:0.3rem 0; }
    .status-warn { background:#fff3cd; color:#856404; border-radius:8px; padding:0.5rem 1rem; margin:0.3rem 0; }
    .status-bad  { background:#f8d7da; color:#721c24; border-radius:8px; padding:0.5rem 1rem; margin:0.3rem 0; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🏭 총괄생산계획 최적화 시스템</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Pyomo 기반 Aggregate Production Planning (APP) | 원예장비 제조업체</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────
# 사이드바: 파라미터 입력
# ─────────────────────────────────────────
st.sidebar.header("⚙️ 파라미터 설정")

st.sidebar.subheader("📅 계획 기간")
num_months = st.sidebar.selectbox("계획 기간 (개월)", [6, 8, 12], index=0)
month_labels = [f"{i+1}월" for i in range(num_months)]

st.sidebar.subheader("📦 월별 예상수요 (개/월)")
default_demands = [1600, 3000, 3200, 3800, 2200, 2200, 2500, 2800, 3000, 2700, 2400, 2100]
demands = []
for i in range(num_months):
    d = st.sidebar.number_input(
        month_labels[i], min_value=0,
        value=default_demands[i] if i < len(default_demands) else 2000,
        step=100, key=f"d_{i}"
    )
    demands.append(d)

st.sidebar.subheader("👷 인력 파라미터")
w0        = st.sidebar.number_input("초기 근로자 수 (명)", min_value=1, value=80)
reg_wage  = st.sidebar.number_input("정규임금 (천원/시간)", min_value=1, value=4)
ot_wage   = st.sidebar.number_input("초과임금 (천원/시간)", min_value=1, value=6)
hire_cost = st.sidebar.number_input("고용비용 (천원/인)", min_value=0, value=300)
fire_cost = st.sidebar.number_input("해고비용 (천원/인)", min_value=0, value=500)
work_days = st.sidebar.number_input("작업일수 (일/월)", min_value=1, value=20)
work_hrs  = st.sidebar.number_input("작업시간 (시간/일)", min_value=1, value=8)
max_ot    = st.sidebar.number_input("초과시간 제한 (시간/인/월)", min_value=0, value=10)

st.sidebar.subheader("📦 재고 파라미터")
i0        = st.sidebar.number_input("초기 재고 (개)", min_value=0, value=1000)
i_final   = st.sidebar.number_input("최종 목표재고 (개)", min_value=0, value=500)
hold_cost = st.sidebar.number_input("재고유지비 (천원/개/월)", min_value=0, value=2)
back_cost = st.sidebar.number_input("부재고비용 (천원/개/월)", min_value=0, value=5)

st.sidebar.subheader("🏭 생산 파라미터")
std_time  = st.sidebar.number_input("작업표준시간 (시간/개)", min_value=0.1, value=4.0, step=0.5)
mat_cost  = st.sidebar.number_input("재료비 (천원/개)", min_value=0, value=10)
sub_cost  = st.sidebar.number_input("하청비용 (천원/개)", min_value=0, value=30)

st.sidebar.subheader("🔧 최적화 방법")
model_type = st.sidebar.radio(
    "모델 유형",
    ["LP (선형계획법)", "IP (정수계획법)"],
    help="LP: 실수해 허용 / IP: 정수해만 허용 (더 정확하지만 느림)"
)
type_mp = "IP" if "IP" in model_type else "LP"

# 시나리오 비교
st.sidebar.subheader("🔄 시나리오 비교")
run_both = st.sidebar.checkbox("LP & IP 동시 비교", value=False)

# ─────────────────────────────────────────
# 최적화 함수
# ─────────────────────────────────────────
def solve_app(demands, w0, i0, i_final,
              reg_wage, ot_wage, hire_cost, fire_cost,
              hold_cost, back_cost, mat_cost, sub_cost,
              work_days, work_hrs, max_ot, std_time, type_mp):

    TH   = len(demands)
    TIME = range(0, TH + 1)
    T    = range(1, TH + 1)

    dtype = pyo.NonNegativeIntegers if type_mp == "IP" else pyo.NonNegativeReals

    m = pyo.ConcreteModel()

    # 결정변수
    m.W = pyo.Var(TIME, domain=dtype,               bounds=(0, None))  # 종업원 수
    m.H = pyo.Var(TIME, domain=dtype,               bounds=(0, None))  # 신규고용
    m.L = pyo.Var(TIME, domain=dtype,               bounds=(0, None))  # 해고
    m.P = pyo.Var(TIME, domain=pyo.NonNegativeReals, bounds=(0, None)) # 생산량
    m.I = pyo.Var(TIME, domain=pyo.NonNegativeReals, bounds=(0, None)) # 재고
    m.S = pyo.Var(TIME, domain=pyo.NonNegativeReals, bounds=(0, None)) # 부족재고
    m.C = pyo.Var(TIME, domain=pyo.NonNegativeReals, bounds=(0, None)) # 하청
    m.O = pyo.Var(TIME, domain=pyo.NonNegativeReals, bounds=(0, None)) # 초과시간

    prod_pw    = (1 / std_time) * work_hrs * work_days  # 인당 생산가능량 (ea/Mon)
    reg_cost_pw = reg_wage * work_hrs * work_days        # 인당 정규임금 (천원/Mon)

    # 목적함수: 총비용 최소화
    m.Cost = pyo.Objective(
        expr=sum(
            reg_cost_pw * m.W[t]
            + ot_wage   * m.O[t]
            + hire_cost * m.H[t]
            + fire_cost * m.L[t]
            + hold_cost * m.I[t]
            + back_cost * m.S[t]
            + mat_cost  * m.P[t]
            + sub_cost  * m.C[t]
            for t in T
        ),
        sense=pyo.minimize
    )

    # 노동력 제약: W_t = W_{t-1} + H_t - L_t
    m.labor = pyo.Constraint(T, rule=lambda m, t:
        m.W[t] == m.W[t-1] + m.H[t] - m.L[t])

    # 생산능력 제약: P_t <= prod_pw * W_t + O_t / std_time
    m.capacity = pyo.Constraint(T, rule=lambda m, t:
        m.P[t] <= prod_pw * m.W[t] + m.O[t] / std_time)

    # 재고균형 제약: I_t = I_{t-1} + P_t + C_t - D_t - S_{t-1} + S_t
    m.inventory = pyo.Constraint(T, rule=lambda m, t:
        m.I[t] == m.I[t-1] + m.P[t] + m.C[t] - demands[t-1] - m.S[t-1] + m.S[t])

    # 초과근무 제약: O_t <= max_ot * W_t
    m.overtime = pyo.Constraint(T, rule=lambda m, t:
        m.O[t] <= max_ot * m.W[t])

    # 초기 조건
    m.W_0 = pyo.Constraint(rule=lambda m: m.W[0] == w0)
    m.I_0 = pyo.Constraint(rule=lambda m: m.I[0] == i0)
    m.S_0 = pyo.Constraint(rule=lambda m: m.S[0] == 0)

    # 최종 조건
    m.last_inv   = pyo.Constraint(rule=lambda m: m.I[TH] >= i_final)
    m.last_short = pyo.Constraint(rule=lambda m: m.S[TH] == 0)

    # 솔버 실행 (HiGHS 우선)
    try:
        solver = pyo.SolverFactory('appsi_highs')
        result = solver.solve(m)
    except Exception:
        solver = pyo.SolverFactory('glpk')
        result = solver.solve(m)

    status = str(result.solver.termination_condition)

    def safe(var, t):
        try:
            v = pyo.value(var[t])
            return v if v is not None else 0.0
        except:
            return 0.0

    return {
        "status": status,
        "cost":   pyo.value(m.Cost),
        "W": [safe(m.W, t) for t in TIME],
        "H": [safe(m.H, t) for t in TIME],
        "L": [safe(m.L, t) for t in TIME],
        "P": [safe(m.P, t) for t in TIME],
        "I": [safe(m.I, t) for t in TIME],
        "S": [safe(m.S, t) for t in TIME],
        "C": [safe(m.C, t) for t in TIME],
        "O": [safe(m.O, t) for t in TIME],
    }

# ─────────────────────────────────────────
# 실행 버튼
# ─────────────────────────────────────────
col_btn1, col_btn2 = st.columns([1, 3])
with col_btn1:
    run_btn = st.button("🚀 최적화 실행", type="primary", use_container_width=True)

if run_btn:
    with st.spinner("Pyomo로 최적화 계산 중..."):
        try:
            kwargs = dict(
                demands=demands, w0=w0, i0=i0, i_final=i_final,
                reg_wage=reg_wage, ot_wage=ot_wage,
                hire_cost=hire_cost, fire_cost=fire_cost,
                hold_cost=hold_cost, back_cost=back_cost,
                mat_cost=mat_cost, sub_cost=sub_cost,
                work_days=work_days, work_hrs=work_hrs,
                max_ot=max_ot, std_time=std_time
            )
            res = solve_app(**kwargs, type_mp=type_mp)
            st.session_state["result"]   = res
            st.session_state["demands"]  = demands
            st.session_state["type_mp"]  = type_mp

            if run_both:
                alt = "IP" if type_mp == "LP" else "LP"
                res2 = solve_app(**kwargs, type_mp=alt)
                st.session_state["result2"]  = res2
                st.session_state["type_mp2"] = alt
            else:
                st.session_state.pop("result2", None)

        except Exception as e:
            st.error(f"오류 발생: {e}")

# ─────────────────────────────────────────
# 결과 표시
# ─────────────────────────────────────────
if "result" in st.session_state:
    res          = st.session_state["result"]
    demands_used = st.session_state["demands"]
    type_mp_used = st.session_state["type_mp"]
    TH           = len(demands_used)
    T_idx        = list(range(1, TH + 1))
    mlabels      = [f"{t}월" for t in T_idx]
    all_labels   = ["초기"] + mlabels

    prod_pw     = (1 / std_time) * work_hrs * work_days
    reg_cost_pw = reg_wage * work_hrs * work_days

    def cost_breakdown(r):
        return {
            "정규임금": sum(reg_cost_pw * r["W"][t] for t in T_idx),
            "초과임금": sum(ot_wage     * r["O"][t] for t in T_idx),
            "고용비용": sum(hire_cost   * r["H"][t] for t in T_idx),
            "해고비용": sum(fire_cost   * r["L"][t] for t in T_idx),
            "재고유지": sum(hold_cost   * r["I"][t] for t in T_idx),
            "부재고":   sum(back_cost   * r["S"][t] for t in T_idx),
            "재료비":   sum(mat_cost    * r["P"][t] for t in T_idx),
            "하청비용": sum(sub_cost    * r["C"][t] for t in T_idx),
        }

    cb = cost_breakdown(res)

    # 상태 배너
    ok = "optimal" in res["status"].lower() or "feasible" in res["status"].lower()
    if ok:
        st.success(f"✅ 최적해 도출 완료 | 모델: {type_mp_used} | 최소 총비용: **{res['cost']:,.0f} 천원**")
    else:
        st.error(f"❌ 솔버 상태: {res['status']}")

    # KPI 카드
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [
        ("총 비용", f"{res['cost']:,.0f} 천원"),
        ("평균 작업자", f"{sum(res['W'][t] for t in T_idx)/TH:.1f} 명"),
        ("총 생산량", f"{sum(res['P'][t] for t in T_idx):,.0f} 개"),
        ("최종 재고", f"{res['I'][TH]:,.0f} 개"),
        ("부족재고 발생", f"{'있음 ⚠️' if any(res['S'][t]>0.01 for t in T_idx) else '없음 ✅'}"),
    ]
    for col, (label, val) in zip([k1,k2,k3,k4,k5], kpis):
        col.markdown(f"""
        <div class="kpi-box">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── 탭 ──
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 결과 요약",
        "📊 생산 & 재고",
        "👷 인력 계획",
        "💰 비용 분석",
        "🔄 LP vs IP 비교",
        "⚠️ 실현가능성 점검",
    ])

    # ── TAB 1: 결과 요약 ──
    with tab1:
        st.subheader("📋 월별 계획 요약 테이블")
        df = pd.DataFrame({
            "월":          mlabels,
            "수요(개)":    demands_used,
            "작업자(명)":  [round(res["W"][t], 1) for t in T_idx],
            "고용(명)":    [round(res["H"][t], 1) for t in T_idx],
            "해고(명)":    [round(res["L"][t], 1) for t in T_idx],
            "생산량(개)":  [round(res["P"][t], 1) for t in T_idx],
            "재고(개)":    [round(res["I"][t], 1) for t in T_idx],
            "부족재고(개)":[round(res["S"][t], 1) for t in T_idx],
            "하청(개)":    [round(res["C"][t], 1) for t in T_idx],
            "초과시간(hr)":[round(res["O"][t], 1) for t in T_idx],
        })

        def highlight(row):
            s = [""] * len(row)
            if row["부족재고(개)"] > 0:   s[7] = "background-color:#ffe0e0"
            if row["초과시간(hr)"] > 0:   s[9] = "background-color:#fff3cd"
            if row["하청(개)"] > 0:        s[8] = "background-color:#e0f0ff"
            return s

        st.dataframe(df.style.apply(highlight, axis=1), use_container_width=True)
        st.caption("🔴 부족재고  🟡 초과근무  🔵 하청 발생 월")

        csv = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ 결과 CSV 다운로드", csv, "app_result.csv", "text/csv")

    # ── TAB 2: 생산 & 재고 ──
    with tab2:
        st.subheader("수요 vs 생산량")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=mlabels, y=demands_used, name="수요",
                             marker_color="#ef553b", opacity=0.75))
        fig.add_trace(go.Bar(x=mlabels, y=[res["P"][t] for t in T_idx],
                             name="자체생산", marker_color="#636efa", opacity=0.85))
        fig.add_trace(go.Bar(x=mlabels, y=[res["C"][t] for t in T_idx],
                             name="하청생산", marker_color="#00cc96", opacity=0.85))
        fig.update_layout(barmode="group", xaxis_title="월", yaxis_title="수량(개)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("재고 & 부족재고 추이")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=all_labels, y=res["I"], mode="lines+markers",
            name="재고", line=dict(color="#636efa", width=2),
            fill="tozeroy", fillcolor="rgba(99,110,250,0.15)"))
        fig2.add_trace(go.Scatter(
            x=all_labels, y=res["S"], mode="lines+markers",
            name="부족재고", line=dict(color="#ef553b", width=2, dash="dash")))
        fig2.add_hline(y=i_final, line_dash="dot", line_color="green",
                       annotation_text=f"목표재고 {i_final}개")
        fig2.update_layout(xaxis_title="시점", yaxis_title="수량(개)")
        st.plotly_chart(fig2, use_container_width=True)

    # ── TAB 3: 인력 계획 ──
    with tab3:
        st.subheader("월별 인력 현황")
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(x=mlabels, y=[res["W"][t] for t in T_idx],
                              name="총 작업자", marker_color="#ab63fa"))
        fig3.add_trace(go.Scatter(x=mlabels, y=[res["H"][t] for t in T_idx],
                                  mode="lines+markers", name="신규고용",
                                  line=dict(color="#00cc96", width=2)))
        fig3.add_trace(go.Scatter(x=mlabels, y=[res["L"][t] for t in T_idx],
                                  mode="lines+markers", name="해고",
                                  line=dict(color="#ef553b", width=2, dash="dash")))
        fig3.update_layout(xaxis_title="월", yaxis_title="인원(명)")
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("월별 초과근무 시간")
        fig4 = go.Figure(go.Bar(
            x=mlabels, y=[res["O"][t] for t in T_idx],
            marker_color="#ffa15a", name="총 초과시간"))
        fig4.add_trace(go.Scatter(
            x=mlabels,
            y=[max_ot * res["W"][t] for t in T_idx],
            mode="lines", name="초과시간 한도",
            line=dict(color="red", dash="dot", width=2)))
        fig4.update_layout(xaxis_title="월", yaxis_title="시간(hr)")
        st.plotly_chart(fig4, use_container_width=True)

    # ── TAB 4: 비용 분석 ──
    with tab4:
        st.subheader("비용 구성 분석")
        c_labels = list(cb.keys())
        c_values = list(cb.values())
        colors   = ["#636efa","#ffa15a","#00cc96","#ef553b",
                    "#ab63fa","#19d3f3","#ff6692","#b6e880"]

        col1, col2 = st.columns(2)
        with col1:
            fig5 = go.Figure(go.Pie(
                labels=c_labels, values=c_values,
                marker_colors=colors, hole=0.4,
                textinfo="label+percent"))
            fig5.update_layout(title="비용 구성 비율")
            st.plotly_chart(fig5, use_container_width=True)

        with col2:
            fig6 = go.Figure(go.Waterfall(
                orientation="v", x=c_labels, y=c_values,
                increasing={"marker": {"color": "#ef553b"}},
                connector={"line": {"color": "gray"}},
            ))
            fig6.update_layout(title="비용 항목별 기여도 (워터폴)", yaxis_title="천원")
            st.plotly_chart(fig6, use_container_width=True)

        st.subheader("월별 비용 추이")
        monthly = [
            reg_cost_pw*res["W"][t] + ot_wage*res["O"][t]
            + hire_cost*res["H"][t] + fire_cost*res["L"][t]
            + hold_cost*res["I"][t] + back_cost*res["S"][t]
            + mat_cost*res["P"][t]  + sub_cost*res["C"][t]
            for t in T_idx
        ]
        fig7 = go.Figure()
        fig7.add_trace(go.Bar(x=mlabels, y=monthly,
                              marker_color="#636efa", name="월별 비용"))
        fig7.add_trace(go.Scatter(x=mlabels, y=monthly,
                                  mode="lines+markers", name="추이",
                                  line=dict(color="#ef553b", width=2)))
        fig7.update_layout(xaxis_title="월", yaxis_title="비용(천원)")
        st.plotly_chart(fig7, use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("총 비용",       f"{res['cost']:,.0f} 천원")
        m2.metric("재료비 비중",   f"{cb['재료비']/res['cost']*100:.1f}%")
        m3.metric("인건비 비중",   f"{(cb['정규임금']+cb['초과임금'])/res['cost']*100:.1f}%")
        m4.metric("재고 관련 비중",f"{(cb['재고유지']+cb['부재고'])/res['cost']*100:.1f}%")

    # ── TAB 5: LP vs IP 비교 ──
    with tab5:
        st.subheader("🔄 LP vs IP 시나리오 비교")

        if "result2" in st.session_state:
            res2     = st.session_state["result2"]
            type2    = st.session_state["type_mp2"]
            cb2      = cost_breakdown(res2)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"### {type_mp_used} 결과")
                st.metric("최소 총비용", f"{res['cost']:,.0f} 천원")
                st.metric("평균 작업자", f"{sum(res['W'][t] for t in T_idx)/TH:.1f} 명")
                st.metric("총 생산량",   f"{sum(res['P'][t] for t in T_idx):,.0f} 개")
            with c2:
                st.markdown(f"### {type2} 결과")
                diff = res2["cost"] - res["cost"]
                st.metric("최소 총비용", f"{res2['cost']:,.0f} 천원",
                          delta=f"{diff:+,.0f} 천원")
                st.metric("평균 작업자", f"{sum(res2['W'][t] for t in T_idx)/TH:.1f} 명")
                st.metric("총 생산량",   f"{sum(res2['P'][t] for t in T_idx):,.0f} 개")

            # 비용 비교 막대
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(
                name=type_mp_used, x=list(cb.keys()), y=list(cb.values()),
                marker_color="#636efa"))
            fig_cmp.add_trace(go.Bar(
                name=type2, x=list(cb2.keys()), y=list(cb2.values()),
                marker_color="#ef553b", opacity=0.8))
            fig_cmp.update_layout(
                barmode="group", title="비용 항목 비교",
                xaxis_title="비용 항목", yaxis_title="천원")
            st.plotly_chart(fig_cmp, use_container_width=True)

            # 작업자 수 비교
            fig_w = go.Figure()
            fig_w.add_trace(go.Scatter(
                x=mlabels, y=[res["W"][t] for t in T_idx],
                mode="lines+markers", name=type_mp_used,
                line=dict(color="#636efa", width=2)))
            fig_w.add_trace(go.Scatter(
                x=mlabels, y=[res2["W"][t] for t in T_idx],
                mode="lines+markers", name=type2,
                line=dict(color="#ef553b", width=2, dash="dash")))
            fig_w.update_layout(
                title="작업자 수 비교", xaxis_title="월", yaxis_title="명")
            st.plotly_chart(fig_w, use_container_width=True)

        else:
            st.info("👈 사이드바에서 **'LP & IP 동시 비교'** 체크 후 최적화 실행을 눌러주세요!")

    # ── TAB 6: 실현가능성 점검 ──
    with tab6:
        st.subheader("⚠️ 계획 실현가능성 점검")

        checks = []

        shortage = [mlabels[i] for i, t in enumerate(T_idx) if res["S"][t] > 0.01]
        if shortage:
            checks.append(("bad",  "부족재고 발생",       f"발생 월: {', '.join(shortage)} — 납기 지연 위험"))
        else:
            checks.append(("ok",   "부족재고 없음",        "전 기간 수요 충족 ✅"))

        ot_near = [mlabels[i] for i, t in enumerate(T_idx)
                   if res["O"][t] > max_ot * res["W"][t] * 0.9 and res["O"][t] > 0.01]
        if ot_near:
            checks.append(("warn", "초과근무 한도 근접",   f"주의 필요 월: {', '.join(ot_near)}"))
        else:
            checks.append(("ok",   "초과근무 정상 범위",   "초과시간 한도 여유 있음 ✅"))

        if res["I"][TH] >= i_final:
            checks.append(("ok",   "최종재고 목표 달성",   f"최종재고: {res['I'][TH]:.0f}개 (목표: {i_final}개) ✅"))
        else:
            checks.append(("bad",  "최종재고 목표 미달",   f"최종재고: {res['I'][TH]:.0f}개 (목표: {i_final}개)"))

        hire_m = [mlabels[i] for i, t in enumerate(T_idx) if res["H"][t] > 0.01]
        fire_m = [mlabels[i] for i, t in enumerate(T_idx) if res["L"][t] > 0.01]
        if hire_m:
            checks.append(("warn", "신규 고용 발생",       f"고용 월: {', '.join(hire_m)}"))
        if fire_m:
            checks.append(("warn", "해고 발생",            f"해고 월: {', '.join(fire_m)}"))

        sub_m = [mlabels[i] for i, t in enumerate(T_idx) if res["C"][t] > 0.01]
        if sub_m:
            checks.append(("warn", "하청 발생",            f"하청 월: {', '.join(sub_m)}"))
        else:
            checks.append(("ok",   "하청 없음",            "자체 생산으로 수요 충족 ✅"))

        css_map = {"ok": "status-ok", "warn": "status-warn", "bad": "status-bad"}
        for level, title, desc in checks:
            icon = "🟢" if level=="ok" else ("🟡" if level=="warn" else "🔴")
            st.markdown(
                f'<div class="{css_map[level]}">'
                f'<strong>{icon} {title}</strong><br>{desc}</div>',
                unsafe_allow_html=True)

        st.markdown("---")
        red = sum(1 for c in checks if c[0]=="bad")
        if red == 0:
            st.success("✅ 종합 판정: 계획이 실현가능하며 안정적입니다.")
        elif red == 1:
            st.warning("⚠️ 종합 판정: 일부 항목을 검토해 주세요.")
        else:
            st.error("❌ 종합 판정: 계획 재수립을 권장합니다.")

else:
    st.info("👈 왼쪽 사이드바에서 파라미터를 설정하고 **🚀 최적화 실행** 버튼을 눌러주세요!")
    st.markdown("""
    ### 📖 앱 사용 방법
    1. **사이드바**에서 수요, 인력, 재고, 생산 파라미터를 설정합니다
    2. **LP / IP** 중 최적화 방법을 선택합니다
    3. **🚀 최적화 실행** 버튼을 클릭합니다
    4. 6개의 탭에서 결과를 확인합니다:
       - 📋 **결과 요약**: 월별 계획 테이블 + CSV 다운로드
       - 📊 **생산 & 재고**: 수요 vs 생산 차트, 재고 추이
       - 👷 **인력 계획**: 고용/해고/초과근무 현황
       - 💰 **비용 분석**: 파이차트, 워터폴 차트, 월별 비용 추이
       - 🔄 **LP vs IP 비교**: 두 모델 결과 나란히 비교
       - ⚠️ **실현가능성 점검**: 신호등 방식 경고 패널
    """)