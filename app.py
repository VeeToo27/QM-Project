import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

st.set_page_config(
    page_title="LP, IP & Game Theory Lab — Foodbank Network",
    page_icon="🎓",
    layout="wide",
)

# ---------------------------------------------------------
# Data Loading (with graceful fallback if file is missing)
# ---------------------------------------------------------
@st.cache_data
def load_workbook_data(path="Foodbank_Network_Paper_Data.xlsx"):
    xls = pd.ExcelFile(path)
    packets = pd.read_excel(xls, sheet_name="Toy Example").iloc[3:11, 0:5].copy()
    packets.columns = ["Tier", "Beneficiary", "Packet", "F1", "F2"]
    packets["F1"] = pd.to_numeric(packets["F1"], errors="coerce").fillna(0)
    packets["F2"] = pd.to_numeric(packets["F2"], errors="coerce").fillna(0)

    params = pd.read_excel(xls, sheet_name="Model Parameters")
    equity_df = pd.read_excel(xls, sheet_name="Equity Variants").iloc[12:23, 0:7].copy()
    equity_df.columns = ["Metric", "E1", "E2", "E3", "E4", "E5", "No equity"]
    equity_df = equity_df.dropna(how="all")

    integration_df = pd.read_excel(xls, sheet_name="Integration & Budget").iloc[2:8, 0:8].copy()
    integration_df.columns = [
        "Beneficiary type", "Priority", "Base case",
        "(1.2x, 0.8x)", "(1.4x, 0.6x)", "(1.6x, 0.4x)", "(1.8x, 0.2x)", "(2x, 0x)"
    ]
    return packets, params, equity_df, integration_df

try:
    packets_df, params_df, equity_df, integration_df = load_workbook_data()
    data_loaded = True
except Exception as e:
    data_loaded = False
    st.warning(f"Workbook not found ({e}). Using built-in parameters from the paper.")
    packets_df = pd.DataFrame({
        "Tier": ["Tier-I", "Tier-I", "Tier-II", "Tier-II", "Tier-II", "Tier-II", "Tier-II", "Tier-II"],
        "Beneficiary": ["Child", "Adult", "Child", "Adult", "Child", "Adult", "Child", "Adult"],
        "Packet": ["PKT 1", "PKT 1", "PKT 1", "PKT 1", "PKT 2", "PKT 2", "PKT 2", "PKT 2"],
        "F1": [150, 300, 350, 400, 150, 250, 0, 0],
        "F2": [0, 0, 0, 0, 150, 250, 450, 500],
    })
    equity_df = pd.DataFrame()
    integration_df = pd.DataFrame()

st.title("🎓 OR & Game Theory Lab: LP vs. IP vs. Strategic Games")
st.markdown(
    "An interactive learning playground built on **Tanksale, Dalal & Dubey (2024)** (*Integrated foodbank network design*). "
    "Adjust sliders and choices to see **why LP and IP differ**, **how integrality constraints bite**, and **how game-theoretic incentives shape outcomes**."
)

lab_tab1, lab_tab2, lab_tab3 = st.tabs([
    "1️⃣ LP vs. IP: Continuous vs. Discrete Decisions",
    "2️⃣ IP Facility & Fleet Sizing (Fixed Costs)",
    "3️⃣ Game Theory: Integration vs. Disintegration & Equity",
])

# =========================================================
# TAB 1: LP vs IP (Packet Allocation & Fractionality)
# =========================================================
with lab_tab1:
    st.header("Linear Programming (LP) vs. Integer Programming (IP)")
    st.markdown(
        "**Learning concept:** **LP** allows *fractional* decisions (e.g., `12.7` packets or `0.4` of a truck), which often overestimates performance. "
        "**IP** enforces *whole numbers* (`12` packets), which can leave slack resources or change which packet mix wins when values/weights change."
    )

    c1, c2, c3 = st.columns(3)
    f1_supply = c1.slider("Available Food F1 (units)", 1000, 20000, 10000, step=500)
    f2_supply = c2.slider("Available Food F2 (units)", 500, 10000, 4950, step=250)
    priority_weight_a = c3.slider("Priority Weight — Child PKT 2 (150 F1 + 150 F2)", 1.0, 30.0, 14.0, step=0.5)

    # Two competing packet choices from Table 4 (Tier-II):
    # Option A: Child PKT 2 -> 150 F1 + 150 F2 (demand cap = 350)
    # Option B: Adult PKT 2 -> 250 F1 + 250 F2 (demand cap = 700)
    # Option C: Adult PKT 1 -> 400 F1 + 0 F2 (demand cap = 350)
    val_a = priority_weight_a
    val_b = st.slider("Priority Weight — Adult PKT 2 (250 F1 + 250 F2)", 1.0, 30.0, 12.0, step=0.5)
    val_c = st.slider("Priority Weight — Adult PKT 1 (400 F1 + 0 F2)", 1.0, 20.0, 8.0, step=0.5)

    cap_a, cap_b, cap_c = 350.0, 700.0, 350.0
    c_vec = np.array([val_a, val_b, val_c], dtype=float)

    # Constraints:
    # F1: 150*x_a + 250*x_b + 400*x_c <= f1_supply
    # F2: 150*x_a + 250*x_b +   0*x_c <= f2_supply
    A_ub = np.array([
        [150.0, 250.0, 400.0],
        [150.0, 250.0,   0.0],
    ])
    b_ub = np.array([float(f1_supply), float(f2_supply)])
    ub_bounds = [cap_a, cap_b, cap_c]

    # Solve LP (maximize c^T x => minimize -c^T x)
    lp_res = linprog(-c_vec, A_ub=A_ub, b_ub=b_ub, bounds=[(0, u) for u in ub_bounds], method="highs")
    lp_x = lp_res.x if lp_res.success else np.zeros(3)
    lp_obj = -lp_res.fun if lp_res.success else 0.0

    # Solve IP
    ip_res = milp(
        c=-c_vec,
        integrality=[1, 1, 1],
        bounds=Bounds(lb=[0, 0, 0], ub=ub_bounds),
        constraints=LinearConstraint(A_ub, -np.inf, b_ub),
    )
    ip_x = np.round(ip_res.x) if ip_res.success else np.zeros(3)
    ip_obj = float(np.dot(c_vec, ip_x))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("LP Objective Score", f"{lp_obj:,.1f}", "Fractional packets allowed")
    m2.metric("IP Objective Score", f"{ip_obj:,.1f}", f"Gap: {lp_obj - ip_obj:,.1f}")
    m3.metric("LP Unused F1", f"{f1_supply - np.dot(A_ub[0], lp_x):,.0f}", "Units")
    m4.metric("IP Unused F1", f"{f1_supply - np.dot(A_ub[0], ip_x):,.0f}", "Units (discrete lock-in)")

    comp_df = pd.DataFrame({
        "Packet Option": ["Child PKT 2 (150 F1, 150 F2)", "Adult PKT 2 (250 F1, 250 F2)", "Adult PKT 1 (400 F1, 0 F2)"],
        "LP Solution (Continuous)": np.round(lp_x, 2),
        "IP Solution (Integer)": ip_x.astype(int),
        "LP − IP Diff": np.round(lp_x - ip_x, 2),
    })

    col_t, col_g = st.columns([1, 1.2])
    with col_t:
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.info(
            "**Why does this happen?** In LP, the solver can slice packets or mix fractions right up to the exact binding constraint. "
            "In IP, rounding a fractional LP solution is often **suboptimal or even infeasible**—requiring a true branch-and-bound / MILP solve."
        )
    with col_g:
        melted = comp_df.melt(
            id_vars="Packet Option",
            value_vars=["LP Solution (Continuous)", "IP Solution (Integer)"],
            var_name="Model Type",
            value_name="Packets Allocated",
        )
        fig = px.bar(melted, x="Packet Option", y="Packets Allocated", color="Model Type", barmode="group", title="LP vs. IP Packet Allocation")
        st.plotly_chart(fig, use_container_width=True)

# =========================================================
# TAB 2: IP Fixed-Cost Facility & Transport Sizing (Table 11)
# =========================================================
with lab_tab2:
    st.header("Integer Programming: Fixed Setup & Capacity Steps (Table 11)")
    st.markdown(
        "**Learning concept:** In facility and fleet design, costs have **fixed step jumps** (opening a facility = ₹10,000; "
        "Small storage = 2,000 kg for ₹15,000; Large storage = 6,000 kg for ₹40,000; Car = 200 kg for ₹5,250; Truck = 700 kg for ₹14,000). "
        "Notice **economies of scale** per kg when stepping up!"
    )

    col_s1, col_s2 = st.columns(2)
    req_storage = col_s1.slider("Required Additional Storage (kg)", 0, 18000, 6500, step=500)
    req_transport = col_s2.slider("Required Additional Transport Capacity (kg)", 0, 4000, 1600, step=100)

    # Decision variables in IP:
    # y_open in {0, 1} (open new foodbank/FRRA = 10,000 INR)
    # n_small in Z+ (small storage = 2000 kg, 15,000 INR)
    # n_large in Z+ (large storage = 6000 kg, 40,000 INR)
    # n_car in Z+ (car = 200 kg, 5,250 INR)
    # n_truck in Z+ (truck = 700 kg, 14,000 INR)
    costs = np.array([10000.0, 15000.0, 40000.0, 5250.0, 14000.0])
    A_cap = np.array([
        [0.0, 2000.0, 6000.0,   0.0,   0.0], # Storage >= req_storage
        [0.0,    0.0,    0.0, 200.0, 700.0], # Transport >= req_transport
    ])
    # Convert >= to <= by negating
    res_fac = milp(
        c=costs,
        integrality=[1, 1, 1, 1, 1],
        bounds=Bounds(lb=[0, 0, 0, 0, 0], ub=[1, 20, 10, 50, 20]),
        constraints=LinearConstraint(-A_cap, -np.inf, [-float(req_storage), -float(req_transport)]),
    )

    # LP relaxation (allowing fractional units)
    res_fac_lp = linprog(
        c=costs,
        A_ub=-A_cap,
        b_ub=[-float(req_storage), -float(req_transport)],
        bounds=[(0, 1), (0, 20), (0, 10), (0, 50), (0, 20)],
        method="highs",
    )

    if res_fac.success:
        sol = np.round(res_fac.x).astype(int)
        ip_cost = float(np.dot(costs, sol))
        lp_cost = float(-res_fac_lp.fun) if res_fac_lp.success else 0.0

        k1, k2, k3 = st.columns(3)
        k1.metric("Optimal IP Cost (INR)", f"₹{ip_cost:,.0f}")
        k2.metric("LP Relaxation Cost (INR)", f"₹{lp_cost:,.0f}", f"Integrality gap: ₹{ip_cost - lp_cost:,.0f}")
        k3.metric("Storage / Transport Provided", f"{2000*sol[1]+6000*sol[2]:,} kg / {200*sol[3]+700*sol[4]:,} kg")

        plan_df = pd.DataFrame({
            "Decision Variable": [
                "Open New Facility (y_open)",
                "Small Storage Units (2,000 kg)",
                "Large Storage Units (6,000 kg)",
                "Cars (200 kg)",
                "Trucks (700 kg)",
            ],
            "IP Optimal Units": sol,
            "Unit Cost (INR)": costs.astype(int),
            "Subtotal Cost (INR)": (sol * costs).astype(int),
        })
        st.dataframe(plan_df, use_container_width=True, hide_index=True)

# =========================================================
# TAB 3: Game Theory (Coordination vs Defection & Equity)
# =========================================================
with lab_tab3:
    st.header("Game Theory: Cooperation (Integration) vs. Fragmentation & Equity")
    st.markdown(
        "**Learning concept:** Multi-tier foodbanks and FRRAs face **strategic / incentive trade-offs**:\n"
        "1. **Prisoner's Dilemma / Coordination Game:** Acting independently (*Disintegrated*) looks locally cheap on paper, "
        "but causes severe shortages (e.g., 72–100% shortage in Tier-II in Table 17) compared to an *Integrated* network.\n"
        "2. **Bargaining / Minimax Equity Game (Table 20–21):** When demand spikes (2× demand), optimizing pure efficiency (`No equity`) "
        "can starve lower-priority groups, whereas minimax fairness rules (`E1`–`E5`) cap the worst-off group's relative deprivation."
    )

    st.subheader("A. 2-Player Coordination Payoff Matrix (Integrated vs. Disintegrated)")
    c_coop, c_defect = st.columns(2)
    coop_payoff = c_coop.slider("Payoff when Both Coordinate (Integrated Network, % Demand Met)", 50, 100, 95)
    defect_shortage = c_defect.slider("Tier-II Shortage % under Disintegration (Table 17 Base = 72.5%)", 10, 100, 72)

    # Simple game matrix illustration:
    # Players: Tier-I Foodbanks & Tier-II FRRAs
    # Strategies: [Integrate (Cooperate), Operate Independently (Defect)]
    payoff_matrix = pd.DataFrame(
        {
            "Partner: Integrate": [
                f"({coop_payoff}% met, {coop_payoff}% met)  [Nash / Pareto Best]",
                f"({max(10, coop_payoff-15)}% met, {100-defect_shortage}% met)",
            ],
            "Partner: Disintegrate": [
                f"({100-defect_shortage}% met, {max(10, coop_payoff-15)}% met)",
                f"({100-defect_shortage}% met, {100-defect_shortage}% met)  [Fragmented Trap]",
            ],
        },
        index=["Self: Integrate", "Self: Disintegrate"],
    )
    st.table(payoff_matrix)

    if data_loaded and not integration_df.empty:
        with st.expander("View Paper Table 17: Disintegrated System % Shortage Across Scenarios"):
            st.dataframe(integration_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("B. Equity vs. Efficiency Trade-off Simulator (2× Demand)")
    equity_mode = st.selectbox(
        "Choose Equity / Allocation Rule",
        [
            "Pure Efficiency (No Equity Penalty)",
            "Priority-Weighted Minimax (E5-style)",
            "Strict Equal Shortage Ratio Across Groups",
        ],
    )
    total_supply_packets = st.slider("Total Available Packets to Distribute", 500, 5000, 2500, step=100)

    # 4 beneficiary groups with 2x demand and paper priority weights (1.0, 0.95, 0.90, 0.85)
    groups = ["Tier-II Child (w=1.00)", "Tier-II Adult (w=0.95)", "Tier-I Child (w=0.90)", "Tier-I Adult (w=0.85)"]
    demands = np.array([700.0, 2100.0, 2800.0, 700.0]) # illustrative 2x demand
    weights = np.array([1.00, 0.95, 0.90, 0.85])

    alloc = np.zeros(4)
    if equity_mode == "Pure Efficiency (No Equity Penalty)":
        # Greedy by priority weight
        rem = float(total_supply_packets)
        for idx in np.argsort(-weights):
            take = min(demands[idx], rem)
            alloc[idx] = take
            rem -= take
    elif equity_mode == "Priority-Weighted Minimax (E5-style)":
        # Equalize weighted shortage fraction: (1 - x_i/d_i) / w_i roughly balanced
        # Simple water-filling proportional to w_i * d_i
        target_share = min(1.0, total_supply_packets / np.sum(demands * weights))
        alloc = np.minimum(demands, demands * weights * target_share)
        # Redistribute any leftover if capped
        rem = total_supply_packets - np.sum(alloc)
        if rem > 0:
            for idx in np.argsort(-weights):
                add = min(demands[idx] - alloc[idx], rem)
                alloc[idx] += add
                rem -= add
    else:
        # Equal % fulfillment across all groups
        ratio = min(1.0, total_supply_packets / np.sum(demands))
        alloc = demands * ratio

    shortage_pct = ((demands - alloc) / demands * 100).round(1)
    sim_df = pd.DataFrame({
        "Beneficiary Group": groups,
        "2x Demand (Packets)": demands.astype(int),
        "Allocated Packets": np.round(alloc, 1),
        "Shortage (%)": shortage_pct,
    })

    c_eq1, c_eq2 = st.columns([1.1, 1])
    with c_eq1:
        st.dataframe(sim_df, use_container_width=True, hide_index=True)
    with c_eq2:
        fig_eq = px.bar(
            sim_df,
            x="Beneficiary Group",
            y="Shortage (%)",
            title=f"Shortage % by Group — {equity_mode}",
            color="Beneficiary Group",
        )
        fig_eq.update_layout(showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig_eq, use_container_width=True)

    if data_loaded and not equity_df.empty:
        with st.expander("View Paper Table 21: Actual Shortages Across Equity Variants E1–E5"):
            st.dataframe(equity_df, use_container_width=True, hide_index=True)
        
