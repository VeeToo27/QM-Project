import streamlit as st
import pulp
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Integrated Foodbank Network Optimizer",
    page_icon="🍲",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 12px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# OPTIMIZATION ENGINE (MIP MODEL)
# ==========================================
def solve_foodbank_network(
    integrated: bool,
    demand_mult: float,
    donation_mult: float,
    use_budget_cap: bool,
    budget_cap: float,
    equity_mode: str,
):
    """
    Solves the 2-Tier Integrated Foodbank Network Design MIP Model
    based on Tanksale, Dalal, & Dubey (2024) - Section 3.3 Toy Instance.
    """
    prob = pulp.LpProblem("Integrated_Foodbank_Network", pulp.LpMinimize)

    # --- 1. SETS ---
    foodbanks_t1 = ["FB1 (Existing)", "FB3 (New)"]
    frras_t2 = ["FRRA2 (Existing)", "FRRA4 (New)"]
    all_hubs = foodbanks_t1 + frras_t2
    foods = ["F1_Dry", "F2_Cooked"]

    # (Node Name, Tier, Beneficiary Type, Weekly Demand, Priority Weight)
    beneficiaries = [
        ("School", "Tier-I", "Child", int(1400 * demand_mult), 0.90),
        ("Old Age Home", "Tier-I", "Adult", int(350 * demand_mult), 0.85),
        ("Slum", "Tier-II", "Child", int(350 * demand_mult), 1.00),
        ("Slum", "Tier-II", "Adult", int(700 * demand_mult), 0.95),
        ("Shelter", "Tier-II", "Adult", int(350 * demand_mult), 0.95),
    ]

    # Packet Recipes (grams per packet) from Table 4 of the paper
    recipes = {
        ("Tier-I", "Child", "PKT1 (Dry)"): {"F1_Dry": 150, "F2_Cooked": 0},
        ("Tier-I", "Adult", "PKT1 (Dry)"): {"F1_Dry": 300, "F2_Cooked": 0},
        ("Tier-II", "Child", "PKT1 (Dry)"): {"F1_Dry": 350, "F2_Cooked": 0},
        ("Tier-II", "Child", "PKT2 (Mixed)"): {"F1_Dry": 150, "F2_Cooked": 150},
        ("Tier-II", "Child", "PKT3 (Cooked)"): {"F1_Dry": 0, "F2_Cooked": 450},
        ("Tier-II", "Adult", "PKT1 (Dry)"): {"F1_Dry": 400, "F2_Cooked": 0},
        ("Tier-II", "Adult", "PKT2 (Mixed)"): {"F1_Dry": 250, "F2_Cooked": 250},
        ("Tier-II", "Adult", "PKT3 (Cooked)"): {"F1_Dry": 0, "F2_Cooked": 500},
    }

    # --- 2. PARAMETERS ---
    donor_t1_supply = 10000 * donation_mult  # Donor 1: F1_Dry (g/week)
    donor_t2_supply = 5000 * donation_mult   # Donor 2: F2_Cooked (g/week)

    init_storage = {"FB1 (Existing)": 150000, "FB3 (New)": 150000}
    expand_storage = 300000  # +300 kg storage expansion

    fixed_open_cost = {
        "FB1 (Existing)": 0,
        "FB3 (New)": 10000,
        "FRRA2 (Existing)": 0,
        "FRRA4 (New)": 10000,
    }
    storage_expand_cost = 25000
    procurement_cost_per_g = 0.06  # Rs 60/kg
    transport_cost_per_g = 0.002   # Rs 2/kg
    packet_delivery_cost = 1.5     # Rs 1.5/packet

    pen_uncollected = 5.0
    pen_unused = 5.0
    pen_shortage_base = 10000.0

    # --- 3. DECISION VARIABLES ---
    x_open = pulp.LpVariable.dicts("OpenHub", all_hubs, cat="Binary")
    y_expand = pulp.LpVariable.dicts("ExpandStorage", foodbanks_t1, cat="Binary")

    q_d1_fb = pulp.LpVariable.dicts("Donor1_to_FB", foodbanks_t1, lowBound=0)
    q_d2_frra = pulp.LpVariable.dicts("Donor2_to_FRRA", frras_t2, lowBound=0)
    uncollected_d1 = pulp.LpVariable("Uncollected_D1", lowBound=0)
    uncollected_d2 = pulp.LpVariable("Uncollected_D2", lowBound=0)

    procure_f1 = pulp.LpVariable.dicts("Procure_F1", foodbanks_t1, lowBound=0)
    transfer_f1 = pulp.LpVariable.dicts(
        "Transfer_T1_to_T2",
        [(fb, frra) for fb in foodbanks_t1 for frra in frras_t2],
        lowBound=0,
    )

    unused_food = pulp.LpVariable.dicts(
        "UnusedFood",
        [(h, f) for h in all_hubs for f in foods],
        lowBound=0,
    )

    packets_sent = {}
    for b_idx, (node, tier, btype, dem, prio) in enumerate(beneficiaries):
        eligible_hubs = foodbanks_t1 if tier == "Tier-I" else frras_t2
        eligible_pkts = [p for (t, bt, p) in recipes if t == tier and bt == btype]
        for h in eligible_hubs:
            for p in eligible_pkts:
                packets_sent[(h, b_idx, p)] = pulp.LpVariable(
                    f"Pkt_{h}_{b_idx}_{p}",
                    lowBound=0,
                    cat="Integer",
                )

    shortage = pulp.LpVariable.dicts("Shortage", range(len(beneficiaries)), lowBound=0)

    # --- 4. COST COMPONENTS ---
    strategic_cost = (
        pulp.lpSum(fixed_open_cost[h] * x_open[h] for h in all_hubs)
        + pulp.lpSum(storage_expand_cost * y_expand[fb] for fb in foodbanks_t1)
    )

    operational_cost = (
        pulp.lpSum(procurement_cost_per_g * procure_f1[fb] for fb in foodbanks_t1)
        + transport_cost_per_g
        * (
            pulp.lpSum(q_d1_fb[fb] for fb in foodbanks_t1)
            + pulp.lpSum(q_d2_frra[frra] for frra in frras_t2)
            + pulp.lpSum(
                transfer_f1[(fb, frra)] for fb in foodbanks_t1 for frra in frras_t2
            )
        )
        + pulp.lpSum(packet_delivery_cost * var for var in packets_sent.values())
    )

    real_cost = strategic_cost + operational_cost

    waste_penalties = (
        pen_uncollected * (uncollected_d1 + uncollected_d2)
        + pen_unused
        * pulp.lpSum(unused_food[(h, f)] for h in all_hubs for f in foods)
    )

    # --- 5. OBJECTIVE FUNCTION ---
    if equity_mode == "Standard (Priority Penalties)":
        shortage_obj = pulp.lpSum(
            pen_shortage_base * beneficiaries[i][4] * shortage[i]
            for i in range(len(beneficiaries))
        )
        prob += real_cost + waste_penalties + shortage_obj

    elif equity_mode == "E1: Egalitarian Minimax (Raw Shortage)":
        max_raw_shortage = pulp.LpVariable("Max_Raw_Shortage", lowBound=0)
        for i in range(len(beneficiaries)):
            prob += max_raw_shortage >= shortage[i]
        prob += (
            real_cost
            + waste_penalties
            + 500000 * max_raw_shortage
            + 100 * pulp.lpSum(shortage[i] for i in range(len(beneficiaries)))
        )

    elif equity_mode == "E4: Proportional Group Equity":
        max_pct = pulp.LpVariable.dicts(
            "Max_Pct_Shortage", range(len(beneficiaries)), lowBound=0
        )
        for i, (_, _, _, dem, _) in enumerate(beneficiaries):
            if dem > 0:
                prob += max_pct[i] >= shortage[i] / dem
        global_max_pct = pulp.LpVariable("Global_Max_Pct", lowBound=0)
        for i in range(len(beneficiaries)):
            prob += global_max_pct >= max_pct[i]
        prob += (
            real_cost
            + waste_penalties
            + 50000000 * global_max_pct
            + 100000 * pulp.lpSum(max_pct[i] for i in range(len(beneficiaries)))
        )

    elif equity_mode == "E5: Weighted Priority Equity":
        max_pct = pulp.LpVariable.dicts(
            "Max_Pct_Shortage", range(len(beneficiaries)), lowBound=0
        )
        for i, (_, _, _, dem, prio) in enumerate(beneficiaries):
            if dem > 0:
                prob += max_pct[i] >= shortage[i] / dem
        prob += (
            real_cost
            + waste_penalties
            + pulp.lpSum(
                10000000 * beneficiaries[i][4] * max_pct[i]
                for i in range(len(beneficiaries))
            )
        )

    # --- 6. CONSTRAINTS ---
    for fb in foodbanks_t1:
        prob += y_expand[fb] <= x_open[fb]

    prob += pulp.lpSum(q_d1_fb[fb] for fb in foodbanks_t1) + uncollected_d1 == donor_t1_supply
    prob += pulp.lpSum(q_d2_frra[frra] for frra in frras_t2) + uncollected_d2 == donor_t2_supply

    if not integrated:
        for fb in foodbanks_t1:
            for frra in frras_t2:
                prob += transfer_f1[(fb, frra)] == 0

    # Tier-I Storage & Flow Balance
    for fb in foodbanks_t1:
        eff_storage = init_storage[fb] * x_open[fb] + expand_storage * y_expand[fb]
        prob += q_d1_fb[fb] + procure_f1[fb] <= eff_storage

        f1_used_in_pkts = pulp.lpSum(
            recipes[(beneficiaries[b_idx][1], beneficiaries[b_idx][2], p)]["F1_Dry"]
            * packets_sent[(fb, b_idx, p)]
            for (h, b_idx, p) in packets_sent
            if h == fb
        )
        prob += (
            q_d1_fb[fb]
            + procure_f1[fb]
            - pulp.lpSum(transfer_f1[(fb, frra)] for frra in frras_t2)
            == f1_used_in_pkts + unused_food[(fb, "F1_Dry")]
        )
        prob += unused_food[(fb, "F2_Cooked")] == 0

    # Tier-II Handling & Flow Balance
    for frra in frras_t2:
        prob += (
            q_d2_frra[frra]
            + pulp.lpSum(transfer_f1[(fb, frra)] for fb in foodbanks_t1)
            <= 600000 * x_open[frra]
        )

        f1_used_t2 = pulp.lpSum(
            recipes[(beneficiaries[b_idx][1], beneficiaries[b_idx][2], p)]["F1_Dry"]
            * packets_sent[(frra, b_idx, p)]
            for (h, b_idx, p) in packets_sent
            if h == frra
        )
        prob += (
            pulp.lpSum(transfer_f1[(fb, frra)] for fb in foodbanks_t1)
            == f1_used_t2 + unused_food[(frra, "F1_Dry")]
        )

        f2_used_t2 = pulp.lpSum(
            recipes[(beneficiaries[b_idx][1], beneficiaries[b_idx][2], p)]["F2_Cooked"]
            * packets_sent[(frra, b_idx, p)]
            for (h, b_idx, p) in packets_sent
            if h == frra
        )
        prob += q_d2_frra[frra] == f2_used_t2 + unused_food[(frra, "F2_Cooked")]

    # Beneficiary Demand Balance
    for b_idx, (node, tier, btype, dem, prio) in enumerate(beneficiaries):
        total_pkts_received = pulp.lpSum(
            var for (h, idx, p), var in packets_sent.items() if idx == b_idx
        )
        prob += total_pkts_received + shortage[b_idx] == dem

    # Optional Budget Cap
    if use_budget_cap:
        prob += real_cost <= budget_cap

    # --- 7. SOLVE ---
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    # --- 8. EXTRACT RESULTS ---
    status = pulp.LpStatus[prob.status]
    tot_strat = pulp.value(strategic_cost) or 0.0
    tot_oper = pulp.value(operational_cost) or 0.0
    tot_real = tot_strat + tot_oper

    ben_rows = []
    for i, (node, tier, btype, dem, prio) in enumerate(beneficiaries):
        sh = pulp.value(shortage[i]) or 0.0
        met = max(0.0, dem - sh)
        pct_sh = (sh / dem * 100) if dem > 0 else 0.0
        ben_rows.append(
            {
                "Group": f"{tier} - {btype} ({node})",
                "Tier": tier,
                "Type": btype,
                "Priority": prio,
                "Demand (Pkts)": dem,
                "Fulfilled (Pkts)": round(met),
                "Shortage (Pkts)": round(sh),
                "Shortage (%)": round(pct_sh, 1),
            }
        )
    df_ben = pd.DataFrame(ben_rows)

    hub_rows = []
    for h in all_hubs:
        is_open = (pulp.value(x_open[h]) or 0) > 0.5
        exp = (pulp.value(y_expand[h]) or 0) > 0.5 if h in foodbanks_t1 else False
        don_in = (
            (pulp.value(q_d1_fb[h]) or 0) / 1000
            if h in foodbanks_t1
            else (pulp.value(q_d2_frra[h]) or 0) / 1000
        )
        proc_in = (pulp.value(procure_f1[h]) or 0) / 1000 if h in foodbanks_t1 else 0.0
        tr_out = (
            sum(pulp.value(transfer_f1[(h, f2)]) or 0 for f2 in frras_t2) / 1000
            if h in foodbanks_t1
            else 0.0
        )
        tr_in = (
            sum(pulp.value(transfer_f1[(f1, h)]) or 0 for f1 in foodbanks_t1) / 1000
            if h in frras_t2
            else 0.0
        )
        hub_rows.append(
            {
                "Hub": h,
                "Tier": "Tier-I" if h in foodbanks_t1 else "Tier-II",
                "Status": "Open" if is_open else "Closed",
                "Storage Expanded": (
                    "Yes (+300 kg)"
                    if exp
                    else ("No" if h in foodbanks_t1 else "N/A")
                ),
                "Donation In (kg)": round(don_in, 2),
                "Procured (kg)": round(proc_in, 2),
                "Transferred Out (kg)": round(tr_out, 2),
                "Transferred In (kg)": round(tr_in, 2),
            }
        )
    df_hubs = pd.DataFrame(hub_rows)

    pkt_counts = {"PKT1 (Dry)": 0, "PKT2 (Mixed)": 0, "PKT3 (Cooked)": 0}
    for (h, idx, p), var in packets_sent.items():
        pkt_counts[p] += pulp.value(var) or 0

    sankey_links = []
    for fb in foodbanks_t1:
        val_d = (pulp.value(q_d1_fb[fb]) or 0) / 1000
        if val_d > 0.01:
            sankey_links.append(("Donor 1 (Dry)", fb, val_d))
        val_p = (pulp.value(procure_f1[fb]) or 0) / 1000
        if val_p > 0.01:
            sankey_links.append(("Market Procurement", fb, val_p))
        for frra in frras_t2:
            val_t = (pulp.value(transfer_f1[(fb, frra)]) or 0) / 1000
            if val_t > 0.01:
                sankey_links.append((fb, frra, val_t))

    for frra in frras_t2:
        val_d2 = (pulp.value(q_d2_frra[frra]) or 0) / 1000
        if val_d2 > 0.01:
            sankey_links.append(("Donor 2 (Cooked)", frra, val_d2))

    hub_to_node = {}
    for (h, idx, p), var in packets_sent.items():
        qty_pkts = pulp.value(var) or 0
        if qty_pkts > 0:
            node_name = f"{beneficiaries[idx][0]} ({beneficiaries[idx][1]})"
            rec = recipes[(beneficiaries[idx][1], beneficiaries[idx][2], p)]
            weight_kg = qty_pkts * (rec["F1_Dry"] + rec["F2_Cooked"]) / 1000
            hub_to_node[(h, node_name)] = hub_to_node.get((h, node_name), 0) + weight_kg

    for (h, node_name), w_kg in hub_to_node.items():
        if w_kg > 0.01:
            sankey_links.append((h, node_name, w_kg))

    return {
        "status": status,
        "strategic_cost": tot_strat,
        "operational_cost": tot_oper,
        "total_real_cost": tot_real,
        "total_transfer_kg": df_hubs["Transferred Out (kg)"].sum(),
        "open_hubs": int((df_hubs["Status"] == "Open").sum()),
        "df_ben": df_ben,
        "df_hubs": df_hubs,
        "pkt_counts": pkt_counts,
        "sankey_links": sankey_links,
    }


# ==========================================
# SIDEBAR CONTROLS
# ==========================================
st.sidebar.title("🎛️ Scenario Controls")
st.sidebar.caption("Adjust parameters to test experiments from the paper.")

st.sidebar.subheader("1. Network Architecture")
integrated_mode = st.sidebar.toggle(
    "Enable Tier-I → Tier-II Integration",
    value=True,
    help="Turn OFF to simulate Silo Mode (Section 5.6).",
)

st.sidebar.subheader("2. Supply & Demand Shocks")
demand_mult = st.sidebar.slider(
    "Demand Multiplier (Experiment 1)",
    min_value=0.6,
    max_value=2.0,
    value=1.0,
    step=0.2,
    format="%.1fx",
)
donation_mult = st.sidebar.slider(
    "Donation Multiplier (Experiment 2)",
    min_value=0.0,
    max_value=2.0,
    value=1.0,
    step=0.2,
    format="%.1fx",
)

st.sidebar.subheader("3. Financial Constraints")
use_budget = st.sidebar.toggle("Apply Budget Cap (Section 5.7)", value=False)
budget_cap = st.sidebar.slider(
    "Weekly Budget Cap (₹)",
    min_value=10000,
    max_value=150000,
    value=60000,
    step=5000,
    disabled=not use_budget,
)

st.sidebar.subheader("4. Fairness / Equity Objective")
equity_mode = st.sidebar.selectbox(
    "Distribution Rule (Section 5.9)",
    [
        "Standard (Priority Penalties)",
        "E1: Egalitarian Minimax (Raw Shortage)",
        "E4: Proportional Group Equity",
        "E5: Weighted Priority Equity",
    ],
    help="Switch rules when demand > 1.2x to compare fairness trade-offs.",
)

# ==========================================
# RUN MODEL
# ==========================================
res = solve_foodbank_network(
    integrated=integrated_mode,
    demand_mult=demand_mult,
    donation_mult=donation_mult,
    use_budget_cap=use_budget,
    budget_cap=budget_cap,
    equity_mode=equity_mode,
)

# ==========================================
# HEADER & TOP KPIs
# ==========================================
st.title("🍲 Integrated Foodbank Network Design")
st.markdown(
    "Interactive Mixed-Integer Programming (MIP) dashboard based on *Tanksale, Dalal, & Dubey (2024)* — "
    "demonstrating **Efficiency, Effectiveness, and Equity (the 3Es)**."
)

total_demand = int(res["df_ben"]["Demand (Pkts)"].sum())
total_fulfilled = int(res["df_ben"]["Fulfilled (Pkts)"].sum())
total_shortage = int(res["df_ben"]["Shortage (Pkts)"].sum())
fill_rate = (total_fulfilled / total_demand * 100) if total_demand > 0 else 100.0
strat_share = (
    (res["strategic_cost"] / res["total_real_cost"] * 100)
    if res["total_real_cost"] > 0
    else 0.0
)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Weekly Cost", f"₹{res['total_real_cost']:,.0f}")
col2.metric(
    "Demand Fulfilled",
    f"{fill_rate:.1f}%",
    delta=f"-{total_shortage:,} unmet" if total_shortage > 0 else "Zero Hunger",
    delta_color="inverse" if total_shortage > 0 else "normal",
)
col3.metric("Tier-I → Tier-II Transfer", f"{res['total_transfer_kg']:,.1f} kg")
col4.metric("Active Hubs", f"{res['open_hubs']} / 4")
col5.metric(
    "Infrastructure Share",
    f"{strat_share:.1f}%",
    help="Percentage of total spend going to hub opening & storage expansion.",
)

if not integrated_mode:
    st.warning(
        "**Silo Mode Active:** Tier-I foodbanks are blocked from transferring food to Tier-II FRRAs. "
        "Notice how total cost drops, but vulnerable slum & shelter beneficiaries face severe shortages."
    )

# ==========================================
# PRESENTATION TABS
# ==========================================
tab1, tab2, tab3 = st.tabs(
    ["🔄 Live Network Flow", "⚖️ Shortage & Equity Analysis", "📘 Model Blueprint"]
)

# --- TAB 1: SANKEY & HUB DECISIONS ---
with tab1:
    st.subheader("End-to-End Food Flow (in kg / week)")
    if res["sankey_links"]:
        nodes = list(
            dict.fromkeys(
                [s for s, t, v in res["sankey_links"]]
                + [t for s, t, v in res["sankey_links"]]
            )
        )
        node_idx = {name: i for i, name in enumerate(nodes)}

        fig_sankey = go.Figure(
            data=[
                go.Sankey(
                    node=dict(
                        pad=20,
                        thickness=22,
                        line=dict(color="black", width=0.5),
                        label=nodes,
                        color="#2b5c8f",
                    ),
                    link=dict(
                        source=[node_idx[s] for s, t, v in res["sankey_links"]],
                        target=[node_idx[t] for s, t, v in res["sankey_links"]],
                        value=[round(v, 2) for s, t, v in res["sankey_links"]],
                    ),
                )
            ]
        )
        fig_sankey.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_sankey, use_container_width=True)
    else:
        st.info("No food flows under the current budget/constraint settings.")

    st.subheader("Hub Infrastructure & Supply Decisions")
    st.dataframe(res["df_hubs"], use_container_width=True, hide_index=True)

# --- TAB 2: SHORTAGES, EQUITY & PACKET MIX ---
with tab2:
    c_left, c_right = st.columns([3, 2])

    with c_left:
        st.subheader("Fulfillment vs. Shortage by Beneficiary Group")
        df_plot = res["df_ben"].melt(
            id_vars=["Group"],
            value_vars=["Fulfilled (Pkts)", "Shortage (Pkts)"],
            var_name="Status",
            value_name="Packets",
        )
        fig_bar = px.bar(
            df_plot,
            x="Group",
            y="Packets",
            color="Status",
            barmode="stack",
            color_discrete_map={
                "Fulfilled (Pkts)": "#2ecc71",
                "Shortage (Pkts)": "#e74c3c",
            },
            height=380,
        )
        fig_bar.update_layout(xaxis_title="", yaxis_title="Weekly Food Packets")
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        st.subheader("Nutritional Packet Mix")
        df_pkt = pd.DataFrame(
            {
                "Packet Type": list(res["pkt_counts"].keys()),
                "Count": list(res["pkt_counts"].values()),
            }
        )
        if df_pkt["Count"].sum() > 0:
            fig_pie = px.pie(
                df_pkt,
                names="Packet Type",
                values="Count",
                hole=0.45,
                color_discrete_sequence=["#3498db", "#9b59b6", "#f39c12"],
                height=380,
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No packets distributed.")

    st.subheader("Detailed Beneficiary Breakdown")
    st.dataframe(res["df_ben"], use_container_width=True, hide_index=True)

# --- TAB 3: PRESENTATION EXPLAINER ---
with tab3:
    st.subheader("How This Model Works (Simple Presentation Guide)")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 1. The Objective (3Es)")
        st.markdown(
            """
            * **Efficiency:** Minimize fixed hub opening costs, storage expansion, food procurement, and transport.
            * **Effectiveness:** Penalize uncollected donations, wasted food, and unmet demand.
            * **Equity:** Switch to Minimax rules (**E1, E4, E5**) during crises to prevent starving specific groups.
            """
        )

    with c2:
        st.markdown("### 2. The Two-Tier System")
        st.markdown(
            """
            * **Tier-I (Foodbanks):** Receive bulk dry goods (`F1`) weekly, hold warehouse storage, and can buy extra food. Serve schools & old-age homes.
            * **Tier-II (FRRAs):** Receive daily cooked food (`F2`), have **zero storage**, and serve slums & shelters.
            * **The Bridge:** Tier-I transfers surplus dry food down to Tier-II.
            """
        )

    with c3:
        st.markdown("### 3. Live Demo Talking Points")
        st.markdown(
            """
            1. **Prove Integration:** Toggle *Integration OFF* → watch Tier-II shortages spike immediately.
            2. **Show Bottlenecks:** Slide *Demand* to `1.4x` → Tier-I storage maxes out, and priority weights protect Tier-II children first.
            3. **Test Fairness:** At `1.6x` demand, compare *Standard* vs *E1* vs *E4* to show how defining fairness changes who gets fed.
            """
        )
