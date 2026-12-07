import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Foodbank Network - Toy Instance Explorer",
    page_icon="🍱",
    layout="wide"
)

# ---------------------------------------------------------
# Data Loading & Parsing
# ---------------------------------------------------------
@st.cache_data
def load_toy_data(file_path):
    # Read the raw sheet
    raw_df = pd.read_excel(file_path, sheet_name="Toy Example")
    
    # 1. Extract Table 4: Packet Compositions (Rows 2 to 10 in raw sheet)
    packets_df = raw_df.iloc[3:11, 0:5].copy()
    packets_df.columns = ["Tier", "Beneficiary", "Packet", "F1 (Units)", "F2 (Units)"]
    packets_df["F1 (Units)"] = pd.to_numeric(packets_df["F1 (Units)"])
    packets_df["F2 (Units)"] = pd.to_numeric(packets_df["F2 (Units)"])
    packets_df["Total Units"] = packets_df["F1 (Units)"] + packets_df["F2 (Units)"]
    
    # 2. Extract Solution Summary (Rows 14 to 24 in raw sheet)
    summary_df = raw_df.iloc[15:25, 0:2].copy()
    summary_df.columns = ["Item", "Details"]
    
    return packets_df, summary_df

# Structured metrics extracted from the Toy Example text/summary
beneficiaries_data = pd.DataFrame([
    {"Location": "Tier-I School", "Tier": "Tier-I", "Group": "Child", "Population": 200, "Weekly Demand (Packets)": 1400, "Unmet Demand": 0},
    {"Location": "Tier-I Old Age Home", "Tier": "Tier-I", "Group": "Adult", "Population": 50, "Weekly Demand (Packets)": 350, "Unmet Demand": 0},
    {"Location": "Tier-II Slum", "Tier": "Tier-II", "Group": "Child", "Population": 50, "Weekly Demand (Packets)": 350, "Unmet Demand": 0},
    {"Location": "Tier-II Slum", "Tier": "Tier-II", "Group": "Adult", "Population": 100, "Weekly Demand (Packets)": 700, "Unmet Demand": 125},
    {"Location": "Tier-II Shelter", "Tier": "Tier-II", "Group": "Adult", "Population": 50, "Weekly Demand (Packets)": 350, "Unmet Demand": 0},
])
beneficiaries_data["Fulfilled Demand"] = beneficiaries_data["Weekly Demand (Packets)"] - beneficiaries_data["Unmet Demand"]
beneficiaries_data["Fulfillment Rate (%)"] = (beneficiaries_data["Fulfilled Demand"] / beneficiaries_data["Weekly Demand (Packets)"] * 100).round(1)

facilities_data = pd.DataFrame([
    {"Facility": "FB1 (Existing)", "Type": "Tier-I Foodbank", "Procured F1": 391000, "Storage Used": 401000, "Net F1 Outbound": 285050, "Net F2": 0},
    {"Facility": "FB3 (New)", "Type": "Tier-I Foodbank", "Procured F1": 399900, "Storage Used": 400000, "Net F1 Outbound": 200850, "Net F2": 0},
    {"Facility": "FRRA2 (Existing)", "Type": "Tier-II FRRA", "Procured F1": 0, "Storage Used": 488500, "Net F1 Outbound": 483550, "Net F2": 4950},
    {"Facility": "FRRA4 (New)", "Type": "Tier-II FRRA", "Procured F1": 0, "Storage Used": 2350, "Net F1 Outbound": 2350, "Net F2": 0},
])

# ---------------------------------------------------------
# Sidebar Navigation & Filters
# ---------------------------------------------------------
st.sidebar.title("🍱 Network Controls")
st.sidebar.markdown("Explore Section 3.3 Numerical Illustration (*Tanksale et al., 2024*).")

file_path = "Foodbank_Network_Paper_Data.xlsx"
try:
    packets_df, summary_df = load_toy_data(file_path)
except FileNotFoundError:
    st.error(f"Could not find `{file_path}`. Please ensure it is in the same directory as this script.")
    st.stop()

tier_filter = st.sidebar.multiselect(
    "Filter by Tier",
    options=["Tier-I", "Tier-II"],
    default=["Tier-I", "Tier-II"]
)

beneficiary_filter = st.sidebar.multiselect(
    "Filter by Beneficiary Group",
    options=["Child", "Adult"],
    default=["Child", "Adult"]
)

# ---------------------------------------------------------
# Main Dashboard Header & KPIs
# ---------------------------------------------------------
st.title("Integrated Foodbank Network: Toy Instance Explorer")
st.markdown("Interactive breakdown of **Table 4** packet compositions and **Fig. 4** optimal supply chain flows.")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Beneficiaries", f"{beneficiaries_data['Population'].sum():,}", "Across 4 locations")
kpi2.metric("Weekly Packet Demand", f"{beneficiaries_data['Weekly Demand (Packets)'].sum():,}", "-125 Unmet (Slum Adults)")
kpi3.metric("Donor F1 Supply", "10,000 units", "100% Collected (Donor 1)")
kpi4.metric("Donor F2 Supply", "4,950 units", "50 uncollected of 5,000 (Donor 2)")

st.divider()

# ---------------------------------------------------------
# Tabs for Interactive Exploration
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔄 Supply Chain Flow (Sankey)", 
    "📦 Packet Compositions", 
    "👥 Beneficiary Demand", 
    "📄 Raw Data & Notes"
])

# TAB 1: SANKEY DIAGRAM & FACILITY METRICS
with tab1:
    st.subheader("Optimal Food Flow Network (F1 & F2 Units)")
    st.caption("Visualizing procurement, donations, inter-tier transfers, and final distribution.")
    
    # Sankey Diagram Nodes & Links
    labels = [
        "Donor 1 (F1)", "Donor 2 (F2)", "Procurement (F1)", 
        "FB1 (Existing)", "FB3 (New)", 
        "FRRA2 (Existing)", "FRRA4 (New)", 
        "Tier-I Beneficiaries", "Tier-II Beneficiaries"
    ]
    
    # Flows derived from Toy Instance Solution
    source = [0, 2, 2, 3, 3, 4, 4, 4, 1, 5, 6]
    target = [3, 3, 4, 5, 7, 5, 6, 7, 5, 8, 8]
    values = [
        10000,   # Donor 1 -> FB1
        391000,  # Procurement -> FB1
        399900,  # Procurement -> FB3
        285050,  # FB1 -> FRRA2
        115950,  # FB1 -> Tier-I (remaining F1)
        198500,  # FB3 -> FRRA2
        2350,    # FB3 -> FRRA4
        199050,  # FB3 -> Tier-I (remaining F1)
        4950,    # Donor 2 -> FRRA2
        488500,  # FRRA2 -> Tier-II (483,550 F1 + 4,950 F2)
        2350     # FRRA4 -> Tier-II
    ]
    
    fig_sankey = go.Figure(data=[go.Sankey(
        node=dict(
            pad=20,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=labels,
            color=["#2b5c8f", "#388e3c", "#5c6bc0", "#ffa726", "#ffb74d", "#26a69a", "#4db6ac", "#ef5350", "#ec407a"]
        ),
        link=dict(
            source=source,
            target=target,
            value=values,
            color="rgba(180, 180, 180, 0.4)"
        )
    )])
    fig_sankey.update_layout(height=450, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_sankey, use_container_width=True)
    
    st.subheader("Facility Operations Summary")
    st.dataframe(facilities_data, use_container_width=True, hide_index=True)

# TAB 2: PACKET COMPOSITIONS (TABLE 4)
with tab2:
    st.subheader("Packet Nutritional & Food Group Mix (Table 4)")
    
    filtered_packets = packets_df[
        (packets_df["Tier"].isin(tier_filter)) & 
        (packets_df["Beneficiary"].isin(beneficiary_filter))
    ].copy()
    
    filtered_packets["Label"] = (
        filtered_packets["Tier"] + " | " + 
        filtered_packets["Beneficiary"] + " (" + 
        filtered_packets["Packet"] + ")"
    )
    
    col_chart, col_table = st.columns([3, 2])
    
    with col_chart:
        fig_pkt = px.bar(
            filtered_packets,
            x="Label",
            y=["F1 (Units)", "F2 (Units)"],
            title="Units of Food Type F1 vs. F2 per Packet",
            labels={"value": "Units per Packet", "Label": "Packet Configuration", "variable": "Food Type"},
            color_discrete_map={"F1 (Units)": "#1f77b4", "F2 (Units)": "#ff7f0e"},
            barmode="stack"
        )
        fig_pkt.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig_pkt, use_container_width=True)
        
    with col_table:
        st.markdown("**Filtered Packet Specifications**")
        st.dataframe(
            filtered_packets[["Tier", "Beneficiary", "Packet", "F1 (Units)", "F2 (Units)", "Total Units"]],
            use_container_width=True,
            hide_index=True
        )

# TAB 3: BENEFICIARY DEMAND & UNMET SHORTAGES
with tab3:
    st.subheader("Weekly Demand vs. Fulfillment by Location")
    
    filtered_ben = beneficiaries_data[
        (beneficiaries_data["Tier"].isin(tier_filter)) & 
        (beneficiaries_data["Group"].isin(beneficiary_filter))
    ]
    
    col_b1, col_b2 = st.columns(2)
    
    with col_b1:
        fig_dem = px.bar(
            filtered_ben,
            x="Location",
            y=["Fulfilled Demand", "Unmet Demand"],
            color="Group",
            barmode="group",
            title="Weekly Packet Demand & Shortages",
            labels={"value": "Packets / Week"}
        )
        st.plotly_chart(fig_dem, use_container_width=True)
        
    with col_b2:
        st.markdown("**Location-Level Breakdown**")
        st.dataframe(
            filtered_ben[["Location", "Tier", "Group", "Population", "Weekly Demand (Packets)", "Unmet Demand", "Fulfillment Rate (%)"]],
            use_container_width=True,
            hide_index=True
        )
        st.info("💡 **Key Takeaway:** All Tier-I and Tier-II Child/Shelter demands are 100% met. Only **Tier-II Slum Adults** experience a shortage of **125 packets/week** (82.1% fulfillment).")

# TAB 4: RAW DATA & TEXT DESCRIPTIONS
with tab4:
    st.subheader("Original Toy Instance Solution Notes")
    st.table(summary_df)
    
    st.subheader("Complete Table 4 Dataset")
    st.dataframe(packets_df, use_container_width=True, hide_index=True)
    
