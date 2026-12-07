from datetime import timedelta
from pathlib import Path

import duckdb
import streamlit as st

DATA = Path(__file__).parent / "data"
H = (DATA / "hourly_demand.parquet").as_posix()
Z = (DATA / "dim_zones.parquet").as_posix()

st.set_page_config(page_title="FleetSense Operations", layout="wide")


@st.cache_resource
def get_con():
    return duckdb.connect()


def q(sql, params=None):
    return get_con().execute(sql, params or []).df()


zones = q(f"SELECT zone_id, borough, zone FROM read_parquet('{Z}') ORDER BY borough, zone")
zones["label"] = zones["zone"] + " (" + zones["borough"] + ")"
bounds = q(f"SELECT min(pickup_hour)::DATE AS lo, max(pickup_hour)::DATE AS hi FROM read_parquet('{H}')")
lo, hi = bounds.loc[0, "lo"], bounds.loc[0, "hi"]

st.title("FleetSense: MetroCab operations dashboard")
st.caption(
    "NYC yellow-taxi trips, 2025. Revenue = total amount minus tips (fare + tolls + surcharges). "
    "Base fare = metered fare only."
)

with st.sidebar:
    st.header("Filters")
    picked_dates = st.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)
    picked_zones = st.multiselect("Zones (empty = all)", zones["label"].tolist())

if len(picked_dates) != 2:
    st.info("Select a start and end date.")
    st.stop()
start, end = picked_dates
ids = zones.loc[zones["label"].isin(picked_zones), "zone_id"].tolist() or zones["zone_id"].tolist()
P = [start, end + timedelta(days=1), ids]
WHERE = "WHERE pickup_hour >= ? AND pickup_hour < ? AND zone_id IN (SELECT unnest(?))"

kpi = q(
    f"SELECT sum(trips) AS trips, sum(revenue_incl_extras) AS rev, "
    f"sum(revenue_base) / sum(trips) AS avg_fare FROM read_parquet('{H}') {WHERE}", P,
).iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Trips", f"{int(kpi['trips'] or 0):,}")
c2.metric("Revenue (excl. tips)", f"${(kpi['rev'] or 0):,.0f}")
c3.metric("Average base fare", f"${(kpi['avg_fare'] or 0):,.2f}")

st.subheader("Hourly demand profile")
hourly = q(
    f"SELECT hour(pickup_hour) AS hour, "
    f"sum(trips) / count(DISTINCT CAST(pickup_hour AS DATE)) AS trips_per_day "
    f"FROM read_parquet('{H}') {WHERE} GROUP BY 1 ORDER BY 1", P,
)
st.bar_chart(hourly, x="hour", y="trips_per_day")

st.subheader("Zones ranked by trips")
ranked = q(
    f"SELECT z.zone, z.borough, sum(h.trips) AS trips, "
    f"round(sum(h.revenue_incl_extras), 0) AS revenue, "
    f"round(sum(h.revenue_base) / sum(h.trips), 2) AS avg_fare "
    f"FROM read_parquet('{H}') h JOIN read_parquet('{Z}') z ON h.zone_id = z.zone_id "
    f"{WHERE.replace('pickup_hour', 'h.pickup_hour').replace('zone_id IN', 'h.zone_id IN')} "
    f"GROUP BY 1, 2 ORDER BY trips DESC", P,
)
st.dataframe(ranked, use_container_width=True, hide_index=True)

st.subheader("CR-1: revenue with and without tolls and surcharges")
cr1 = q(
    f"SELECT z.zone, z.borough, "
    f"round(sum(h.revenue_base), 0) AS revenue_base_only, "
    f"round(sum(h.revenue_incl_extras), 0) AS revenue_with_tolls_surcharges, "
    f"round(sum(h.extras_diff), 0) AS difference "
    f"FROM read_parquet('{H}') h JOIN read_parquet('{Z}') z ON h.zone_id = z.zone_id "
    f"{WHERE.replace('pickup_hour', 'h.pickup_hour').replace('zone_id IN', 'h.zone_id IN')} "
    f"GROUP BY 1, 2 ORDER BY difference DESC", P,
)
st.dataframe(cr1, use_container_width=True, hide_index=True)
st.bar_chart(cr1.head(15), x="zone", y="difference")