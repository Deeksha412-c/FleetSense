\# Release notes: v1.0.0 (D-1.7)



\## Delivered

Ingestion of 12 months, validation with quarantine, warehouse models, metrics, exploratory analysis,

Streamlit dashboard (<URL>), findings report, change request CR-1.



\## Change request CR-1

<paste the impact estimate from my previous message, with effort filled in>



\## Performance (NFR-05)

12 months load and validate in 16 s on a laptop (downloads excluded).

Dashboard query time: <measure it; must be under 2 s>.



\## Data quality

See `docs/data-quality-report.md`.



\## Known issues

\- Utilisation is a proxy (no fleet-size data in the TLC files).

\- "Surcharges" in CR-1 include all non-fare fees except tips; Finance should confirm the definition.

\- Dashboard uses aggregate data only; trip-level drill-down is not available.

