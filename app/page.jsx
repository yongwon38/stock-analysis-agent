"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { Activity, BarChart3, CheckCircle2, Database, RefreshCw, Server, Table2 } from "lucide-react";

const numberFormat = new Intl.NumberFormat("en-US");

export default function DashboardPage() {
  const [dashboard, setDashboard] = useState(null);
  const [series, setSeries] = useState(null);
  const [assetId, setAssetId] = useState("US_NVDA");
  const [field, setField] = useState("close");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadDashboard() {
    setLoading(true);
    setError("");
    try {
      const response = await fetch("/api/dashboard", { cache: "no-store" });
      if (!response.ok) throw new Error(`Dashboard API failed: ${response.status}`);
      const data = await response.json();
      setDashboard(data);
      if (!data.assets?.some((asset) => asset.asset_id === assetId) && data.assets?.[0]) {
        setAssetId(data.assets[0].asset_id);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function loadSeries(nextAssetId = assetId, nextField = field) {
    try {
      const response = await fetch(`/api/series?assetId=${encodeURIComponent(nextAssetId)}&field=${encodeURIComponent(nextField)}&limit=260`, { cache: "no-store" });
      if (!response.ok) throw new Error(`Series API failed: ${response.status}`);
      setSeries(await response.json());
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    loadDashboard();
  }, []);

  useEffect(() => {
    loadSeries(assetId, field);
  }, [assetId, field]);

  const selectedAsset = useMemo(
    () => dashboard?.assets?.find((asset) => asset.asset_id === assetId),
    [dashboard, assetId]
  );

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">stock-analysis-agent</p>
          <h1>Market Data Pipeline</h1>
        </div>
        <Link className="navLink" href="/performance">모델 성능</Link>
        <button className="iconButton" onClick={() => { loadDashboard(); loadSeries(); }} aria-label="Refresh dashboard">
          <RefreshCw size={18} />
        </button>
      </header>

      {error ? <div className="alert">{error}</div> : null}

      <section className="metrics" aria-label="Pipeline summary">
        <Metric icon={<Database />} label="Raw rows" value={dashboard?.totals?.raw_row_count} loading={loading} />
        <Metric icon={<Server />} label="Assets" value={dashboard?.totals?.asset_count} loading={loading} />
        <Metric icon={<Table2 />} label="Table size" text={dashboard?.tableSize?.raw_table_size} loading={loading} />
        <Metric icon={<CheckCircle2 />} label="Coverage" text={dateRange(dashboard?.totals)} loading={loading} />
      </section>

      <section className="workspace">
        <div className="panel chartPanel">
          <div className="panelHeader">
            <div>
              <h2>{selectedAsset?.ticker || assetId}</h2>
              <p>{selectedAsset?.name || "Select an asset"} · {field}</p>
            </div>
            <div className="controls">
              <select value={assetId} onChange={(event) => setAssetId(event.target.value)} aria-label="Asset">
                {dashboard?.assets?.map((asset) => (
                  <option key={asset.asset_id} value={asset.asset_id}>
                    {asset.market} · {asset.ticker}
                  </option>
                ))}
              </select>
              <select value={field} onChange={(event) => setField(event.target.value)} aria-label="Field">
                {["close", "adjusted_close", "volume", "open", "high", "low"].map((option) => (
                  <option key={option} value={option}>{option}</option>
                ))}
              </select>
            </div>
          </div>
          <LineChart points={series?.points || []} />
        </div>

        <div className="panel sidePanel">
          <div className="panelHeader compact">
            <h2>Sources</h2>
            <BarChart3 size={18} />
          </div>
          <div className="sourceList">
            {dashboard?.sources?.map((source) => (
              <div key={source.source} className="sourceRow">
                <span>{source.source}</span>
                <strong>{numberFormat.format(source.row_count)}</strong>
              </div>
            ))}
          </div>
          <div className="panelHeader compact borderTop">
            <h2>Markets</h2>
            <Activity size={18} />
          </div>
          <div className="sourceList">
            {dashboard?.markets?.map((market) => (
              <div key={market.market} className="sourceRow">
                <span>{market.market}</span>
                <strong>{market.asset_count}</strong>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="tableSection">
        <div className="sectionHeader">
          <h2>Assets</h2>
          <span>{dashboard?.assets?.length || 0} tracked</span>
        </div>
        <div className="tableWrap">
          <table>
            <thead>
              <tr>
                <th>Market</th>
                <th>Ticker</th>
                <th>Name</th>
                <th>Latest Date</th>
                <th>Rows</th>
              </tr>
            </thead>
            <tbody>
              {dashboard?.assets?.map((asset) => (
                <tr key={asset.asset_id} onClick={() => setAssetId(asset.asset_id)}>
                  <td>{asset.market}</td>
                  <td>{asset.ticker}</td>
                  <td>{asset.name}</td>
                  <td>{asset.latest_data_date || "-"}</td>
                  <td>{numberFormat.format(asset.row_count || 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="tableSection">
        <div className="sectionHeader">
          <h2>Pipeline Runs</h2>
          <span>latest activity</span>
        </div>
        <div className="tableWrap">
          <table>
            <thead>
              <tr>
                <th>Batch</th>
                <th>Date</th>
                <th>Status</th>
                <th>Rows</th>
                <th>Message</th>
              </tr>
            </thead>
            <tbody>
              {dashboard?.recentRuns?.map((run) => (
                <tr key={run.run_id}>
                  <td>{run.batch_name}</td>
                  <td>{run.run_date}</td>
                  <td><span className={`status ${run.status}`}>{run.status}</span></td>
                  <td>{numberFormat.format(run.row_count || 0)}</td>
                  <td>{run.message}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  );
}

function Metric({ icon, label, value, text, loading }) {
  return (
    <div className="metric">
      <div className="metricIcon">{icon}</div>
      <span>{label}</span>
      <strong>{loading ? "..." : text || numberFormat.format(value || 0)}</strong>
    </div>
  );
}

function dateRange(totals) {
  if (!totals?.first_data_date || !totals?.last_data_date) return "-";
  return `${totals.first_data_date} to ${totals.last_data_date}`;
}

function LineChart({ points }) {
  if (!points.length) {
    return <div className="emptyChart">No series data</div>;
  }

  const width = 900;
  const height = 280;
  const values = points.map((point) => point.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const step = width / Math.max(points.length - 1, 1);
  const d = points
    .map((point, index) => {
      const x = index * step;
      const y = height - ((point.value - min) / range) * height;
      return `${index === 0 ? "M" : "L"}${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");

  return (
    <div className="chartWrap">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Asset time series chart" preserveAspectRatio="none">
        <path className="gridLine" d={`M0,${height * 0.25} L${width},${height * 0.25}`} />
        <path className="gridLine" d={`M0,${height * 0.5} L${width},${height * 0.5}`} />
        <path className="gridLine" d={`M0,${height * 0.75} L${width},${height * 0.75}`} />
        <path className="line" d={d} />
      </svg>
      <div className="chartAxis">
        <span>{points[0]?.date}</span>
        <span>{points[points.length - 1]?.date}</span>
      </div>
    </div>
  );
}

