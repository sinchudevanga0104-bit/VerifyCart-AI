import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { FileText, History, RefreshCw, Search } from "lucide-react";
import { ApiError, fetchHistory } from "../api/client.js";
import StatusBanner from "../components/StatusBanner.jsx";

export default function VerificationHistoryPage() {
  const [records, setRecords] = useState([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [notice, setNotice] = useState(null);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setNotice(null);
    try {
      const data = await fetchHistory();
      setRecords(Array.isArray(data) ? data : data?.items || []);
    } catch (err) {
      setRecords([]);
      if (err instanceof ApiError && err.status === 401) {
        setNotice({
          variant: "warning",
          title: "Sign in required",
          message:
            "Verification history is private to your account. Sign in or register to view saved verification runs.",
        });
      } else if (err instanceof ApiError && err.isUnimplemented) {
        setNotice({
          variant: "info",
          title: "Verification history endpoint pending (Module 3)",
          message:
            "GET /api/history will return saved PostgreSQL verification runs once Module 3 backend routes and database tables are implemented.",
        });
      } else {
        setNotice({
          variant: "error",
          title: "Unable to fetch verification history",
          message: err instanceof Error ? err.message : "Request failed.",
        });
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const filtered = records.filter((row) => {
    if (!search.trim()) return true;
    const term = search.toLowerCase();
    return (
      String(row.id || "").toLowerCase().includes(term) ||
      String(row.product_name || row.product || "").toLowerCase().includes(term) ||
      String(row.decision || row.status || "").toLowerCase().includes(term)
    );
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white sm:text-3xl">
            Verification History
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Review past delivery inspections and open downloadable evidence reports.
          </p>
        </div>

        <button
          type="button"
          onClick={loadHistory}
          disabled={loading}
          className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      <StatusBanner
        variant={notice?.variant}
        title={notice?.title}
        message={notice?.message}
      />

      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
        <div className="relative max-w-sm">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter by order ID, product, or decision..."
            className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
          />
        </div>

        {loading ? (
          <p className="py-8 text-center text-sm text-slate-400">
            Loading verification records...
          </p>
        ) : filtered.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 py-12 text-center">
            <History className="h-9 w-9 text-slate-600" />
            <p className="mt-3 text-sm font-medium text-slate-200">
              No saved verification history yet
            </p>
            <p className="mt-1 max-w-md text-xs text-slate-400">
              Completed verifications stored in PostgreSQL will appear here. You can
              stage a local draft now or preview the printable PDF report.
            </p>
            <div className="mt-4 flex gap-3">
              <Link
                to="/verify/order"
                className="rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-400"
              >
                Start New Verification
              </Link>
              <Link
                to="/reports/draft"
                className="rounded-lg border border-slate-700 px-4 py-2 text-xs font-medium text-slate-200 hover:border-slate-500"
              >
                Preview Draft Report
              </Link>
            </div>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                <tr>
                  <th className="py-3 pr-4">Report ID</th>
                  <th className="py-3 pr-4">Product</th>
                  <th className="py-3 pr-4">Decision</th>
                  <th className="py-3 pr-4">Date</th>
                  <th className="py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {filtered.map((row) => (
                  <tr key={row.id}>
                    <td className="py-3 pr-4 font-mono text-xs text-slate-300">
                      {row.report_code || `#${row.report_id || row.id}`}
                    </td>
                    <td className="py-3 pr-4 font-medium text-white">
                      {row.product_name || row.product || "—"}
                    </td>
                    <td className="py-3 pr-4 text-xs text-slate-300">
                      {row.decision || row.status || "Pending"}
                    </td>
                    <td className="py-3 pr-4 text-xs text-slate-400">
                      {row.created_at || "—"}
                    </td>
                    <td className="py-3 text-right">
                      <Link
                        to={`/reports/${row.report_id || row.id}`}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-xs text-slate-200 hover:border-slate-500"
                      >
                        <FileText className="h-3.5 w-3.5" />
                        Report
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
