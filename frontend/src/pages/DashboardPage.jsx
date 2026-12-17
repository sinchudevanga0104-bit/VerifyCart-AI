import { Link } from "react-router-dom";
import {
  ArrowRight,
  CheckCircle2,
  Circle,
  ClipboardCheck,
  FileText,
  History,
  ReceiptText,
  Upload,
} from "lucide-react";
import StatusBanner from "../components/StatusBanner.jsx";
import { useVerification } from "../context/VerificationContext.jsx";

export default function DashboardPage() {
  const {
    auth,
    health,
    healthStatus,
    orderFile,
    orderDetails,
    productImages,
    unboxingVideo,
    verificationResult,
  } = useVerification();

  const hasOrderInfo = Boolean(orderFile || orderDetails.productName.trim());
  const hasMedia = productImages.length > 0 || Boolean(unboxingVideo);

  const checklist = [
    {
      title: "1. Order Screenshot & Expected Contents",
      done: hasOrderInfo,
      detail: orderFile
        ? `Uploaded ${orderFile.name}`
        : orderDetails.productName
        ? `Manual product: ${orderDetails.productName}`
        : "Upload an invoice screenshot or enter expected order details.",
      to: "/verify/order",
      cta: hasOrderInfo ? "Edit Order" : "Upload Order",
    },
    {
      title: "2. Received Product Photos & Unboxing Video",
      done: hasMedia,
      detail: hasMedia
        ? `${productImages.length} photo(s)${unboxingVideo ? " + 1 video" : ""} staged`
        : "Upload clear photos of the received item and accessories.",
      to: "/verify/media",
      cta: hasMedia ? "Manage Media" : "Upload Media",
    },
    {
      title: "3. AI Verification & Evidence Report",
      done: Boolean(verificationResult),
      detail: verificationResult
        ? "Backend verification payload received."
        : "Review staged inputs and inspect report structure (ML models connect in Modules 3–12).",
      to: "/results",
      cta: "View Results",
    },
  ];

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white sm:text-3xl">
            Verification Workspace
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            {auth.user
              ? `Signed in as ${auth.user.email || auth.user.name}`
              : "Prepare an order verification draft, inspect system readiness, or browse history."}
          </p>
        </div>

        <Link
          to="/verify/order"
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-500 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-400"
        >
          New Verification
          <ArrowRight className="h-4 w-4" />
        </Link>
      </div>

      {!auth.user && (
        <StatusBanner
          variant="info"
          title="Local Workspace Mode"
          message="User authentication and PostgreSQL persistence will activate in Module 3. You can test the complete upload, draft review, and printable report UI right now."
        />
      )}

      {/* Honest status metrics */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Backend API
          </p>
          <p className="mt-2 text-lg font-semibold text-white">
            {healthStatus === "connected" ? "Connected" : healthStatus === "checking" ? "Checking..." : "Offline"}
          </p>
          <p className="mt-1 font-mono text-xs text-slate-400">
            {health ? `${health.compute.compute_device.toUpperCase()} · PyTorch ${health.compute.pytorch_version}` : "No health response"}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Staged Order Draft
          </p>
          <p className="mt-2 text-lg font-semibold text-white">
            {hasOrderInfo ? "Ready" : "Empty"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {orderDetails.expectedAccessories.length} expected accessory item(s)
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Staged Product Media
          </p>
          <p className="mt-2 text-lg font-semibold text-white">
            {productImages.length} Photo{productImages.length === 1 ? "" : "s"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {unboxingVideo ? `Video: ${unboxingVideo.name}` : "No unboxing video attached"}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Database Persistence
          </p>
          <p className="mt-2 text-lg font-semibold text-white">
            {health?.database?.status === "connected" ? "Connected" : "Pending"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Tables & routes arrive in Module 3
          </p>
        </div>
      </div>

      {/* Step-by-step verification checklist */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/50 p-6">
        <h2 className="text-lg font-semibold text-white">
          Current Verification Draft Checklist
        </h2>
        <div className="mt-4 divide-y divide-slate-800">
          {checklist.map((item) => (
            <div
              key={item.title}
              className="flex flex-wrap items-center justify-between gap-4 py-4 first:pt-2 last:pb-0"
            >
              <div className="flex items-start gap-3">
                {item.done ? (
                  <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-400" />
                ) : (
                  <Circle className="mt-0.5 h-5 w-5 shrink-0 text-slate-600" />
                )}
                <div>
                  <h3 className="text-sm font-semibold text-white">{item.title}</h3>
                  <p className="mt-0.5 text-xs text-slate-400">{item.detail}</p>
                </div>
              </div>
              <Link
                to={item.to}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:text-white"
              >
                {item.cta}
              </Link>
            </div>
          ))}
        </div>
      </section>

      {/* Quick navigation tiles */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {[
          { to: "/verify/order", label: "Order Screenshot", desc: "Upload invoice & accessories", Icon: ReceiptText },
          { to: "/verify/media", label: "Product Media", desc: "Photos & unboxing video", Icon: Upload },
          { to: "/results", label: "Results View", desc: "Compare order vs evidence", Icon: ClipboardCheck },
          { to: "/history", label: "History Log", desc: "Past verification runs", Icon: History },
          { to: "/reports/draft", label: "PDF Report", desc: "Masked evidence printout", Icon: FileText },
        ].map(({ to, label, desc, Icon }) => (
          <Link
            key={to}
            to={to}
            className="group rounded-xl border border-slate-800 bg-slate-900/40 p-4 transition hover:border-indigo-500/50 hover:bg-slate-900"
          >
            <Icon className="h-5 w-5 text-indigo-300 transition group-hover:text-indigo-200" />
            <h3 className="mt-3 text-sm font-semibold text-white">{label}</h3>
            <p className="mt-1 text-xs text-slate-400">{desc}</p>
          </Link>
        ))}
      </section>
    </div>
  );
}
