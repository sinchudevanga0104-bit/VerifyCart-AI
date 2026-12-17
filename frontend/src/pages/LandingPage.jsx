import { Link } from "react-router-dom";
import { ArrowRight, RefreshCw, ShieldCheck } from "lucide-react";
import { useVerification } from "../context/VerificationContext.jsx";

const PIPELINE_MODULES = [
  {
    step: "01",
    title: "Order OCR Extraction",
    module: "Module 5",
    summary:
      "Extract product name, brand, variant, and quantity from uploaded invoices or order screenshots.",
  },
  {
    step: "02",
    title: "Product Similarity & Recognition",
    module: "Modules 6–7",
    summary:
      "Compare received product photos against expected product details using fine-tuned vision embeddings.",
  },
  {
    step: "03",
    title: "Visible Damage & Accessories",
    module: "Modules 8–9",
    summary:
      "Localize cracks, dents, or scratches and check whether expected box contents were detected.",
  },
  {
    step: "04",
    title: "Decision Engine & Evidence PDF",
    module: "Modules 10–13",
    summary:
      "Combine model outputs with unboxing video frames, grounded explanations, and a masked evidence report.",
  },
];

const TARGET_CATEGORIES = [
  {
    name: "Smartphones",
    focus: "Model match, screen cracks, dents, and in-box cable/SIM pin checks",
  },
  {
    name: "Headphones",
    focus: "Colour/model verification, earcup condition, and charging case or cable",
  },
  {
    name: "Chargers & Cables",
    focus: "Adapter wattage/connector match and physical damage screening",
  },
];

export default function LandingPage() {
  const { health, healthStatus, healthError, refreshHealth } = useVerification();

  return (
    <div className="space-y-12 py-4">
      <section className="grid gap-8 lg:grid-cols-12 lg:items-start">
        <div className="space-y-6 lg:col-span-7">
          <div className="inline-flex items-center gap-2 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-300">
            <ShieldCheck className="h-3.5 w-3.5" />
            End-to-End Delivery Verification Platform
          </div>

          <h1 className="text-3xl font-bold tracking-tight text-white sm:text-5xl">
            Verify delivered orders against invoices, condition, and box
            contents.
          </h1>

          <p className="max-w-2xl text-base leading-relaxed text-slate-300">
            VerifyCart AI inspects e-commerce deliveries by combining invoice OCR,
            product similarity matching, visible defect detection, accessory
            verification, and unboxing video frame analysis into a reviewable
            evidence report.
          </p>

          <div className="flex flex-wrap items-center gap-3">
            <Link
              to="/verify/order"
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-500 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-400"
            >
              Start Delivery Verification
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/dashboard"
              className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm font-medium text-slate-200 transition hover:border-slate-500 hover:text-white"
            >
              Open User Dashboard
            </Link>
            <button
              type="button"
              onClick={refreshHealth}
              disabled={healthStatus === "checking"}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-800 px-3.5 py-2.5 text-xs font-medium text-slate-300 transition hover:border-slate-600 hover:text-white disabled:opacity-60"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${
                  healthStatus === "checking" ? "animate-spin" : ""
                }`}
              />
              Refresh Health
            </button>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl lg:col-span-5">
          <div className="flex items-center justify-between border-b border-slate-800 pb-4">
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                Live System Health
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">GET /api/health</p>
            </div>
            <span className="rounded-md bg-slate-800 px-2.5 py-1 font-mono text-xs text-slate-300">
              {health ? `v${health.version}` : "—"}
            </span>
          </div>

          {healthStatus === "connected" && health ? (
            <dl className="mt-4 space-y-3 text-sm">
              <div className="flex items-center justify-between">
                <dt className="text-slate-400">Service</dt>
                <dd className="font-medium text-white">
                  {health.service} ({health.environment})
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-slate-400">Compute Device</dt>
                <dd className="font-mono text-xs font-semibold uppercase text-emerald-300">
                  {health.compute.compute_device}{" "}
                  {health.compute.mps_available
                    ? "(Apple Silicon MPS)"
                    : "(CPU)"}
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-slate-400">PyTorch / Scikit-learn</dt>
                <dd className="font-mono text-xs text-slate-200">
                  {health.compute.pytorch_version} /{" "}
                  {health.compute.sklearn_version}
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-slate-400">Python Runtime</dt>
                <dd className="font-mono text-xs text-slate-200">
                  {health.compute.python_version} ({health.compute.machine})
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-slate-400">PostgreSQL Probe</dt>
                <dd
                  className={`font-mono text-xs font-medium ${
                    health.database.status === "connected"
                      ? "text-emerald-300"
                      : "text-amber-300"
                  }`}
                >
                  {health.database.status}
                </dd>
              </div>
              <p className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs text-slate-400">
                {health.database.detail}
              </p>
            </dl>
          ) : healthStatus === "offline" ? (
            <div className="mt-4 space-y-3 text-sm">
              <p className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                {healthError}
              </p>
              <div className="rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-slate-300">
                source .venv/bin/activate
                <br />
                python -m uvicorn backend.main:app --reload
              </div>
            </div>
          ) : (
            <p className="mt-4 text-sm text-slate-400">
              Contacting FastAPI health endpoint...
            </p>
          )}
        </div>
      </section>

      <section className="space-y-4">
        <div className="flex items-baseline justify-between">
          <h2 className="text-xl font-semibold text-white">
            Supported Product Categories
          </h2>
          <span className="text-xs text-slate-400">
            Core focus categories for dataset & model training
          </span>
        </div>
        <div className="grid gap-4 md:grid-cols-3">
          {TARGET_CATEGORIES.map((category) => (
            <div
              key={category.name}
              className="rounded-xl border border-slate-800 bg-slate-900/50 p-5"
            >
              <h3 className="text-base font-semibold text-white">
                {category.name}
              </h3>
              <p className="mt-2 text-sm text-slate-400">{category.focus}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="space-y-4">
        <div className="flex items-baseline justify-between">
          <h2 className="text-xl font-semibold text-white">
            Verification Pipeline Architecture
          </h2>
          <span className="text-xs text-slate-400">
            UI screens ready — ML endpoints connect in Modules 3–13
          </span>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {PIPELINE_MODULES.map((item) => (
            <div
              key={item.step}
              className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/40 p-5"
            >
              <div>
                <div className="flex items-center justify-between font-mono text-xs text-indigo-300">
                  <span>STAGE {item.step}</span>
                  <span className="text-slate-500">{item.module}</span>
                </div>
                <h3 className="mt-2 text-base font-semibold text-white">
                  {item.title}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-400">
                  {item.summary}
                </p>
              </div>
              <div className="mt-4 border-t border-slate-800/80 pt-3 text-xs text-slate-500">
                UI ready · Backend pending
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
