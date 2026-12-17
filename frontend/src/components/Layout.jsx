import { useState } from "react";
import { Link, NavLink, Outlet } from "react-router-dom";
import {
  ClipboardCheck,
  FileText,
  History,
  LayoutDashboard,
  LogIn,
  LogOut,
  Menu,
  PackageCheck,
  ReceiptText,
  ShieldCheck,
  Upload,
  X,
} from "lucide-react";
import { API_BASE } from "../api/client.js";
import { useVerification } from "../context/VerificationContext.jsx";

const NAV_ITEMS = [
  { to: "/dashboard", label: "Dashboard", Icon: LayoutDashboard },
  { to: "/verify/order", label: "1. Order Upload", Icon: ReceiptText },
  { to: "/verify/media", label: "2. Media Upload", Icon: Upload },
  { to: "/results", label: "Results", Icon: ClipboardCheck },
  { to: "/history", label: "History", Icon: History },
  { to: "/reports/draft", label: "PDF Report", Icon: FileText },
];

export default function Layout() {
  const { health, healthStatus, auth, logout } = useVerification();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const dbConnected = health?.database?.status === "connected";
  const badgeKey =
    healthStatus === "connected" && !dbConnected ? "degraded" : healthStatus;
  const badge = {
    checking: {
      label: "Checking API",
      classes: "border-amber-500/40 bg-amber-500/10 text-amber-300",
      dot: "bg-amber-400 animate-pulse",
    },
    degraded: {
      label: "API Up · DB Offline",
      classes: "border-amber-500/40 bg-amber-500/10 text-amber-300",
      dot: "bg-amber-400",
    },
    connected: {
      label: "API + DB Ready",
      classes: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
      dot: "bg-emerald-400",
    },
    offline: {
      label: "API Offline",
      classes: "border-rose-500/40 bg-rose-500/10 text-rose-300",
      dot: "bg-rose-400",
    },
  }[badgeKey];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 print:bg-white print:text-slate-900">
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur print:hidden">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-6">
            <Link to="/" className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-300 ring-1 ring-indigo-400/30">
                <ShieldCheck className="h-5 w-5" />
              </div>
              <div className="leading-tight">
                <span className="block text-sm font-semibold tracking-tight text-white">
                  VerifyCart AI
                </span>
                <span className="block text-[11px] text-slate-400">
                  Delivery Verification
                </span>
              </div>
            </Link>

            <nav className="hidden items-center gap-1 lg:flex">
              {NAV_ITEMS.map(({ to, label, Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  className={({ isActive }) =>
                    `inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                      isActive
                        ? "bg-indigo-500/20 text-indigo-200 ring-1 ring-indigo-400/30"
                        : "text-slate-300 hover:bg-slate-900 hover:text-white"
                    }`
                  }
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </NavLink>
              ))}
            </nav>
          </div>

          <div className="flex items-center gap-2.5">
            <span
              className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium sm:inline-flex ${badge.classes}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${badge.dot}`} />
              {badge.label}
            </span>

            <a
              href={`${API_BASE}/docs`}
              target="_blank"
              rel="noreferrer"
              className="hidden rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-500 hover:text-white md:inline-block"
            >
              API Docs
            </a>

            {auth.user ? (
              <div className="hidden items-center gap-2 sm:flex">
                <span className="text-xs text-slate-300">
                  {auth.user.email || auth.user.name}
                </span>
                <button
                  type="button"
                  onClick={logout}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 transition hover:border-slate-500 hover:text-white"
                >
                  <LogOut className="h-3.5 w-3.5" />
                  Sign out
                </button>
              </div>
            ) : (
              <div className="hidden items-center gap-2 sm:flex">
                <Link
                  to="/login"
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:text-white"
                >
                  <LogIn className="h-3.5 w-3.5" />
                  Sign in
                </Link>
                <Link
                  to="/register"
                  className="inline-flex items-center gap-1 rounded-lg bg-indigo-500 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-400"
                >
                  <PackageCheck className="h-3.5 w-3.5" />
                  Register
                </Link>
              </div>
            )}

            <button
              type="button"
              onClick={() => setMobileMenuOpen((open) => !open)}
              aria-label="Toggle navigation menu"
              className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-slate-800 p-2 text-slate-300 hover:text-white lg:hidden"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {mobileMenuOpen && (
          <div className="border-t border-slate-800 bg-slate-950 px-4 py-3 lg:hidden">
            <div className="grid gap-1">
              {NAV_ITEMS.map(({ to, label, Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  onClick={() => setMobileMenuOpen(false)}
                  className={({ isActive }) =>
                    `flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium ${
                      isActive
                        ? "bg-indigo-500/20 text-indigo-200"
                        : "text-slate-300 hover:bg-slate-900"
                    }`
                  }
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </NavLink>
              ))}
              <div className="mt-2 flex items-center gap-2 border-t border-slate-800 pt-2">
                <Link
                  to="/login"
                  onClick={() => setMobileMenuOpen(false)}
                  className="flex-1 rounded-lg border border-slate-700 py-2 text-center text-xs font-medium text-slate-200"
                >
                  Sign in
                </Link>
                <Link
                  to="/register"
                  onClick={() => setMobileMenuOpen(false)}
                  className="flex-1 rounded-lg bg-indigo-500 py-2 text-center text-xs font-semibold text-white"
                >
                  Register
                </Link>
              </div>
            </div>
          </div>
        )}
      </header>

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 print:max-w-none print:p-0">
        <Outlet />
      </main>
    </div>
  );
}
