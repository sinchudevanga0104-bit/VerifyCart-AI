import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Eye, EyeOff, LogIn } from "lucide-react";
import { ApiError, loginUser } from "../api/client.js";
import StatusBanner from "../components/StatusBanner.jsx";
import { useVerification } from "../context/VerificationContext.jsx";

export default function LoginPage() {
  const navigate = useNavigate();
  const { setSession } = useVerification();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState(null);

  async function handleSubmit(event) {
    event.preventDefault();
    setFeedback(null);

    if (!email.trim() || !password) {
      setFeedback({
        variant: "error",
        title: "Missing credentials",
        message: "Enter both your email address and password.",
      });
      return;
    }

    setSubmitting(true);
    try {
      const data = await loginUser({ email: email.trim(), password });
      setSession(data.access_token || data.token || null, data.user || { email: email.trim() });
      navigate("/dashboard");
    } catch (err) {
      if (err instanceof ApiError && err.isUnimplemented) {
        setFeedback({
          variant: "info",
          title: "Authentication endpoint pending (Module 3)",
          message: `${err.message} You can still explore the Dashboard and upload verification drafts locally.`,
        });
      } else {
        setFeedback({
          variant: "error",
          title: "Sign in failed",
          message: err instanceof Error ? err.message : "Unable to authenticate.",
        });
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="mx-auto max-w-md py-8">
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl sm:p-8">
        <div className="mb-6 space-y-1">
          <h1 className="text-2xl font-bold text-white">Sign in to VerifyCart AI</h1>
          <p className="text-sm text-slate-400">
            Access your private verification history and downloadable evidence reports.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <StatusBanner
            variant={feedback?.variant}
            title={feedback?.title}
            message={feedback?.message}
          />

          <div className="space-y-1.5">
            <label htmlFor="login-email" className="block text-xs font-medium text-slate-300">
              Email address
            </label>
            <input
              id="login-email"
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="login-password" className="block text-xs font-medium text-slate-300">
              Password
            </label>
            <div className="relative">
              <input
                id="login-password"
                type={showPassword ? "text" : "password"}
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter your password"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 pr-10 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-label={showPassword ? "Hide password" : "Show password"}
                className="absolute inset-y-0 right-0 flex cursor-pointer items-center px-3 text-slate-400 hover:text-slate-200"
              >
                {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-lg bg-indigo-500 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <LogIn className="h-4 w-4" />
            {submitting ? "Signing in..." : "Sign in"}
          </button>
        </form>

        <p className="mt-6 border-t border-slate-800 pt-4 text-center text-xs text-slate-400">
          Need an account?{" "}
          <Link to="/register" className="font-medium text-indigo-300 hover:text-indigo-200">
            Create an account
          </Link>
        </p>
      </div>
    </div>
  );
}
