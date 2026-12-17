import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Eye, EyeOff, UserPlus } from "lucide-react";
import { ApiError, registerUser } from "../api/client.js";
import StatusBanner from "../components/StatusBanner.jsx";
import { useVerification } from "../context/VerificationContext.jsx";

export default function RegisterPage() {
  const navigate = useNavigate();
  const { setSession } = useVerification();

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState(null);

  async function handleSubmit(event) {
    event.preventDefault();
    setFeedback(null);

    if (!fullName.trim() || !email.trim()) {
      setFeedback({
        variant: "error",
        title: "Incomplete profile details",
        message: "Provide your name and a valid email address.",
      });
      return;
    }
    if (password.length < 8) {
      setFeedback({
        variant: "error",
        title: "Password too short",
        message: "Use at least 8 characters for account security.",
      });
      return;
    }
    if (password !== confirmPassword) {
      setFeedback({
        variant: "error",
        title: "Passwords do not match",
        message: "Verify that both password fields match.",
      });
      return;
    }

    setSubmitting(true);
    try {
      const data = await registerUser({
        full_name: fullName.trim(),
        email: email.trim(),
        password,
      });
      if (data?.access_token || data?.token) {
        setSession(
          data.access_token || data.token,
          data.user || { name: fullName.trim(), email: email.trim() }
        );
        navigate("/dashboard");
      } else {
        navigate("/login");
      }
    } catch (err) {
      if (err instanceof ApiError && err.isUnimplemented) {
        setFeedback({
          variant: "info",
          title: "Registration endpoint pending (Module 3)",
          message: `${err.message} Proceed to the Dashboard or Order Upload screen to preview the workflow locally.`,
        });
      } else {
        setFeedback({
          variant: "error",
          title: "Registration failed",
          message: err instanceof Error ? err.message : "Unable to register account.",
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
          <h1 className="text-2xl font-bold text-white">Create VerifyCart Account</h1>
          <p className="text-sm text-slate-400">
            Register to store encrypted order records and private delivery reports.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <StatusBanner
            variant={feedback?.variant}
            title={feedback?.title}
            message={feedback?.message}
          />

          <div className="space-y-1.5">
            <label htmlFor="register-name" className="block text-xs font-medium text-slate-300">
              Full name
            </label>
            <input
              id="register-name"
              type="text"
              autoComplete="name"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Aarav Sharma"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="register-email" className="block text-xs font-medium text-slate-300">
              Email address
            </label>
            <input
              id="register-email"
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="register-password" className="block text-xs font-medium text-slate-300">
              Password (minimum 8 characters)
            </label>
            <div className="relative">
              <input
                id="register-password"
                type={showPassword ? "text" : "password"}
                autoComplete="new-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Create a strong password"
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

          <div className="space-y-1.5">
            <label htmlFor="register-confirm" className="block text-xs font-medium text-slate-300">
              Confirm password
            </label>
            <input
              id="register-confirm"
              type={showPassword ? "text" : "password"}
              autoComplete="new-password"
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              placeholder="Re-enter password"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-lg bg-indigo-500 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <UserPlus className="h-4 w-4" />
            {submitting ? "Creating account..." : "Create account"}
          </button>
        </form>

        <p className="mt-6 border-t border-slate-800 pt-4 text-center text-xs text-slate-400">
          Already registered?{" "}
          <Link to="/login" className="font-medium text-indigo-300 hover:text-indigo-200">
            Sign in instead
          </Link>
        </p>
      </div>
    </div>
  );
}
