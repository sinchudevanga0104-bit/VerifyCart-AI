import { AlertCircle, CheckCircle2, Info, AlertTriangle } from "lucide-react";

const VARIANTS = {
  info: {
    box: "border-indigo-500/30 bg-indigo-500/10 text-indigo-200",
    Icon: Info,
  },
  warning: {
    box: "border-amber-500/30 bg-amber-500/10 text-amber-200",
    Icon: AlertTriangle,
  },
  error: {
    box: "border-rose-500/30 bg-rose-500/10 text-rose-200",
    Icon: AlertCircle,
  },
  success: {
    box: "border-emerald-500/30 bg-emerald-500/10 text-emerald-200",
    Icon: CheckCircle2,
  },
};

export default function StatusBanner({ variant = "info", title, message }) {
  if (!message && !title) return null;
  const style = VARIANTS[variant] || VARIANTS.info;
  const Icon = style.Icon;

  return (
    <div className={`flex items-start gap-3 rounded-xl border p-4 text-sm ${style.box}`}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="space-y-1">
        {title && <p className="font-semibold">{title}</p>}
        {message && <p className="text-xs leading-relaxed opacity-90">{message}</p>}
      </div>
    </div>
  );
}
