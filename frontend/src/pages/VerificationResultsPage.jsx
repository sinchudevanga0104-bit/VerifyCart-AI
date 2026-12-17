import { useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Copy,
  FileText,
  Languages,
  MessageSquare,
  Package,
  Send,
  ShieldAlert,
  Sparkles,
  Video,
} from "lucide-react";
import {
  askVerificationChat,
  draftComplaint,
  explainVerification,
} from "../api/client.js";
import StatusBanner from "../components/StatusBanner.jsx";
import { useVerification } from "../context/VerificationContext.jsx";

const LANGUAGES = ["English", "Hindi", "Kannada", "Tamil", "Telugu", "Spanish"];

export default function VerificationResultsPage() {
  const {
    orderDetails,
    orderFile,
    productImages,
    unboxingVideo,
    verificationResult,
    setVerificationResult,
  } = useVerification();

  const [language, setLanguage] = useState("English");
  const [explaining, setExplaining] = useState(false);
  const [drafting, setDrafting] = useState(false);
  const [complaint, setComplaint] = useState(null);
  const [copied, setCopied] = useState(false);
  const [aiError, setAiError] = useState("");

  const [chatInput, setChatInput] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [chatBusy, setChatBusy] = useState(false);

  const verificationId = verificationResult?.verification_id;

  async function handleGenerateExplanation() {
    if (!verificationId) return;
    setExplaining(true);
    setAiError("");
    try {
      const res = await explainVerification({
        verification_id: verificationId,
        language,
        save_to_report: true,
      });
      setVerificationResult((prev) =>
        prev ? { ...prev, explanation: res.explanation } : prev
      );
    } catch (err) {
      setAiError(err instanceof Error ? err.message : "Failed to generate explanation.");
    } finally {
      setExplaining(false);
    }
  }

  async function handleDraftComplaint() {
    if (!verificationId) return;
    setDrafting(true);
    setAiError("");
    setCopied(false);
    try {
      const res = await draftComplaint({
        verification_id: verificationId,
        language,
        tone: "formal",
        save_to_report: true,
      });
      setComplaint(res);
    } catch (err) {
      setAiError(err instanceof Error ? err.message : "Failed to draft complaint.");
    } finally {
      setDrafting(false);
    }
  }

  async function handleAskChat(event) {
    event.preventDefault();
    if (!verificationId || !chatInput.trim()) return;
    const question = chatInput.trim();
    const updatedHistory = [...chatHistory, { role: "user", content: question }];
    setChatHistory(updatedHistory);
    setChatInput("");
    setChatBusy(true);
    setAiError("");

    try {
      const res = await askVerificationChat({
        verification_id: verificationId,
        question,
        language,
        history: chatHistory,
      });
      setChatHistory([...updatedHistory, { role: "assistant", content: res.answer }]);
    } catch (err) {
      setAiError(err instanceof Error ? err.message : "Chat request failed.");
    } finally {
      setChatBusy(false);
    }
  }

  const hasStagedData =
    Boolean(orderFile) ||
    Boolean(orderDetails.productName.trim()) ||
    productImages.length > 0 ||
    Boolean(unboxingVideo);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white sm:text-3xl">
            Verification Results
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Multimodal inspection breakdown comparing expected order specifications
            against received delivery evidence.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Link
            to="/verify/media"
            className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white"
          >
            Edit Uploaded Media
          </Link>
          <Link
            to={
              verificationResult?.report_id
                ? `/reports/${verificationResult.report_id}`
                : "/reports/draft"
            }
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-400"
          >
            <FileText className="h-3.5 w-3.5" />
            Open PDF Report View
          </Link>
        </div>
      </div>

      {(!verificationResult || verificationResult.decision === "pending_inference") && (
        <StatusBanner
          variant="info"
          title={
            verificationResult
              ? `Saved as Verification #${verificationResult.verification_id} · Report ${verificationResult.report_code}`
              : "Awaiting ML Backend Execution (Modules 5–12)"
          }
          message={
            verificationResult
              ? verificationResult.explanation
              : hasStagedData
              ? "Your real order fields and uploaded media are shown below. No model predictions are displayed yet because trained inference models (CLIP, YOLO, XGBoost, Gemini) are added in later modules."
              : "No verification draft staged yet. Upload an order screenshot and product media to preview your inspection package."
          }
        />
      )}

      {/* Top Comparison Summary */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-base font-semibold text-white">
              <Package className="h-4 w-4 text-indigo-300" />
              Expected Product (Order Details)
            </h2>
            <span className="rounded-md bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
              {orderDetails.category}
            </span>
          </div>

          <dl className="grid grid-cols-2 gap-3 text-sm">
            <div>
              <dt className="text-xs text-slate-400">Product</dt>
              <dd className="font-medium text-white">
                {orderDetails.productName || "Not entered"}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-400">Brand / Colour</dt>
              <dd className="font-medium text-white">
                {[orderDetails.brand, orderDetails.colour].filter(Boolean).join(" · ") ||
                  "Not entered"}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-400">Quantity / Price</dt>
              <dd className="font-medium text-white">
                Qty {orderDetails.quantity}
                {orderDetails.price ? ` · ${orderDetails.price}` : ""}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-400">Invoice File</dt>
              <dd className="truncate font-medium text-white">
                {orderFile ? orderFile.name : "None uploaded"}
              </dd>
            </div>
          </dl>
        </section>

        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              Received Evidence Media
            </h2>
            <span className="text-xs text-slate-400">
              {productImages.length} image(s) · {unboxingVideo ? "1 video" : "No video"}
            </span>
          </div>

          {productImages.length > 0 ? (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {productImages.slice(0, 6).map((img, imgIdx) => {
                const mediaRow = (verificationResult?.uploaded_media || []).filter(
                  (m) => m.media_type === "image"
                )[imgIdx];
                const imgDefects = (verificationResult?.defects || []).filter(
                  (d) =>
                    d.bbox_json?.xywhn &&
                    mediaRow &&
                    d.product_image_id === mediaRow.id
                );
                return (
                  <div
                    key={img.id}
                    className="relative overflow-hidden rounded-lg border border-slate-800"
                  >
                    <img
                      src={img.previewUrl}
                      alt={img.name}
                      className="h-28 w-full object-cover"
                    />
                    {imgDefects.map((det) => {
                      const [cx, cy, bw, bh] = det.bbox_json.xywhn;
                      return (
                        <div
                          key={det.id}
                          style={{
                            left: `${Math.max(0, (cx - bw / 2) * 100)}%`,
                            top: `${Math.max(0, (cy - bh / 2) * 100)}%`,
                            width: `${Math.min(100, bw * 100)}%`,
                            height: `${Math.min(100, bh * 100)}%`,
                          }}
                          className="pointer-events-none absolute border-2 border-rose-500 bg-rose-500/15"
                        >
                          <span className="inline-block bg-rose-600 px-1 py-0.5 text-[10px] font-semibold text-white">
                            {det.defect_type}
                            {det.confidence != null
                              ? ` ${(det.confidence * 100).toFixed(0)}%`
                              : ""}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-800 p-6 text-center text-xs text-slate-400">
              No received product images uploaded yet.
            </div>
          )}
        </section>
      </div>

      {/* Model Breakdown Cards */}
      <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-4">
        {/* Product Recognition */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">
              Category Recognition (CNN)
            </h3>
            {verificationResult?.category_match === true ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            ) : verificationResult?.category_match === false ? (
              <AlertTriangle className="h-4 w-4 text-rose-400" />
            ) : (
              <Clock className="h-4 w-4 text-slate-400" />
            )}
          </div>
          <p className="font-mono text-xs text-slate-300">
            {verificationResult?.predicted_category
              ? `${verificationResult.predicted_category} (${(
                  (verificationResult.category_confidence || 0) * 100
                ).toFixed(1)}%)`
              : verificationResult?.category_status === "model_not_trained"
              ? "Checkpoint not trained yet (Module 6)"
              : "Category prediction: Pending (Module 6)"}
          </p>
          <p className="text-xs text-slate-400">
            {verificationResult?.category_match === true
              ? "Predicted category matches the ordered product category."
              : verificationResult?.category_match === false
              ? "Predicted category differs from the ordered product category."
              : "Classifies received product photos using the fine-tuned PyTorch CNN."}
          </p>
        </div>

        {/* Product Matching */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">
              Product Similarity (CLIP)
            </h3>
            {verificationResult?.is_product_match === true ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            ) : verificationResult?.is_product_match === false ? (
              <AlertTriangle className="h-4 w-4 text-rose-400" />
            ) : (
              <Clock className="h-4 w-4 text-slate-400" />
            )}
          </div>
          <p className="font-mono text-xs text-slate-300">
            {verificationResult?.similarity_score != null
              ? `Cosine: ${verificationResult.similarity_score.toFixed(3)}${
                  verificationResult.calibrated_threshold != null
                    ? ` (threshold ${verificationResult.calibrated_threshold.toFixed(3)})`
                    : ""
                }`
              : verificationResult?.similarity_status === "model_not_trained"
              ? "Matcher checkpoint not trained yet (Module 7)"
              : "Similarity score: Pending (Module 7)"}
          </p>
          <p className="text-xs text-slate-400">
            {verificationResult?.is_product_match === true
              ? "CLIP similarity and calibrated matcher indicate a product match."
              : verificationResult?.is_product_match === false
              ? "CLIP similarity fell below the validation-calibrated match threshold."
              : "Compares visual embeddings of received product photos against expected order text/images using calibrated validation thresholds."}
          </p>
        </div>

        {/* Visible Damage */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
              <ShieldAlert className="h-4 w-4 text-amber-300" />
              Damage Detection (CNN / YOLO)
            </h3>
            {verificationResult?.damage_status === "predicted" ? (
              verificationResult.defects?.length > 0 ? (
                <AlertTriangle className="h-4 w-4 text-rose-400" />
              ) : (
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              )
            ) : (
              <Clock className="h-4 w-4 text-slate-400" />
            )}
          </div>
          <p className="font-mono text-xs text-slate-300">
            {verificationResult?.damage_status === "predicted"
              ? verificationResult.defects?.length > 0
                ? `${verificationResult.defects.length} defect region(s) flagged`
                : "No visible defects detected"
              : verificationResult?.damage_status === "model_not_trained"
              ? "Damage checkpoint not trained yet (Module 8)"
              : "Defect localization: Pending (Module 8)"}
          </p>
          {verificationResult?.defects?.length > 0 ? (
            <ul className="space-y-1 text-xs text-rose-200">
              {verificationResult.defects.slice(0, 4).map((det) => (
                <li key={det.id} className="font-mono">
                  {det.defect_type} ·{" "}
                  {det.confidence != null
                    ? `${(det.confidence * 100).toFixed(1)}%`
                    : "—"}{" "}
                  ({det.source_model || "detector"})
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-slate-400">
              Detects cracks, scratches, and dents with bounding box coordinates and
              model confidence scores.
            </p>
          )}
        </div>

        {/* Unboxing Video */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
              <Video className="h-4 w-4 text-indigo-300" />
              Unboxing Video Timestamps
            </h3>
            {verificationResult?.video_summary?.keyframes_saved > 0 ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            ) : (
              <Clock className="h-4 w-4 text-slate-400" />
            )}
          </div>
          {verificationResult?.video_summary?.observations?.length > 0 ? (
            <div className="space-y-2">
              <p className="font-mono text-[11px] text-slate-400">
                {verificationResult.video_summary.keyframes_saved} keyframes saved ·{" "}
                {verificationResult.video_summary.blurry_frames_skipped} blurry skipped ·{" "}
                {verificationResult.video_summary.redundant_frames_skipped} redundant skipped
              </p>
              <ul className="space-y-1 text-xs text-slate-300">
                {verificationResult.video_summary.observations.slice(0, 4).map((obs) => (
                  <li key={`${obs.timestamp_label}-${obs.evidence_frame}`} className="truncate">
                    <span className="font-mono text-indigo-300">
                      {obs.timestamp_label}
                    </span>{" "}
                    — {obs.observation}
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <>
              <p className="font-mono text-xs text-slate-400">
                {unboxingVideo
                  ? `Staged: ${unboxingVideo.name}`
                  : "No unboxing video attached"}
              </p>
              <p className="text-xs text-slate-400">
                Extracts sharp frames via OpenCV to log box opening, product reveal,
                and package contents timestamps (Module 10).
              </p>
            </>
          )}
        </div>
      </div>

      {/* Accessories Checklist + Explanation */}
      <div className="grid gap-6 lg:grid-cols-12">
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4 lg:col-span-5">
          <h2 className="text-base font-semibold text-white">
            Expected Accessories Checklist (Module 9)
          </h2>
          {orderDetails.expectedAccessories.length > 0 ? (
            <ul className="divide-y divide-slate-800 text-sm">
              {orderDetails.expectedAccessories.map((item) => {
                const entry = (verificationResult?.accessory_checklist || []).find(
                  (c) => c.expected_item === item
                );
                const isPredicted = verificationResult?.accessory_status === "predicted";
                const matched = entry
                  ? entry.detected
                  : verificationResult?.detected_accessories?.includes(item);

                return (
                  <li key={item} className="flex items-center justify-between gap-2 py-2.5">
                    <span className="text-slate-200">{item}</span>
                    {isPredicted ? (
                      matched ? (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Detected
                          {entry?.confidence != null
                            ? ` (${(entry.confidence * 100).toFixed(0)}%)`
                            : ""}
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-amber-300">
                          <AlertTriangle className="h-3.5 w-3.5" />
                          Not detected — confirm visually
                        </span>
                      )
                    ) : verificationResult?.accessory_status === "model_not_trained" ? (
                      <span className="text-xs text-slate-500">
                        Checkpoint not trained (Module 9)
                      </span>
                    ) : (
                      <span className="text-xs text-slate-500">Pending detection</span>
                    )}
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="text-xs text-slate-400">No expected accessories listed.</p>
          )}
        </section>

        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold text-white">
              <Sparkles className="h-4 w-4 text-indigo-300" />
              Decision Engine & AI Explanation (Modules 11–12)
            </h2>
            <span className="rounded-full border border-indigo-500/40 bg-indigo-500/10 px-3 py-0.5 text-xs font-medium text-indigo-200">
              {verificationResult?.decision || "Pending Inference"}
              {verificationResult?.decision_confidence != null
                ? ` (${(verificationResult.decision_confidence * 100).toFixed(0)}%)`
                : ""}
            </span>
          </div>
          <p className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-sm leading-relaxed text-slate-300">
            {verificationResult?.explanation ||
              "Once XGBoost combines the vision, OCR, and accessory signals in Module 11 and Gemini summarizes those structured outputs in Module 12, the plain-language explanation and complaint draft will appear here."}
          </p>

          {verificationId && (
            <div className="flex flex-wrap items-center gap-2 border-t border-slate-800 pt-3">
              <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-300">
                <Languages className="h-3.5 w-3.5 text-indigo-300" />
                <select
                  aria-label="Explanation language"
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                  className="bg-transparent text-xs text-white focus:outline-none"
                >
                  {LANGUAGES.map((lang) => (
                    <option key={lang} value={lang} className="bg-slate-900">
                      {lang}
                    </option>
                  ))}
                </select>
              </div>
              <button
                type="button"
                onClick={handleGenerateExplanation}
                disabled={explaining}
                className="cursor-pointer rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25 disabled:opacity-60"
              >
                {explaining ? "Explaining..." : "Generate Plain Explanation"}
              </button>
              <button
                type="button"
                onClick={handleDraftComplaint}
                disabled={drafting}
                className="cursor-pointer rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500 disabled:opacity-60"
              >
                {drafting ? "Drafting..." : "Draft Seller Complaint"}
              </button>
            </div>
          )}

          {aiError && (
            <StatusBanner variant="error" title="AI assistant error" message={aiError} />
          )}

          {complaint && (
            <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/70 p-4">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-semibold text-white">
                  Complaint Draft ({complaint.source})
                </p>
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(
                      `Subject: ${complaint.subject}\n\n${complaint.body}`
                    );
                    setCopied(true);
                  }}
                  className="inline-flex cursor-pointer items-center gap-1 text-xs text-indigo-300 hover:text-indigo-200"
                >
                  <Copy className="h-3.5 w-3.5" />
                  {copied ? "Copied" : "Copy"}
                </button>
              </div>
              <p className="text-xs font-medium text-slate-300">
                Subject: {complaint.subject}
              </p>
              <textarea
                rows={5}
                value={complaint.body}
                onChange={(e) =>
                  setComplaint((prev) => (prev ? { ...prev, body: e.target.value } : prev))
                }
                className="w-full rounded-lg border border-slate-800 bg-slate-900 p-2.5 text-xs text-slate-200 focus:border-indigo-400 focus:outline-none"
              />
            </div>
          )}

          {verificationId && (
            <div className="space-y-3 border-t border-slate-800 pt-4">
              <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <MessageSquare className="h-3.5 w-3.5 text-indigo-300" />
                Verification Assistant Chatbot
              </h3>
              {chatHistory.length > 0 && (
                <div className="max-h-48 space-y-2 overflow-y-auto rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs">
                  {chatHistory.map((turn, idx) => (
                    <div
                      key={`${turn.role}-${idx}`}
                      className={
                        turn.role === "user" ? "text-indigo-200" : "text-slate-300"
                      }
                    >
                      <span className="font-semibold uppercase">
                        {turn.role === "user" ? "You: " : "VerifyCart AI: "}
                      </span>
                      {turn.content}
                    </div>
                  ))}
                </div>
              )}
              <form onSubmit={handleAskChat} className="flex gap-2">
                <input
                  type="text"
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  placeholder="Ask about missing accessories, defects, or next steps..."
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={chatBusy || !chatInput.trim()}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg bg-indigo-500 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-400 disabled:opacity-60"
                >
                  <Send className="h-3.5 w-3.5" />
                  Ask
                </button>
              </form>
            </div>
          )}

          {verificationResult?.decision_features &&
            Object.keys(verificationResult.decision_features).length > 0 && (
              <details className="rounded-xl border border-slate-800 bg-slate-950/50 p-3 text-xs text-slate-300">
                <summary className="cursor-pointer font-medium text-indigo-300">
                  Inspect 8 decision features (XGBoost input signals)
                </summary>
                <dl className="mt-3 grid gap-2 sm:grid-cols-2">
                  {Object.entries(verificationResult.decision_features).map(
                    ([key, val]) => (
                      <div
                        key={key}
                        className="flex items-center justify-between rounded-lg bg-slate-900/80 px-2.5 py-1.5"
                      >
                        <dt className="font-mono text-[11px] text-slate-400">
                          {key}
                        </dt>
                        <dd className="font-mono text-[11px] font-semibold text-white">
                          {typeof val === "number" ? val.toFixed(3) : String(val)}
                        </dd>
                      </div>
                    )
                  )}
                </dl>
              </details>
            )}
        </section>
      </div>
    </div>
  );
}
