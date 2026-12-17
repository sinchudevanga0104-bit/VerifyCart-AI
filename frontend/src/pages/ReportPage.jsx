import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Check, Download, Pencil, Printer, Shield } from "lucide-react";
import {
  ApiError,
  downloadReportPdf,
  fetchReport,
  saveReportReview,
} from "../api/client.js";
import StatusBanner from "../components/StatusBanner.jsx";
import { useVerification } from "../context/VerificationContext.jsx";

export default function ReportPage() {
  const { id } = useParams();
  const isDraft = !id || id === "draft";
  const { orderDetails, productImages, unboxingVideo, verificationResult } =
    useVerification();

  const [report, setReport] = useState(null);
  const [notice, setNotice] = useState(null);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [editingReview, setEditingReview] = useState(false);
  const [savingReview, setSavingReview] = useState(false);
  const [reviewSummary, setReviewSummary] = useState("");
  const [complaintSubject, setComplaintSubject] = useState("");
  const [complaintBody, setComplaintBody] = useState("");

  useEffect(() => {
    if (isDraft) {
      setReport(null);
      setNotice(null);
      setReviewSummary(verificationResult?.explanation || "");
      setComplaintSubject(verificationResult?.complaint_draft?.subject || "");
      setComplaintBody(verificationResult?.complaint_draft?.body || "");
      return;
    }

    let cancelled = false;
    async function load() {
      try {
        const data = await fetchReport(id);
        if (!cancelled) {
          setReport(data);
          setReviewSummary(
            data.summary_text || data.verification_result?.explanation || ""
          );
          setComplaintSubject(
            data.verification_result?.complaint_draft?.subject || ""
          );
          setComplaintBody(
            data.verification_result?.complaint_draft?.body || ""
          );
        }
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiError && err.isUnimplemented) {
          setNotice({
            variant: "info",
            title: "Saved report retrieval pending (Module 3 & Module 13)",
            message:
              "GET /api/reports/{id} connects in Module 3. Showing the printable evidence layout.",
          });
        } else {
          setNotice({
            variant: "error",
            title: "Could not load report",
            message: err instanceof Error ? err.message : "Request failed.",
          });
        }
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, [id, isDraft, verificationResult]);

  const activeOrder = report?.order_details || orderDetails;
  const activeResult = report?.verification_result || verificationResult;

  async function handleDownloadPdf() {
    if (isDraft) return;
    setDownloadingPdf(true);
    setNotice(null);
    try {
      const code = report?.report_code || `report-${id}`;
      await downloadReportPdf(id, `${code}_evidence_report.pdf`);
      setNotice({
        variant: "success",
        title: "PDF Evidence Report Downloaded",
        message: "Server-generated PII-masked PDF saved to your downloads.",
      });
    } catch (err) {
      setNotice({
        variant: "error",
        title: "PDF download failed",
        message: err instanceof Error ? err.message : "Unable to download PDF.",
      });
    } finally {
      setDownloadingPdf(false);
    }
  }

  async function handleSaveReview(event) {
    event.preventDefault();
    if (isDraft) return;
    setSavingReview(true);
    setNotice(null);
    try {
      const includeComplaint = Boolean(
        activeResult?.complaint_draft ||
          complaintSubject.trim() ||
          complaintBody.trim()
      );
      const updated = await saveReportReview(id, {
        summary_text: reviewSummary,
        ...(includeComplaint
          ? {
              complaint_subject: complaintSubject,
              complaint_body: complaintBody,
            }
          : {}),
      });
      setReport(updated);
      setReviewSummary(
        updated.summary_text || updated.verification_result?.explanation || ""
      );
      setComplaintSubject(
        updated.verification_result?.complaint_draft?.subject || ""
      );
      setComplaintBody(
        updated.verification_result?.complaint_draft?.body || ""
      );
      setEditingReview(false);
      setNotice({
        variant: "success",
        title: "Customer Review Saved",
        message:
          "Your reviewed summary and complaint notes will appear in the downloaded PDF report.",
      });
    } catch (err) {
      setNotice({
        variant: "error",
        title: "Could not save review",
        message: err instanceof Error ? err.message : "Failed to save notes.",
      });
    } finally {
      setSavingReview(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 print:hidden">
        <div className="flex items-center gap-3">
          <Link
            to="/results"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-500 hover:text-white"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Results
          </Link>
          <span className="text-xs text-slate-400">
            Printable Evidence View ({isDraft ? "Session Draft" : `Report #${id}`})
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!isDraft && (
            <button
              type="button"
              onClick={handleDownloadPdf}
              disabled={downloadingPdf}
              className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-60"
            >
              <Download className="h-4 w-4" />
              {downloadingPdf ? "Generating PDF..." : "Download Official PDF"}
            </button>
          )}
          <button
            type="button"
            onClick={() => window.print()}
            className={
              isDraft
                ? "inline-flex cursor-pointer items-center gap-2 rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-400"
                : "inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 px-4 py-2 text-xs font-semibold text-slate-200 transition hover:border-slate-500 hover:text-white"
            }
          >
            <Printer className="h-4 w-4" />
            Print / Save as PDF
          </button>
        </div>
      </div>

      <div className="print:hidden">
        <StatusBanner
          variant={notice?.variant}
          title={notice?.title}
          message={notice?.message}
        />
      </div>

      {/* Printable Evidence Sheet */}
      <article className="rounded-2xl border border-slate-800 bg-slate-900/70 p-8 space-y-8 print:rounded-none print:border-slate-300 print:bg-white print:p-4 print:text-slate-900">
        <header className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-6 print:border-slate-300">
          <div>
            <p className="font-mono text-xs uppercase tracking-wider text-indigo-300 print:text-indigo-700">
              VerifyCart AI · Delivery Evidence Report
            </p>
            <h1 className="mt-1 text-2xl font-bold text-white print:text-slate-900">
              {activeOrder.productName || "Unverified Delivery Draft"}
            </h1>
            <p className="mt-1 text-xs text-slate-400 print:text-slate-600">
              Generated: {(report?.created_at || new Date().toISOString()).slice(0, 10)} ·{" "}
              Report ID: {report?.report_code || (isDraft ? "DRAFT-LOCAL" : id)}
            </p>
          </div>

          <div className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-300 print:border-slate-300 print:bg-slate-100 print:text-slate-700">
            <Shield className="h-4 w-4 text-emerald-400 print:text-emerald-700" />
            Addresses & phone numbers masked
          </div>
        </header>

        <section className="grid gap-6 sm:grid-cols-2">
          <div className="space-y-2">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300 print:text-slate-700">
              Order Specification
            </h2>
            <dl className="space-y-1.5 text-sm">
              <div className="flex justify-between gap-4">
                <dt className="text-slate-400 print:text-slate-600">Order Ref</dt>
                <dd className="font-medium">{activeOrder.orderId || "—"}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-400 print:text-slate-600">Category</dt>
                <dd className="font-medium">{activeOrder.category || "—"}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-400 print:text-slate-600">Brand / Colour</dt>
                <dd className="font-medium">
                  {[activeOrder.brand, activeOrder.colour].filter(Boolean).join(" / ") ||
                    "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-slate-400 print:text-slate-600">Quantity / Price</dt>
                <dd className="font-medium">
                  {activeOrder.quantity || 1}
                  {activeOrder.price ? ` · ${activeOrder.price}` : ""}
                </dd>
              </div>
            </dl>
          </div>

          <div className="space-y-2">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300 print:text-slate-700">
              Verification Status & Limitations
            </h2>
            <p className="text-sm font-semibold">
              Decision:{" "}
              <span className="text-indigo-300 print:text-indigo-700">
                {activeResult?.decision || "Pending ML Verification (Modules 3–13)"}
              </span>
            </p>
            <p className="text-xs leading-relaxed text-slate-400 print:text-slate-600">
              Automated vision models assist inspection and require human confirmation
              for obscured angles, low lighting, or unverified internal defects.
            </p>
          </div>
        </section>

        <section className="space-y-3">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300 print:text-slate-700">
            Expected Accessories Checklist
          </h2>
          <div className="flex flex-wrap gap-2">
            {(activeOrder.expectedAccessories || []).map((acc) => (
              <span
                key={acc}
                className="rounded-md border border-slate-700 px-2.5 py-1 text-xs print:border-slate-300"
              >
                {acc}
              </span>
            ))}
          </div>
        </section>

        <section className="space-y-3">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300 print:text-slate-700">
            Submitted Evidence Media
          </h2>
          {productImages.length > 0 ? (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {productImages.map((img) => (
                <figure key={img.id} className="space-y-1">
                  <img
                    src={img.previewUrl}
                    alt={img.name}
                    className="h-32 w-full rounded-lg border border-slate-800 object-cover print:border-slate-300"
                  />
                  <figcaption className="truncate text-[11px] text-slate-400 print:text-slate-600">
                    {img.name}
                  </figcaption>
                </figure>
              ))}
            </div>
          ) : report?.uploaded_media?.length > 0 ? (
            <ul className="grid gap-2 sm:grid-cols-2">
              {report.uploaded_media.map((item) => (
                <li
                  key={item.id}
                  className="rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs text-slate-300 print:border-slate-300 print:bg-slate-50 print:text-slate-700"
                >
                  <span className="font-medium">{item.original_filename}</span> ·{" "}
                  {item.media_type} ({item.content_type})
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-slate-400 print:text-slate-600">
              No product photos attached in the current session.
            </p>
          )}
          {unboxingVideo && (
            <p className="text-xs text-slate-400 print:text-slate-600">
              Unboxing video staged: {unboxingVideo.name}
            </p>
          )}
        </section>

        <section className="space-y-3 border-t border-slate-800 pt-5 print:border-slate-300">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300 print:text-slate-700">
                Customer-Reviewed Summary & Discrepancy Notes
              </h2>
              {(report?.summary_text ||
                activeResult?.complaint_draft?.customer_reviewed) && (
                <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300 print:bg-emerald-100 print:text-emerald-800">
                  Customer-reviewed
                </span>
              )}
            </div>
            {!isDraft && report && (
              <button
                type="button"
                onClick={() => setEditingReview((prev) => !prev)}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-slate-500 hover:text-white print:hidden"
              >
                <Pencil className="h-3.5 w-3.5" />
                {editingReview
                  ? "Close Editor"
                  : "Edit & Save Reviewed Summary"}
              </button>
            )}
          </div>

          {editingReview ? (
            <form
              onSubmit={handleSaveReview}
              className="space-y-3 rounded-xl border border-slate-700 bg-slate-950/70 p-4 print:hidden"
            >
              <div>
                <label className="block text-xs font-medium text-slate-300">
                  Summary & Discrepancy Notes
                </label>
                <textarea
                  rows={3}
                  value={reviewSummary}
                  onChange={(e) => setReviewSummary(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                  placeholder="Review or refine the discrepancy notes..."
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300">
                  Complaint Draft Subject
                </label>
                <input
                  type="text"
                  value={complaintSubject}
                  onChange={(e) => setComplaintSubject(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                  placeholder="Optional complaint email subject..."
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300">
                  Complaint Draft Body
                </label>
                <textarea
                  rows={5}
                  value={complaintBody}
                  onChange={(e) => setComplaintBody(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                  placeholder="Optional seller complaint message (addresses/phone numbers are masked on save)..."
                />
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="submit"
                  disabled={savingReview}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
                >
                  <Check className="h-3.5 w-3.5" />
                  {savingReview ? "Saving..." : "Save Reviewed Notes"}
                </button>
                <button
                  type="button"
                  onClick={() => setEditingReview(false)}
                  className="rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-500 hover:text-white"
                >
                  Cancel
                </button>
              </div>
            </form>
          ) : (
            <>
              <p className="text-sm text-slate-300 print:text-slate-700">
                {report?.summary_text ||
                  activeResult?.explanation ||
                  "No discrepancies recorded yet. This report section will summarize detected product mismatches, damage regions, and missing accessories once backend ML inference runs."}
              </p>
              {activeResult?.complaint_draft && (
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-xs text-slate-300 print:border-slate-300 print:bg-slate-50 print:text-slate-800">
                  <p className="font-semibold">
                    Complaint Draft: {activeResult.complaint_draft.subject}
                  </p>
                  <pre className="mt-2 whitespace-pre-wrap font-sans leading-relaxed">
                    {activeResult.complaint_draft.body}
                  </pre>
                </div>
              )}
            </>
          )}
        </section>
      </article>
    </div>
  );
}
